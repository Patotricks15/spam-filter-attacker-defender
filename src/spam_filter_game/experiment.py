"""One attack-then-retrain round, measured for a range of attacker budgets.

Protocol
--------
1. Stratified 70/30 train/test split of the de-duplicated SMS data (seed fixed).
2. Static filter F0 = trained on train.
3. Attacker crafts evasions of the *test* spam against F0 (the evaluation set E).
4. Defender retrains. Its only new data are evasions of *training* spam against F0,
   restricted to those found within a defender-chosen budget k_train. The test set
   is never used for retraining or for building the attack pool.
5. Retrained filters F1(k_train) are evaluated on E in two ways:
   * transfer: the attacks crafted against F0 are replayed on F1 (non-adaptive),
   * adaptive: the attacker re-attacks F1 once (white-box), with a fresh search.
   There is no further retraining after this, so the game is a single round.
6. For each attacker budget k_eval the defender's best response is the k_train that
   maximises adaptive detection. Its gain over the static filter is bootstrapped
   on the evaluation set. Two stopping points are reported:
   * stop_budget: the first k >= 1 at which the 95% bootstrap interval of the gain
     includes zero (retraining no longer significantly beats the static filter);
   * saturation_k_train: the smallest retraining budget whose adaptive detection is
     within one evaluation message of the best retraining budget (more retraining
     data stops helping).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .attack import AttackResult, attack_many
from .data import load_sms_csv, split_dataset
from .model import build_filter, spam_probability


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    test_size: float = 0.3
    max_edits: int = 10
    beam_width: int = 5
    n_insert_words: int = 20
    n_boot: int = 2000


@dataclass
class ExperimentResults:
    config: ExperimentConfig
    n_test_spam: int
    n_test_ham: int
    pool_size: pd.DataFrame
    clean: pd.DataFrame
    static_curve: pd.DataFrame
    adaptive: pd.DataFrame
    transfer: pd.DataFrame
    best_response: pd.DataFrame
    evasion_depths: pd.DataFrame
    examples: pd.DataFrame
    stop_budget: int | None
    _raw: dict = field(default_factory=dict, repr=False)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def still_detected(results: list[AttackResult], k: int) -> np.ndarray:
    """Boolean per message: still classed as spam after at most k edits."""
    return np.array([r.depth is None or r.depth > k for r in results], dtype=bool)


def transfer_texts(results: list[AttackResult], k: int) -> list[str]:
    """Texts after the attacks crafted against F0 are applied with budget k."""
    return [
        r.adversarial if (r.depth is not None and r.depth <= k) else r.original
        for r in results
    ]


def _clean_metrics(pipe, test_df: pd.DataFrame) -> dict:
    p = spam_probability(pipe, test_df["text"].tolist())
    y = test_df["label"].to_numpy()
    pred = (p > 0.5).astype(int)
    return {
        "accuracy": float((pred == y).mean()),
        "spam_recall": float(pred[y == 1].mean()),
        "ham_fpr": float(pred[y == 0].mean()),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def _bootstrap_gain(
    br: np.ndarray, static: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    n = len(br)
    idx = rng.integers(0, n, size=(n_boot, n))
    gains = br[idx].mean(axis=1) - static[idx].mean(axis=1)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def _as_frame(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Accept either a path to the Kaggle CSV or an already-loaded frame with text/label."""
    if isinstance(source, pd.DataFrame):
        return source.reset_index(drop=True)
    return load_sms_csv(source)


def run_experiment(
    source: str | Path | pd.DataFrame, cfg: ExperimentConfig | None = None
) -> ExperimentResults:
    cfg = cfg or ExperimentConfig()
    K = cfg.max_edits
    budgets = list(range(K + 1))
    rng = np.random.default_rng(cfg.seed)

    df = _as_frame(source)
    train, test = split_dataset(df, cfg.test_size, cfg.seed)
    test_spam = test.loc[test["label"] == 1, "text"].tolist()
    train_spam = train.loc[train["label"] == 1, "text"].tolist()

    f0 = build_filter(train["text"], train["label"], cfg.seed)
    attack_kw = dict(n_insert_words=cfg.n_insert_words, max_edits=K, beam_width=cfg.beam_width)

    res0 = attack_many(f0, test_spam, **attack_kw)
    pool_res = attack_many(f0, train_spam, **attack_kw)

    static_det = {k: still_detected(res0, k) for k in budgets}
    n_e = len(test_spam)
    static_rows = []
    for k in budgets:
        s = int(static_det[k].sum())
        lo, hi = wilson_ci(s, n_e)
        static_rows.append({"budget": k, "detection": s / n_e, "ci_lo": lo, "ci_hi": hi})
    static_curve = pd.DataFrame(static_rows)

    clean_rows = {"static": _clean_metrics(f0, test)}
    pool_rows = []
    adaptive_det: dict[tuple[int, int], np.ndarray] = {}
    transfer_val = pd.DataFrame(index=range(1, K + 1), columns=budgets, dtype=float)
    adaptive_val = pd.DataFrame(index=range(1, K + 1), columns=budgets, dtype=float)

    for k_train in range(1, K + 1):
        pool_texts = [
            r.adversarial for r in pool_res if r.depth is not None and r.depth <= k_train
        ]
        pool_rows.append({"k_train": k_train, "pool_size": len(pool_texts)})
        f1 = build_filter(
            list(train["text"]) + pool_texts,
            list(train["label"]) + [1] * len(pool_texts),
            cfg.seed,
        )
        clean_rows[f"retrain_k{k_train}"] = _clean_metrics(f1, test)

        res1 = attack_many(f1, test_spam, **attack_kw)
        for k in budgets:
            det = still_detected(res1, k)
            adaptive_det[(k_train, k)] = det
            adaptive_val.loc[k_train, k] = det.mean()

            t_pred = spam_probability(f1, transfer_texts(res0, k)) > 0.5
            transfer_val.loc[k_train, k] = float(t_pred.mean())

    best_rows = []
    stop_budget = None
    for k in budgets:
        col = adaptive_val[k]
        best_k = int(col.idxmax())  # ties resolve to the smallest k_train
        br = adaptive_det[(best_k, k)]
        s = static_det[k]
        gain = float(br.mean() - s.mean())
        if k == 0:
            lo = hi = float("nan")
        else:
            lo, hi = _bootstrap_gain(br.astype(float), s.astype(float), cfg.n_boot, rng)
        significant = bool(lo > 0) if k > 0 else False
        if k >= 1 and not significant and stop_budget is None:
            stop_budget = k
        # Smallest retraining budget within one evaluation message of the best.
        tol = 1.0 / n_e
        saturation_k = int(
            next(kt for kt in col.index if col.loc[kt] >= col.max() - tol - 1e-12)
        )
        best_rows.append(
            {
                "budget": k,
                "best_k_train": best_k,
                "saturation_k_train": saturation_k,
                "static_detection": float(s.mean()),
                "retrain_detection": float(br.mean()),
                "gain": gain,
                "gain_ci_lo": lo,
                "gain_ci_hi": hi,
                "gain_significant": significant,
            }
        )
    best_response = pd.DataFrame(best_rows)

    depth_counts = pd.Series(
        ["none" if r.depth is None else str(r.depth) for r in res0]
    ).value_counts()
    evasion_depths = depth_counts.rename("count").rename_axis("edits_needed").reset_index()

    examples = pd.DataFrame(
        [
            {"original": r.original, "adversarial": r.adversarial, "edits": r.depth}
            for r in res0
            if r.depth in (1, 2, 3)
        ]
    )
    examples = examples.groupby("edits", group_keys=False).head(2).reset_index(drop=True)

    return ExperimentResults(
        config=cfg,
        n_test_spam=n_e,
        n_test_ham=int((test["label"] == 0).sum()),
        pool_size=pd.DataFrame(pool_rows),
        clean=pd.DataFrame(clean_rows).T.reset_index(names="filter"),
        static_curve=static_curve,
        adaptive=adaptive_val.rename_axis("k_train").reset_index(),
        transfer=transfer_val.rename_axis("k_train").reset_index(),
        best_response=best_response,
        evasion_depths=evasion_depths,
        examples=examples,
        stop_budget=stop_budget,
    )


def save_results(results: ExperimentResults, out_dir: str | Path) -> None:
    """Write every table as CSV and a summary JSON into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "clean_metrics": results.clean,
        "static_curve": results.static_curve,
        "adaptive_matrix": results.adaptive,
        "transfer_matrix": results.transfer,
        "best_response": results.best_response,
        "evasion_depths": results.evasion_depths,
        "retrain_pool_size": results.pool_size,
        "examples": results.examples,
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    summary = {
        "config": asdict(results.config),
        "n_test_spam": results.n_test_spam,
        "n_test_ham": results.n_test_ham,
        "stop_budget": results.stop_budget,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
