# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Attacker vs. defender on SMS spam: one attack-then-retrain round
#
# The defender trains a word-level spam filter. The attacker edits spam messages
# with at most `k` word edits (delete, leetspeak obfuscation, or insert a ham-indicative
# word) to flip the prediction. The defender then retrains on the attacks it can
# see in its own training data. Everything below is one round, not a repeated match.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spam_filter_game import ExperimentConfig, run_experiment, save_results

ROOT = Path.cwd() if (Path.cwd() / "pyproject.toml").exists() else Path.cwd().parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)

# %% [markdown]
# ## Run the experiment
#
# The attack search is the slow part (about 10 minutes on the reference machine).

# %%
cfg = ExperimentConfig()
results = run_experiment(ROOT / "data" / "raw" / "spam.csv", cfg)
save_results(results, ROOT / "reports")
print(f"test spam: {results.n_test_spam}, test ham: {results.n_test_ham}")
print("stop_budget (retraining no longer significant):", results.stop_budget)

# %% [markdown]
# ## Clean performance: what retraining costs on ham

# %%
results.clean.round(4)

# %% [markdown]
# ## Figure 1: spam detection under attack, static vs. retrained

# %%
sc = results.static_curve
best = results.best_response
ks = best["budget"].to_numpy()
br = best["retrain_detection"].to_numpy()
transfer_row = results.transfer.set_index("k_train")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.errorbar(
    sc["budget"],
    sc["detection"],
    yerr=[sc["detection"] - sc["ci_lo"], sc["ci_hi"] - sc["detection"]],
    marker="o", capsize=3, label="static filter (attacked)",
)
ax.plot(ks, br, marker="s", label="retrained, best response (adaptive attack)")
ax.plot(
    ks,
    [transfer_row.loc[b, k] for k, b in zip(ks, best["best_k_train"])],
    marker="^", linestyle="--", label="retrained, same attacks as static (transfer)",
)
ax.set_xlabel("attacker budget (max word edits per message)")
ax.set_ylabel("spam detection rate on test spam")
ax.set_ylim(0, 1.02)
ax.set_title("Detection under word-edit attack (95% Wilson CI for static)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "detection_vs_budget.png", dpi=150)
plt.show()

# %% [markdown]
# ## Figure 2: defender's retraining budget vs. attacker budget
#
# Each cell is adaptive detection for a filter retrained with evasions up to
# `k_train` edits, against an attacker allowed `k_eval` edits.

# %%
mat = results.adaptive.set_index("k_train")
fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.imshow(mat.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(mat.shape[1]), labels=mat.columns)
ax.set_yticks(range(mat.shape[0]), labels=mat.index)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center",
                color="white" if mat.iat[i, j] < 0.6 else "black", fontsize=8)
ax.set_xlabel("attacker budget k_eval")
ax.set_ylabel("defender retraining budget k_train")
ax.set_title("Adaptive detection rate")
fig.colorbar(im, ax=ax, label="detection rate")
fig.tight_layout()
fig.savefig(FIG / "retraining_budget_heatmap.png", dpi=150)
plt.show()

# %% [markdown]
# ## Figure 3: gain from the best response, with bootstrap CI
#
# The gain is paired on the same test spam messages. Its interval is a percentile
# bootstrap with 2000 resamples. Points above zero mean retraining significantly helps.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.0))
g = best.dropna(subset=["gain_ci_lo"])
err = [g["gain"] - g["gain_ci_lo"], g["gain_ci_hi"] - g["gain"]]
ax.errorbar(g["budget"], g["gain"], yerr=err, marker="o", capsize=3)
ax.axhline(0, color="grey", linestyle="--")
ax.set_xlabel("attacker budget k_eval")
ax.set_ylabel("detection gain over static filter")
ax.set_title("Best-response gain of retraining (95% bootstrap CI)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "best_response_gain.png", dpi=150)
plt.show()

# %%
best.round(3)

# %% [markdown]
# ## Figure 4: how many edits evasions need against the static filter

# %%
dep = results.evasion_depths.copy()
order = ["0", "1", "2", "3", "4", "5", "6", "none"]
dep["edits_needed"] = dep["edits_needed"].astype(str)
dep = dep.set_index("edits_needed").reindex(order).fillna(0).reset_index()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(dep["edits_needed"], dep["count"], color="steelblue")
ax.set_xlabel("minimal edits found by the attacker ('none' = not evaded within budget)")
ax.set_ylabel("test spam messages")
ax.set_title("Evasion cost against the static filter")
fig.tight_layout()
fig.savefig(FIG / "evasion_depth_hist.png", dpi=150)
plt.show()

# %% [markdown]
# ## Example evasions (static filter)

# %%
results.examples

# %% [markdown]
# ## Retraining pool size per budget

# %%
print(results.pool_size)
