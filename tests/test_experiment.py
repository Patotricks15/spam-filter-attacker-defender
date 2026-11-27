import numpy as np

from spam_filter_game import ExperimentConfig, run_experiment
from spam_filter_game.experiment import still_detected, transfer_texts
from spam_filter_game.attack import AttackResult

from .conftest import HAM, SPAM


def _res(original, adversarial, depth):
    return AttackResult(original, adversarial, depth, queries=1)


def test_still_detected_counts_only_evasions_within_budget():
    results = [_res("a", None, None), _res("b", "b", 0), _res("c", "c2", 2), _res("d", "d2", 5)]
    assert still_detected(results, 2).tolist() == [True, False, False, True]


def test_transfer_texts_apply_only_evasions_within_budget():
    results = [_res("a", "a2", 1), _res("b", "b2", 4), _res("c", None, None)]
    assert transfer_texts(results, 2) == ["a2", "b", "c"]


def test_static_detection_never_rises_with_attacker_budget(toy_frame):
    cfg = ExperimentConfig(max_edits=2, n_boot=20)
    results = run_experiment(toy_frame, cfg)
    det = results.static_curve["detection"].to_numpy()
    assert np.all(np.diff(det) <= 1e-12)
    assert np.all((det >= 0) & (det <= 1))
    assert results.best_response["budget"].tolist() == [0, 1, 2]
    assert results.n_test_spam > 0
