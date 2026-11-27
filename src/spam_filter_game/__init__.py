"""One attack-then-retrain round on the SMS spam filter.

Public API: data loading, the defender's filter, the attacker's word-level
evasion search, and the experiment runner.
"""

from .api import create_app
from .attack import AttackResult, attack_many, beam_attack, neighbours
from .data import load_sms_csv, split_dataset
from .experiment import ExperimentConfig, ExperimentResults, run_experiment, save_results
from .model import build_filter, ham_lexicon, spam_probability

__all__ = [
    "AttackResult",
    "ExperimentConfig",
    "ExperimentResults",
    "attack_many",
    "beam_attack",
    "build_filter",
    "create_app",
    "ham_lexicon",
    "load_sms_csv",
    "neighbours",
    "run_experiment",
    "save_results",
    "spam_probability",
    "split_dataset",
]
