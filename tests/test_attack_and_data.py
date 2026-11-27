from pathlib import Path

import pytest

from spam_filter_game import attack_many, beam_attack, load_sms_csv, neighbours
from spam_filter_game.model import ham_lexicon, spam_probability

from .conftest import HAM, SPAM

FIXTURES = Path(__file__).parent / "fixtures"


def test_loader_maps_labels_strips_and_drops_duplicates():
    df = load_sms_csv(FIXTURES / "sample_sms.csv")
    assert list(df.columns) == ["text", "label"]
    assert len(df) == 4  # five rows, one exact duplicate removed
    assert set(df["label"]) == {0, 1}
    assert "Are we still meeting for lunch?" in set(df["text"])


def test_loader_rejects_unknown_labels():
    with pytest.raises(ValueError, match="Unexpected labels"):
        load_sms_csv(FIXTURES / "bad_labels.csv")


def test_ham_lexicon_only_contains_ham_indicative_words(toy_filter):
    coef = toy_filter.named_steps["clf"].coef_[0]
    vocab = list(toy_filter.named_steps["tfidf"].get_feature_names_out())
    words = ham_lexicon(toy_filter, 10)
    assert len(words) == 10
    assert all(coef[vocab.index(w)] < 0 for w in words)


def test_neighbours_cover_delete_obfuscate_and_insert():
    cands = neighbours("free prize", ["ok"])
    assert {"prize", "free", "fr33 prize", "free pr1z3", "free prize ok"} <= cands
    assert "free prize" not in cands


def test_ham_message_needs_no_edits(toy_filter):
    result = beam_attack(toy_filter, HAM[0], ham_lexicon(toy_filter, 20))
    assert result.depth == 0
    assert result.adversarial == HAM[0]


def test_zero_budget_cannot_evade(toy_filter):
    result = beam_attack(toy_filter, SPAM[0], ham_lexicon(toy_filter, 20), max_edits=0)
    assert result.depth is None
    assert result.adversarial is None


def test_reported_evasions_flip_the_filter_within_budget(toy_filter):
    results = attack_many(toy_filter, SPAM, max_edits=6)
    evaded = [r for r in results if r.depth is not None and r.depth > 0]
    assert evaded, "the toy filter should be evadable by word edits"
    for r in evaded:
        assert 1 <= r.depth <= 6
        assert spam_probability(toy_filter, [r.adversarial])[0] <= 0.5
