"""Attacker: searches for small word-level edits that make spam look like ham.

Edit operations (each costs one edit):
  * delete a word,
  * obfuscate a word with leetspeak (e.g. "free" -> "fr33"), which pushes it out of vocabulary,
  * append a ham-indicative word taken from the filter's ham lexicon.

The search is a beam search over the number of edits. It returns the shallowest
edit sequence it finds that flips the prediction; it is not guaranteed to be the
globally minimal sequence (see README, limitations).
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.pipeline import Pipeline

from .model import ham_lexicon, spam_probability

LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"})


@dataclass(frozen=True)
class AttackResult:
    original: str
    adversarial: str | None  # None when no evasion was found within the budget
    depth: int | None  # number of edits used; 0 if already ham; None if not evaded
    queries: int  # number of filter evaluations used


def neighbours(text: str, lexicon: list[str]) -> set[str]:
    """All texts reachable from ``text`` with one edit."""
    words = text.split()
    out: set[str] = set()
    if len(words) > 1:
        for i in range(len(words)):
            out.add(" ".join(words[:i] + words[i + 1 :]))
    for i, word in enumerate(words):
        obfuscated = word.translate(LEET)
        if obfuscated != word:
            out.add(" ".join(words[:i] + [obfuscated] + words[i + 1 :]))
    for word in lexicon:
        out.add(f"{text} {word}")
    out.discard(text)
    return out


def beam_attack(
    pipe: Pipeline,
    text: str,
    lexicon: list[str],
    max_edits: int = 6,
    beam_width: int = 5,
) -> AttackResult:
    """Find the shallowest evasion of ``text`` using at most ``max_edits`` edits."""
    if spam_probability(pipe, [text])[0] <= 0.5:
        return AttackResult(text, text, 0, 1)

    queries = 1
    beam = [text]
    seen = {text}
    for depth in range(1, max_edits + 1):
        candidates: set[str] = set()
        for state in beam:
            candidates |= neighbours(state, lexicon)
        candidates -= seen
        if not candidates:
            break
        ordered = sorted(candidates)
        probs = spam_probability(pipe, ordered)
        queries += len(ordered)
        seen.update(ordered)

        flips = [(p, c) for p, c in zip(probs, ordered) if p <= 0.5]
        if flips:
            _, best = min(flips)
            return AttackResult(text, best, depth, queries)

        keep = probs.argsort()[:beam_width]
        beam = [ordered[i] for i in keep]
    return AttackResult(text, None, None, queries)


def attack_many(
    pipe: Pipeline,
    texts: list[str],
    n_insert_words: int = 20,
    max_edits: int = 6,
    beam_width: int = 5,
) -> list[AttackResult]:
    """Attack every text against the same filter, sharing one ham lexicon."""
    lexicon = ham_lexicon(pipe, n_insert_words)
    return [beam_attack(pipe, t, lexicon, max_edits, beam_width) for t in texts]
