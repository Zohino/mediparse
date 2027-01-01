"""Výsledek binárního rozhodnutí vůči referenci."""

from enum import StrEnum


class Outcome(StrEnum):
    """Čtyři výsledky binární klasifikace vůči kódu."""

    TRUE_POSITIVE = "tp"
    FALSE_POSITIVE = "fp"
    FALSE_NEGATIVE = "fn"
    TRUE_NEGATIVE = "tn"


def outcome_of(*, coded: bool, predicted: bool) -> Outcome:
    """Vrátí výsledek klasifikace vůči kódu.

    Returns:
        Buňka matice záměn.
    """
    if coded:
        return Outcome.TRUE_POSITIVE if predicted else Outcome.FALSE_NEGATIVE
    return Outcome.FALSE_POSITIVE if predicted else Outcome.TRUE_NEGATIVE
