"""Vnitřní pozice zmínky mezi vrstvami extrakce."""

from typing import NamedTuple


class MentionSpan(NamedTuple):
    """Úsek textu s počátkem včetně a koncem mimo úsek."""

    start: int
    end: int
