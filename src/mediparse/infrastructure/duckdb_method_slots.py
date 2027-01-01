"""Společné sjednocení extrakčních cest do bitových množin."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def method_views(slots: Mapping[str, Path]) -> dict[str, Path]:
    """Pojmenuje pohledy pouze generovanými indexy.

    Returns:
        Pohledy ve stejném pořadí jako bity cest.
    """
    return {f"slots_{i}": path for i, path in enumerate(slots.values())}


def method_union(methods: tuple[str, ...]) -> str:
    """Složí nálezy s bitem cesty bez vstupních hodnot v SQL.

    Returns:
        SQL sjednocení pohledů.
    """
    # SQL obsahuje jen zde generované číselné bity a názvy pohledů, nikdy vstupní hodnoty.
    return " UNION ALL ".join(
        f"SELECT note_id, category, entity_class, entity, status, {1 << i}::UBIGINT AS bit "  # ruff: ignore[hardcoded-sql-expression]
        f"FROM slots_{i}"
        for i in range(len(methods))
    )


def methods_of(bits: int, methods: tuple[str, ...]) -> frozenset[str]:
    """Převede bity na jména cest.

    Returns:
        Množina přítomných cest.
    """
    return frozenset(method for i, method in enumerate(methods) if bits & (1 << i))
