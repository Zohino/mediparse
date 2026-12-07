"""Nároky větve na vlákna pro plánování tréninku."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mediparse.domain.representation import ClassifierFamily, Word2VecRepresentation

if TYPE_CHECKING:
    from mediparse.domain.stage_tuning import Branch

# Pevný počet vláken zachovává výsledky mezi stroji i počty procesů.
LIGHTGBM_THREADS: Final = 4


def branch_threads(branch: Branch) -> int:
    """Odvodí počet vláken z reprezentace a rodiny.

    Returns:
        Maximum nároků reprezentace a klasifikátoru.
    """
    # Snakemake podle threads plánuje jádra a nastaví OMP_NUM_THREADS;
    # ostatní rodiny jsou jednovláknové.
    threads = (
        branch.representation.workers
        if isinstance(branch.representation, Word2VecRepresentation)
        else 1
    )
    if branch.family.family in {
        ClassifierFamily.LIGHTGBM,
        ClassifierFamily.LIGHTGBM_LSA,
    }:
        return max(threads, LIGHTGBM_THREADS)
    return threads
