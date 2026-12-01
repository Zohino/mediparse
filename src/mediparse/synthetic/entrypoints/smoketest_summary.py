"""Vstupní bod pravidla Snakemake ``smoketest``: souhrn metrik a ukázky predikce na výstup.

Cesty k metrikám, predikcím a kohortě jsou vstupy pravidla, kořen korpusu a adresáře výstupů
a logů jeho parametry; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Výpis jde na stdout, aby ho zkoušející viděl na konci běhu.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TextIO

from mediparse.domain.language import Language
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.synthetic.application.smoketest_summary import SmoketestSummary
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory

if TYPE_CHECKING:
    from pathlib import Path

HEADER: Final = ("řádek matice", "diagnóza", "zprávy v testu", "pozitivní")
SCORES: Final = ("F1", "ROC-AUC", "PR-AUC")
DEMO_HEADER: Final = ("zpráva", "diagnóza", "pravda", "predikce", "skóre")
YES_NO: Final = {True: "ano", False: "ne"}


@dataclass(frozen=True, kw_only=True)
class SmoketestPaths:
    """Vstupní a výstupní cesty souhrnu smoketestu."""

    metrics: Path
    inference: Path
    cohort: Path
    corpus: Path
    outputs: Path
    logs: Path


def main(*, paths: SmoketestPaths) -> ExitCode:
    """Krok pravidla: souhrn na stdout, diagnostika na stderr.

    Returns:
        Návratový kód kroku.
    """
    configure_logging()
    return run(
        paths=paths,
        out=sys.stdout,
    )


def _write_table(out: TextIO, table: list[tuple[str, ...]]) -> None:
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    for row in table:
        cells = zip(row, widths, strict=True)
        out.write("  ".join(cell.ljust(width) for cell, width in cells).rstrip() + "\n")


@refusing_invalid_input
def run(*, paths: SmoketestPaths, out: TextIO) -> ExitCode:
    """Přečte metriky, predikce a labely kohorty, vypíše souhrn a ukázku s pravdou.

    Returns:
        OK po výpisu; REFUSED pro chybějící nebo neplatnou tabulku metrik,
        predikcí či kohorty nebo pro predikci bez zprávy v kohortě.
    """
    report = SmoketestSummary(
        ParquetMetricsTable(paths.metrics),
        ParquetPredictionTable(paths.inference),
        ParquetNoteTable(paths.cohort),
    ).run()
    rows = [
        (
            item.row_id,
            item.diagnosis.value,
            str(item.test_notes),
            str(item.test_positives),
            f"{item.metrics.f1:.3f}",
            f"{item.metrics.roc_auc:.3f}",
            f"{item.metrics.pr_auc:.3f}",
        )
        for item in report.metrics
    ]
    directory = CorpusDirectory(paths.corpus)
    examples = [
        (
            str(directory.note_path(Language.EN, item.note_id)),
            item.diagnosis.value,
            YES_NO[truth],
            YES_NO[item.predicted],
            f"{item.score:.3f}",
        )
        for item, truth in report.examples
    ]
    _write_table(out, [(*HEADER, *SCORES), *rows])
    out.write("\nUkázka predikce uloženého modelu na odložených zprávách")
    out.write(" (kladné skóre znamená ano):\n")
    _write_table(out, [DEMO_HEADER, *examples])
    out.write(f"\nData, model, predikce, metriky a manifest: {paths.outputs}/\n")
    out.write(f"Logy kroků: {paths.logs}/\n")
    return ExitCode.OK
