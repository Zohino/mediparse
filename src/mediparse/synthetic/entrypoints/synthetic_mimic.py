"""Vstupní bod syntetických tabulek MIMIC pro kohortu smoketestu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.synthetic.application.synthetic_mimic import SyntheticMimicExport
from mediparse.synthetic.infrastructure.plans_file import PlansFile
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from mediparse.synthetic.infrastructure.synthetic_tables import SyntheticMimicTables

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class SyntheticMimicPaths:
    """Vstupní a výstupní cesty tvorby syntetických tabulek MIMIC."""

    plans: Path
    corpus: Path
    candidates: Path
    manifest: Path
    discharge: Path
    diagnoses: Path
    procedures: Path
    prescriptions: Path
    patients: Path
    artifacts: Path


def main(*, paths: SyntheticMimicPaths, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(paths=paths)


@refusing_invalid_input
def run(*, paths: SyntheticMimicPaths) -> ExitCode:
    """Zapíše tabulky, jejich otisky a značky syntetiky tabulek i odvozených artefaktů.

    Returns:
        OK po zápisu; REFUSED pro neplatné vstupy nebo nespárované plány a zprávy.
    """
    codes = load_diagnosis_codes(paths.candidates)
    shapes = read_manifest(paths.manifest)
    SyntheticMimicExport(
        PlansFile(paths.plans),
        CorpusDirectory(paths.corpus),
        SyntheticMimicTables(
            directory=paths.discharge.parent,
            files={
                "discharge": paths.discharge,
                "diagnoses_icd": paths.diagnoses,
                "procedures_icd": paths.procedures,
                "prescriptions": paths.prescriptions,
                "patients": paths.patients,
            },
            artifacts=paths.artifacts,
        ),
    ).run(codes, shapes)
    return ExitCode.OK
