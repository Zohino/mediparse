"""Vstupní body měření nákladů extrakce a jejich tabulky."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Final, Self

from mediparse.application.cost_measurement import CostMeasurement
from mediparse.application.extraction_costs import (
    ExtractionCostsRun,
    ExtractionCostsTable,
    ExtractionPath,
    MeasuredModel,
)
from mediparse.domain.extraction_costs import ExtractionCosts
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_mentions import MentionManifest
from mediparse.domain.note_slots import RULES_METHOD, SlotManifest
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.entity_extraction import (
    ExtractionConfigPaths,
    config_artifacts,
    load_slot_rules,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.mention_tagging import PACKAGES
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.extraction_costs_table import ParquetExtractionCosts
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_file import parse_config_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.measurement_threads import ProcessThreads
from mediparse.infrastructure.ner_config import load_ner_config
from mediparse.infrastructure.ner_tagger import prepare_tagger
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.perf_clock import PerfCounterClock
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.application.ports.experiment import Clock, CpuPackageEnergy
    from mediparse.application.ports.extraction import MentionTagger
    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.representation import Device

SENTENCE_BATCH: Final = 128
TRANSFORMER_CPU_SENTENCE_BATCH: Final = 32


@dataclass(frozen=True, kw_only=True)
class ExtractionCostsPaths(ExtractionConfigPaths):
    """Cesty vzorkované kohorty a manifestů zveřejněné extrakce."""

    cohort: Path
    protocol: Path
    slots_manifest: Path
    costs: Path
    ner_config: Path | None = None
    mentions_manifest: Path | None = None

    @classmethod
    def of(cls, inputs: Mapping[str, str], output: str) -> Self:
        """Složí cesty z pojmenovaných vstupů pravidla.

        Returns:
            Cesty měření s volitelným původem modelových nálezů.
        """
        return cls(
            **{
                name: Path(inputs[name])
                for name in (
                    "cohort",
                    "terms",
                    "candidates",
                    "lexicon",
                    "categories",
                    "selection",
                    "assertion",
                    "protocol",
                    "slots_manifest",
                )
            },
            ner_config=Path(p) if (p := inputs.get("ner_config")) else None,
            mentions_manifest=Path(p)
            if (p := inputs.get("mentions_manifest"))
            else None,
            costs=Path(output),
        )


@dataclass(frozen=True)
class _ConfiguredPath:
    paths: ExtractionConfigPaths
    tagger: Callable[[], MentionTagger] | None

    def load(self) -> ExtractionPath:
        rules = load_slot_rules(self.paths)
        return ExtractionPath(
            rules,
            GazetteerSearch(rules.gazetteer),
            self.tagger() if self.tagger else None,
        )


def main(
    *, paths: ExtractionCostsPaths, method: str, device: Device, threads: int, log: Path
) -> ExitCode:
    """Nastaví log a provozní adaptéry měření.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        method=method,
        device=device,
        threads=threads,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
        package_energy=WindowsPackageEnergy(),
        clock=PerfCounterClock(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
    )


@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    paths: ExtractionCostsPaths,
    method: str,
    device: Device,
    threads: int,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
    package_energy: CpuPackageEnergy,
    clock: Clock,
    cuda_visible_devices: str | None,
    cuda_device_order: str | None,
) -> ExitCode:
    """Ověří přístup k datům a složí měření celých cest.

    Returns:
        OK po zápisu, REFUSED pro neplatný vstup nebo původ.

    Raises:
        InvalidInputError: Pravidla žádají GPU nebo modelu chybí konfigurace a manifest.
    """
    check_inputs_access(environ, (paths.cohort,))
    if method == RULES_METHOD and device != "cpu":
        msg = "Pravidla rules vyžadují device cpu."
        raise InvalidInputError(msg)
    if method == RULES_METHOD and (
        paths.ner_config is not None or paths.mentions_manifest is not None
    ):
        msg = "Pravidla rules nepřijímají ner_config ani mentions_manifest."
        raise InvalidInputError(msg)
    protocol = LoadedFile(paths.protocol, load_measurement_protocol).read()
    model = None
    tagger = None
    if method != RULES_METHOD:
        if paths.ner_config is None or paths.mentions_manifest is None:
            msg = "Model vyžaduje ner_config a mentions_manifest."
            raise InvalidInputError(msg)
        config = LoadedFile(paths.ner_config, load_ner_config).read()
        if method not in config.value.models:
            msg = "Neznámý model označování zmínek."
            raise InvalidInputError(msg)
        selected = config.value.models[method]
        sentence_batch = (
            TRANSFORMER_CPU_SENTENCE_BATCH
            if selected.library == "transformers" and device == "cpu"
            else SENTENCE_BATCH
        )
        model = MeasuredModel(
            config,
            LoadedFile(
                paths.mentions_manifest,
                lambda path: parse_config_file(
                    path, MentionManifest.model_validate_json
                ),
            ),
            sentence_batch,
        )
        tagger = prepare_tagger(
            config.value, selected, device=device, sentence_batch=sentence_batch
        )
    ExtractionCostsRun(
        method=method,
        device=device,
        measurement=CostMeasurement(
            clock=clock,
            plan=protocol.value.latency,
            hardware=MonitoredHardware(cuda_visible_devices, cuda_device_order),
            package_energy=package_energy,
            threads=ProcessThreads(),
            thread_count=min(threads, protocol.value.max_threads),
            random_source=Random,
        ),
        protocol=protocol,
        cohort=FileArtifact(paths.cohort),
        configs=config_artifacts(paths),
        slots_manifest=LoadedFile(
            paths.slots_manifest,
            lambda path: parse_config_file(path, SlotManifest.model_validate_json),
        ),
        texts=ParquetNoteTexts(paths.cohort),
        source=_ConfiguredPath(paths, tagger),
        environment=InstalledEnvironment(
            PACKAGES if model else ("python", "pyarrow", "pydantic"), revision
        ),
        sink=JsonModelFile(paths.costs),
        model=model,
    ).run()
    return ExitCode.OK


def main_table(
    *, costs: tuple[Path, ...], cost_model: Path, output: Path, log: Path
) -> ExitCode:
    """Nastaví log a složí veřejnou tabulku.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run_table(costs=costs, cost_model=cost_model, output=output)


@refusing_invalid_input
def run_table(*, costs: tuple[Path, ...], cost_model: Path, output: Path) -> ExitCode:
    """Převede měření JSON na veřejný parquet.

    Returns:
        OK po zápisu, REFUSED pro nesrovnatelná měření.
    """
    ExtractionCostsTable(
        costs=tuple(
            LoadedFile(
                path,
                lambda path: parse_config_file(
                    path, ExtractionCosts.model_validate_json
                ),
            )
            for path in costs
        ),
        cost_model=LoadedFile(cost_model, load_cost_model),
        sink=ParquetExtractionCosts(output),
    ).run()
    return ExitCode.OK
