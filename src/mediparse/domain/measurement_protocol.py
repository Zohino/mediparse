"""Protokol měření latence a energie modelů."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from mediparse.domain.costs import LatencyPlan
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from mediparse.domain.environment import Hardware


class MeasurementProtocol(BaseModel):
    """Protokol měření nákladů modelů na referenčním stroji.

    Klasika a embeddingy běží na CPU, sítě a transformer na GPU.
    Model měřený na GPU se vedle toho změří i na CPU; toto doplňkové měření
    vstupuje do nákladů foldů.
    Dávka je 1 a měření po zahřátí řídí ``latency``.
    Latence zahrnuje předzpracování, tokenizaci a všechna
    okna zprávy; vedle p95 se reportuje medián.

    Latence se měří na náhodném vzorku ``latency.samples`` zpráv testové části
    bez opakování (``random.Random(latency.seed)``).

    Energie inference v J = energie pouzdra CPU z čítače RAPL
    (``RAPL_Package0_PKG``) plus energie GPU z NVML. Obě ramena měří okno
    dávkové klasifikace týchž testových zpráv foldu 0 po warmupu
    v ModelInference. Energetické okno zahrnuje i dvě čtení čítače RAPL
    vně hodin dávky; benchmark celého kroku Snakemake se nepoužije.
    Měřená fáze běží s nejvýš ``max_threads`` vlákny, stejně pro všechna ramena
    (šest výkonných jader, více logických vláken přetěžuje CPU); ověření
    souladu s tréninkem na nastavení tréninku.
    Běh mimo referenční stroj se neodmítá, výstup jen nese jeho hardware.
    RAPL i NVML měří celé zařízení včetně klidového odběru u obou ramen
    a klid se ani jednomu neodečítá; na stroji bez čítače je energie nezměřená.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    max_threads: PositiveInt
    latency: LatencyPlan
    reference_cpu: Annotated[str, Field(min_length=1)]
    reference_gpu: Annotated[str, Field(min_length=1)]

    def is_reference_machine(self, hardware: Hardware) -> bool:
        """Ověří CPU a přesně jedno viditelné referenční GPU.

        Obě ramena musí vidět referenční GPU, aby energie NVML obsahovala
        klidový odběr stejně; inference proto GPU neskrývá.

        Returns:
            Zda hardware odpovídá referenčnímu notebooku protokolu.
        """
        return hardware.cpu_model == self.reference_cpu and tuple(
            gpu.name for gpu in hardware.gpus
        ) == (self.reference_gpu,)

    @staticmethod
    def inference_energy_joules(package_joules: float, gpu_joules: float) -> float:
        """Sečte měření energie pouzdra CPU a GPU za okno inference.

        Args:
            package_joules: Energie pouzdra CPU včetně klidového odběru.
            gpu_joules: Energie celého zařízení z NVML včetně klidového odběru.

        Returns:
            Energie inference v joulech.

        Raises:
            InvalidInputError: Některý vstup není konečný nebo je záporný.
        """
        _validate_nonnegative_finite(package_joules, gpu_joules)
        return package_joules + gpu_joules


def _validate_nonnegative_finite(*values: float) -> None:
    if not all(math.isfinite(value) and value >= 0 for value in values):
        msg = "Naměřené hodnoty nebo poměry musí být konečné a nezáporné."
        raise InvalidInputError(msg)
