"""Popisný model energie tréninku a provozu a jejich bod zvratu."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.identity import RowId
from mediparse.domain.measurement import JOULES_PER_KWH


class CostModel(BaseModel):
    """Odhad energie CPU tréninku a wattmetru z TDP na jádro, převod energie na cenu elektřiny.

    Metoda Green Algorithms (Lannelongue a kol., 2021, arXiv:2007.07610)
    odhaduje energii CPU z TDP na jádro a CPU-sekund. AMD EPYC 7543, 225 W / 32 jader
    (AMD, https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7543.html,
    zdroj k 2026-12-19). AMD EPYC 9474F, 360 W / 48 jader = 7,5 W (AMD, datasheet
    EPYC 9004, zdroj k 2026-12-23). Core Ultra 9 185H: Processor Base Power 45 W / 16 jader
    (6P + 8E + 2LP) = 2,8125 W; Intel, specifikace SKU 236849, ověřeno 2026-11-15.
    Směr odchylky odhadu není znám: jednovláknová zátěž v turbu bere víc,
    souběh dvou vláken jednoho jádra méně.

    Cena 7,0108 Kč/kWh pochází z Eurostatu
    nrg_pc_204, ČR, domácnosti 2 500 až 4 999 kWh, všechny daně, 2026-S1
    (aktualizace 2026-10-19). Nejde o plné TCO; energie inference je změřená (D32).
    Rozsah cen 4,2886 až 7,5199 Kč/kWh pochází z Eurostatu nrg_pc_205,
    ČR, firemní pásma 2 000 až 19 999 MWh a pod 20 MWh, všechny daně,
    2026-S1 (aktualizace 2026-10-19); základ je cena domácností.

    Přímé emise CO₂: MPO, Oddělení analýz a datové podpory koncepcí,
    „Hodnota emisního faktoru CO2 z výroby a spotřeby elektřiny v roce 2025“,
    duben 2026, tabulka 1: 0,33 t CO₂/MWh hrubé výroby v ČR, bez dovozu,
    vývozu a životního cyklu (ověřeno 2026-12-24).
    https://mpo.gov.cz/assets/cz/energetika/statistika/elektrina-a-teplo/2026/4/Metodika-emisni-faktor-CO2_elektrina_2025.pdf
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    cpu_watts_per_core: dict[str, Annotated[float, Field(gt=0)]]
    electricity_czk_per_kwh: Annotated[float, Field(gt=0)]
    electricity_kg_co2_per_kwh: Annotated[float, Field(gt=0)]
    reference_row: RowId
    electricity_czk_per_kwh_min: Annotated[float, Field(gt=0)]
    electricity_czk_per_kwh_max: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def ordered_prices(self) -> Self:
        """Ověří, že základní cena leží mezi mezemi.

        Returns:
            Ověřený model.

        Raises:
            ValueError: Ceny nejsou vzestupně.
        """
        if (
            not self.electricity_czk_per_kwh_min
            <= self.electricity_czk_per_kwh
            <= self.electricity_czk_per_kwh_max
        ):
            msg = "Cena elektřiny musí splnit nejnižší ≤ základ ≤ nejvyšší."
            raise ValueError(msg)
        return self

    def cost_range_czk(
        self, energy_kwh: float | None
    ) -> tuple[float | None, float | None]:
        """Převede energii při nejnižší a nejvyšší ceně elektřiny.

        Returns:
            Obě meze ceny, při nezměřené energii dvě None.
        """
        if energy_kwh is None:
            return None, None
        return (
            energy_kwh * self.electricity_czk_per_kwh_min,
            energy_kwh * self.electricity_czk_per_kwh_max,
        )

    def estimated_cpu_joules(self, cpu_model: str, cpu_seconds: float) -> float | None:
        """Odhadne energii CPU ze známého příkonu na jádro.

        Returns:
            Energie v joulech, při neznámém CPU None.
        """
        watts = self.cpu_watts_per_core.get(cpu_model)
        return None if watts is None else cpu_seconds * watts

    def training_energy_kwh(
        self, cpu_model: str, cpu_seconds: float | None, gpu_kwh: float | None
    ) -> float | None:
        """Sečte odhad CPU a měření GPU stejného foldu.

        Returns:
            Energie v kWh, při neznámém CPU či chybějícím měření None.
        """
        if cpu_seconds is None or gpu_kwh is None:
            return None
        joules = self.estimated_cpu_joules(cpu_model, cpu_seconds)
        return None if joules is None else joules / JOULES_PER_KWH + gpu_kwh

    def cost_czk(self, energy_kwh: float | None) -> float | None:
        """Převede energii na cenu elektřiny.

        Returns:
            Cena v Kč, nezměřená energie zůstane None.
        """
        return None if energy_kwh is None else energy_kwh * self.electricity_czk_per_kwh

    def co2_kg(self, energy_kwh: float | None) -> float | None:
        """Převede celou energii na přímé emise CO₂.

        Returns:
            Emise v kg, nezměřená energie zůstane None.
        """
        return (
            None if energy_kwh is None else energy_kwh * self.electricity_kg_co2_per_kwh
        )


class BreakEven(StrEnum):
    """Vztah celkových cen řádku a reference při rostoucím provozu."""

    ROW_CHEAPER = "row_cheaper"
    REFERENCE_CHEAPER = "reference_cheaper"
    ROW_PAYS_OFF = "row_pays_off"
    REFERENCE_PAYS_OFF = "reference_pays_off"
    EQUAL = "equal"


@dataclass(frozen=True)
class EnergyCost:
    """Fixní energie tréninku a jednotková energie provozu."""

    training_kwh: float
    inference_joules_per_note: float

    def operation_matches_training_notes(self) -> float | None:
        """Určí objem, kdy provoz spotřebuje energii tréninku.

        Returns:
            Počet zpráv, při provozu 0 J None.
        """
        return (
            self.training_kwh * JOULES_PER_KWH / self.inference_joules_per_note
            if self.inference_joules_per_note
            else None
        )

    def break_even(self, reference: EnergyCost) -> tuple[BreakEven, float | None]:
        """Porovná ceny a při opačných rozdílech najde průsečík.

        Returns:
            Pojmenovaný vztah a případný kladný počet zpráv průsečíku.
        """
        training = self.training_kwh - reference.training_kwh
        inference = self.inference_joules_per_note - reference.inference_joules_per_note
        if training > 0 and inference < 0:
            return BreakEven.ROW_PAYS_OFF, -training * JOULES_PER_KWH / inference
        if training < 0 and inference > 0:
            return BreakEven.REFERENCE_PAYS_OFF, -training * JOULES_PER_KWH / inference
        if training > 0 or inference > 0:
            return BreakEven.REFERENCE_CHEAPER, None
        if training < 0 or inference < 0:
            return BreakEven.ROW_CHEAPER, None
        return BreakEven.EQUAL, None


def czk_per_avoided(extra_czk: float, avoided: float) -> float | None:
    """Vyčíslí příplatek za odstraněné odlišné rozhodnutí vůči ICD.

    Returns:
        Poměr jen při kladném příplatku i snížení počtu odlišných rozhodnutí.
    """
    return extra_czk / avoided if extra_czk > 0 and avoided > 0 else None
