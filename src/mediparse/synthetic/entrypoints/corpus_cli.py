"""Sdílené anotace voleb korpusových příkazů."""

from pathlib import Path
from typing import Annotated

import typer

CorpusOption = Annotated[Path, typer.Option(help="kořen syntetického korpusu")]
SamplerConfigOption = Annotated[Path, typer.Option(help="konfigurace vzorkovače")]
TablesOption = Annotated[
    Path, typer.Option(help="config tabulek MIMIC s oficiálními otisky")
]
PlansOption = Annotated[Path, typer.Option(help="soubor plánů JSON Lines")]
TemplateOption = Annotated[Path, typer.Option(help="šablona instrukcí verbalizace")]
