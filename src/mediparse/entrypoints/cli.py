"""Společné chování konzolových skriptů: odmítnutí kroku a argumenty validované doménou."""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.repository_layout import RESULTS_ROOT

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)


def configure_logging(log: Path | None = None) -> None:
    """Diagnostika ve formátu čas, úroveň, zpráva; knihovny až od WARNING.

    Args:
        log: Soubor logu kroku Snakemake; chyby jdou navíc na stderr. Bez něj jde
            veškerá diagnostika na stderr.
    """
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s", filename=log, encoding="utf-8"
    )
    if log is not None:
        console = logging.StreamHandler()
        console.setLevel(logging.ERROR)
        console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logging.getLogger().addHandler(console)
    logging.getLogger("mediparse").setLevel(logging.INFO)


def refusing_invalid_input[**P](run: Callable[P, ExitCode]) -> Callable[P, ExitCode]:
    """Krok, který odmítl běžet (``InvalidInputError``), ukončí příkaz hláškou a kódem REFUSED.

    Odmítnutím je chybějící nebo neplatný vstup, config či data a porušený předpoklad
    kroku, třeba práh DUA. Jiné výjimky projdou jako traceback.

    Returns:
        Vstupní bod se stejnými argumenty.
    """

    @functools.wraps(run)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> ExitCode:
        try:
            return run(*args, **kwargs)
        except InvalidInputError as error:
            logger.error("%s", error)
            return ExitCode.REFUSED

    return guarded


def command[**P](run: Callable[P, ExitCode]) -> Callable[P, ExitCode]:
    """Označí příkaz Typer a převede doménové odmítnutí na návratový kód.

    Returns:
        Příkaz se stejnou signaturou a zpracováním neplatných vstupů.
    """
    # Samostatné jméno dovoluje ruffu zachovat runtime anotace jen pro Typer.
    return refusing_invalid_input(run)


def argument[T](parse: Callable[[str], T]) -> Callable[[str], T]:
    """Parser Typer z doménové validace se zachováním hlášky domény.

    Returns:
        Funkce pro ``parser=`` u volby Typer.
    """

    def checked(value: str) -> T:
        try:
            return parse(value)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error

    return checked


DataOption = Annotated[
    Path, typer.Option(help="Kořen řádkových dat mimo veřejné results/.")
]
ResultsOption = Annotated[Path, typer.Option(help="Kořen veřejných výsledků.")]
RootOption = Annotated[Path, typer.Option(help="Kořen repozitáře.")]


def invoke[**P](
    command: Callable[P, ExitCode],
    argv: Sequence[str] | None = None,
    *,
    description: str | None = None,
    obj: object = None,
) -> ExitCode:
    """Spustí příkaz Typer a zachová jeho návratový kód.

    Returns:
        Kód příkazu nebo chyby použití.

    Raises:
        SystemExit: Přerušení nebo kód mimo kontrakt příkazů.
        AssertionError: Typer neskončil v samostatném režimu.
    """

    # Typer návrat příkazu zahazuje; explicitní Exit ho přenese do procesu.
    @functools.wraps(command)
    def exiting(*args: P.args, **kwargs: P.kwargs) -> None:
        raise typer.Exit(command(*args, **kwargs))

    app = typer.Typer(add_completion=False, rich_markup_mode=None)
    app.command(help=description)(exiting)
    try:
        app(None if argv is None else list(argv), obj=obj)
    except SystemExit as stop:
        if stop.code not in ExitCode:
            raise
        return ExitCode(stop.code)
    msg = "Samostatný příkaz Typer musí skončit SystemExit."
    raise AssertionError(msg)


def check_private_paths(*paths: Path, results: Path = RESULTS_ROOT) -> None:
    """Odmítne řádková data nebo scratch pod veřejnými výsledky.

    Raises:
        InvalidInputError: Soukromá cesta leží pod výsledky.
    """
    for path in paths:
        if any(
            path.resolve().is_relative_to(root.resolve())
            for root in (results, RESULTS_ROOT)
        ):
            msg = f"Řádková data a scratch musí ležet mimo veřejné výsledky: {path}"
            raise InvalidInputError(msg)
