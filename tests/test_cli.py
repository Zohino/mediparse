"""Konzolové skripty: chybějící vstupní soubor skončí kódem REFUSED a argumenty validuje doména."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import typer

from mediparse.domain.digest import commit_sha
from mediparse.entrypoints import (
    eda_note_features,
    eda_note_tokens,
    stage_refinement,
    stage_tuning,
    translation_cohort,
    translation_sample,
)
from mediparse.entrypoints.cli import argument, configure_logging, invoke
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.synthetic.entrypoints import (
    corpus_audit,
    corpus_consistency,
    corpus_gate,
    corpus_provenance,
    eda_synthetic_tables,
    synthetic_parameters,
    synthetic_plans,
    translation_provenance,
    verbalization_prompt,
)
from tests.support import (
    COMMIT,
    GENERATION_ARGS,
    REPOSITORY_PLANS,
    REPOSITORY_TEMPLATE,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import ModuleType

PROVENANCE = [f"--{name}={value}" for name, value in GENERATION_ARGS.items()]


def _commands(root: Path, missing: Path) -> dict[str, Callable[[], ExitCode]]:
    return {
        "sample-plans": lambda: synthetic_plans.run([
            f"--config={missing}",
            f"--output={root / 'plans.jsonl'}",
            f"--labels={root / 'labels.csv'}",
        ]),
        "verbalization-prompt": lambda: verbalization_prompt.run([
            "90000001-DS-1",
            f"--config={missing}",
            f"--plans={REPOSITORY_PLANS}",
            f"--template={REPOSITORY_TEMPLATE}",
        ]),
        "corpus-check": lambda: corpus_consistency.run([
            f"--corpus={root}",
            f"--plans={REPOSITORY_PLANS}",
            f"--config={missing}",
        ]),
        "corpus-gate": lambda: corpus_gate.run([
            f"--corpus={root}",
            f"--tables={missing}",
        ]),
        "corpus-audit": lambda: corpus_audit.run(
            [
                f"--root={root}",
                f"--reference={root / 'discharge.csv.gz'}",
                f"--report={root / 'report.json'}",
                f"--commit={COMMIT}",
            ],
            {},
        ),
        "corpus-provenance": lambda: corpus_provenance.run([
            *PROVENANCE,
            f"--root={root}",
        ]),
    }


@pytest.mark.parametrize("command", list(_commands(Path(), Path())))
def test_missing_input_file_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, command: str
) -> None:
    """Chybějící config nebo tabulky příkaz odmítne hláškou se jménem souboru, ne tracebackem."""
    missing = tmp_path / "missing.json"

    assert _commands(tmp_path, missing)[command]() == ExitCode.REFUSED
    expected = {
        "corpus-audit": tmp_path / "config/mimic_tables.json",
        "corpus-provenance": tmp_path / "config/verbalization_template.md",
    }.get(command, missing)
    assert any(
        record.levelno == logging.ERROR and str(expected) in record.getMessage()
        for record in caplog.records
    )


def test_argument_reports_domain_message() -> None:
    """Chyba doménové validace se v Typeru ukáže s hláškou domény."""
    with pytest.raises(typer.BadParameter, match="SHA-1"):
        argument(commit_sha)("abc123")


@contextlib.contextmanager
def _bare_root_logger() -> Generator[None]:
    """Kořenový logger bez handlerů pytestu; původní stav vrátí při opuštění kontextu."""
    root = logging.getLogger()
    package = logging.getLogger("mediparse")
    handlers, level = root.handlers[:], package.level
    root.handlers.clear()
    try:
        yield
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = handlers
        package.setLevel(level)


def test_configure_logging_writes_to_log_file(tmp_path: Path) -> None:
    """Krok Snakemake zapisuje diagnostiku do souboru, který pravidlo deklaruje v log:."""
    log = tmp_path / "step.log"

    with _bare_root_logger():
        configure_logging(log)
        logging.getLogger("mediparse.step").info("Zapsáno 2 zpráv.")

        assert "INFO Zapsáno 2 zpráv." in log.read_text(encoding="utf-8")


def test_configure_logging_with_log_file_also_prints_errors_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chyba kroku je vidět i v terminálu, informace zůstává jen v souboru logu."""
    log = tmp_path / "step.log"

    with _bare_root_logger():
        configure_logging(log)
        logging.getLogger("mediparse.step").info("Zapsáno 2 zpráv.")
        logging.getLogger("mediparse.step").error("Revize chybí.")

    err = capsys.readouterr().err
    assert "Revize chybí." in err
    assert "Zapsáno" not in err
    assert "Revize chybí." in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("code", list(ExitCode))
def test_invoke_preserves_exit_code(code: ExitCode) -> None:
    """Návrat příkazu se přenese přes Typer."""

    def command() -> ExitCode:
        return code

    assert invoke(command, []) == code


def test_invoke_rejects_unknown_option() -> None:
    """Chyba použití má kód REFUSED."""
    assert invoke(lambda: ExitCode.OK, ["--unknown"]) == ExitCode.REFUSED


def test_invoke_preserves_interrupt_exit_code() -> None:
    """Typer při přerušení příkazu zachová kód 130."""

    def interrupted() -> ExitCode:
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as stop:
        invoke(interrupted, [])
    assert stop.value.code == 130


def test_invoke_propagates_unexpected_exception() -> None:
    """Neočekávaná výjimka z příkazu projde ven."""

    def failing() -> ExitCode:
        msg = "chyba"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="chyba"):
        invoke(failing, [])


@pytest.mark.parametrize(
    "module",
    [
        corpus_audit,
        corpus_consistency,
        corpus_gate,
        corpus_provenance,
        synthetic_plans,
        verbalization_prompt,
        synthetic_parameters,
        translation_provenance,
        eda_synthetic_tables,
    ],
)
def test_corpus_help_keeps_runtime_annotations(module: ModuleType) -> None:
    """Každý korpusový příkaz načte anotace při sestavení nápovědy."""
    if module is corpus_audit:
        assert module.run(["--help"], {}) == ExitCode.OK
    else:
        assert module.run(["--help"]) == ExitCode.OK


@pytest.mark.parametrize(
    ("module", "input_option"),
    [
        (translation_sample, "--parquet"),
        (eda_note_features, "--parquet"),
        (eda_note_tokens, "--parquet"),
        (translation_cohort, "--cohort"),
    ],
)
def test_private_output_is_refused_before_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    input_option: str,
) -> None:
    """CLI nesmí zapsat texty ani řádky zpráv pod veřejné výsledky."""
    monkeypatch.chdir(tmp_path)
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(
        "sys.argv", ["command", input_option, "P", "--out", "results/x"]
    )
    assert module.main() is ExitCode.REFUSED
    run.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module", [stage_tuning, stage_refinement])
def test_stage_help_explains_conventions_and_jobs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: ModuleType,
) -> None:
    """Nápověda udrží spustitelný příklad a vysvětlí provozní volby."""
    name = "mediparse-" + module.__name__.rsplit(".", 1)[1].replace("_", "-")
    monkeypatch.setattr("sys.argv", [name, "--help"])
    assert module.main() is ExitCode.OK
    help_text = capsys.readouterr().out
    assert f"pixi run --frozen {name} classical --jobs 4" in help_text
    flattened = " ".join(help_text.split())
    for text in (
        "STAGE",
        "config/stage_<stupeň>.json",
        "screening/scratch",
        "refinement/scratch",
        "diagnózy u klasiky a fastTextu",
        "foldy u MultiResCNN",
        "Výsledky na počtu nezávisí",
        "Stupeň 4 --jobs nepoužívá",
    ):
        assert text in flattened
