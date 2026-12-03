"""Ruční počty hotových klíčů plánu po shardech."""

from __future__ import annotations

import sys
import tracemalloc
from typing import TYPE_CHECKING

import pytest

from tests.support import TRANSLATION, load_script
from tests.workdir_support import key, request, write_large_plan, write_workdir

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import ModuleType


@pytest.fixture
def progress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """Načte lokální přehled a nastaví pracovní adresář.

    Returns:
        Modul přehledu.
    """
    monkeypatch.setattr(sys, "argv", ["progress.py", "--workdir", str(tmp_path)])
    return load_script(TRANSLATION / "progress.py", monkeypatch)


def test_progress_counts_done_and_pending_keys_per_shard(
    progress: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Počítá jedinečné klíče plánu, hotové mimo plán vynechá."""
    write_workdir(
        tmp_path,
        [request(f"n{n}", key(n), "syntetika") for n in [0, 1, 2, 3, 4, 5, 0]],
        [],
        [{"key": key(3)}, {"key": key(9)}],
    )
    for shard, number in ((0, 0), (1, 4)):
        (tmp_path / f"outputs.{shard}-of-3.jsonl").write_text(
            '{"key": "' + key(number) + '"}\n', encoding="utf-8"
        )
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shards", "3"])
    assert progress.main() == 1
    assert caplog.messages == [
        "Shard 0 z 3: hotovo 2 z 2 klíčů, zbývá 0.",
        "Shard 1 z 3: hotovo 1 z 2 klíčů, zbývá 1.",
        "Shard 2 z 3: hotovo 0 z 2 klíčů, zbývá 2.",
        "Celkem: hotovo 3 z 6 klíčů, zbývá 3.",
    ]


def test_progress_returns_zero_when_every_key_is_done(
    progress: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Hotový plán vrací nulu i s výchozím počtem shardů."""
    write_workdir(
        tmp_path,
        [request(f"n{n}", key(n), "syntetika") for n in range(2)],
        [],
        [{"key": key(0)}, {"key": key(1)}],
    )
    assert progress.main() == 0
    assert caplog.messages == [
        "Shard 0 z 1: hotovo 2 z 2 klíčů, zbývá 0.",
        "Celkem: hotovo 2 z 2 klíčů, zbývá 0.",
    ]


def test_progress_ignores_torn_tail_of_running_shard(
    progress: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Přehled nepočítá ani nemění neukončený záznam."""
    write_workdir(tmp_path, [request("n0", key(0), "syntetika")], [], [])
    path = tmp_path / "outputs.jsonl"
    content = ('{"key": "' + key(0)).encode()
    path.write_bytes(content)
    assert progress.main() == 1
    assert "Celkem: hotovo 0 z 1 klíčů, zbývá 1." in caplog.messages
    assert path.read_bytes() == content


def test_progress_rejects_zero_shards(
    progress: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Počet shardů musí být kladný."""
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shards", "0"])
    with pytest.raises(SystemExit) as error:
        progress.main()
    assert error.value.code == 2


def test_progress_peak_memory_is_one_request(
    progress: ModuleType,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """Dva miliony velkých tokenů se do paměti nenačtou najednou."""
    write_large_plan(tmp_path)
    tracemalloc.start()
    try:
        assert progress.main() == 0
        _, peak = tracemalloc.get_traced_memory()
        record_property("peak_bytes", peak)
        assert peak < 40_000_000
    finally:
        tracemalloc.stop()
