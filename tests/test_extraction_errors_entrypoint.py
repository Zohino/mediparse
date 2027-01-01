"""Ruční výsledky rozboru a odmítnutí nesouhlasících vstupů S85."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.extraction_errors import run
from mediparse.infrastructure.file_digest import file_sha256
from tests.extraction_errors_support import errors_inputs
from tests.support import fixed_revision

if TYPE_CHECKING:
    from pathlib import Path


def test_errors_of_constructed_cohort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Všechny veřejné součty souhlasí s ručním orákulem T4."""
    paths = errors_inputs(tmp_path)
    with caplog.at_level(logging.INFO):
        assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    errors = pq.read_table(paths.errors).to_pylist()
    expected = {
        ("diabetes", "tp", "unexplained", None): 1,
        ("heparin", "tp", "unexplained", None): 1,
        ("216", "tp", "unexplained", None): 1,
        ("copd", "tp", "uncertain", "assertion"): 1,
        ("copd", "fp", "contradicted", "assertion"): 1,
        ("copd", "fp", "unexplained", None): 1,
        ("atrial_fibrillation", "fp", "uncertain", "assertion"): 1,
        ("sepsis", "fp", "unexplained", None): 1,
        ("magnesium citrate", "fp", "other_category", "slot"): 1,
        ("aspirin", "fn", "other_category", "slot"): 1,
        ("aspirin", "fn", "no_term", "entity"): 1,
        ("pneumonia", "fn", "negated", "assertion"): 1,
    }
    for method in paths.methods:
        actual = {
            (r["entity"], r["outcome"], r["cause"], r["layer"]): r["pairs"]
            for r in errors
            if r["method"] == method
        }
        wanted = expected.copy()
        if method != "rules":
            del wanted["heparin", "tp", "unexplained", None]
            wanted["heparin", "fn", "model_missed", "entity"] = 1
        assert actual == wanted
    assert Counter({
        outcome: sum(
            r["pairs"]
            for r in errors
            if r["method"] == "rules" and r["outcome"] == outcome
        )
        for outcome in ("tp", "fp", "fn")
    }) == {"tp": 4, "fp": 5, "fn": 3}
    expressions = pq.read_table(paths.expressions).to_pylist()
    assert {
        r["expression"]: tuple(
            r[k] for k in ("pairs", "coded", "sole_pairs", "sole_coded")
        )
        for r in expressions
    } == {
        "COPD": (3, 1, 3, 1),
        "diabetes": (1, 1, 1, 1),
        "heparin": (1, 1, 1, 1),
        "intubated": (1, 1, 1, 1),
        "atrial fibrillation": (1, 0, 1, 0),
        "sepsis": (1, 0, 1, 0),
        "magnesium citrate": (1, 0, 1, 0),
    }
    cues = pq.read_table(paths.cues).to_pylist()
    assert {
        (r["entity"], r["status"], r["cue"]): tuple(
            r[k] for k in ("pairs", "coded", "affirmed_pairs", "affirmed_coded")
        )
        for r in cues
    } == {
        ("pneumonia", "negated", "no"): (2, 1, 0, 0),
        ("copd", "uncertain", "possible"): (1, 1, 2, 0),
        ("atrial_fibrillation", "uncertain", "possible"): (1, 0, 0, 0),
        ("R07", "hypothetical", "return for"): (1, 0, 0, 0),
    }
    assert (
        "synthetic-note-"
        not in str(errors + expressions + cues)
        + paths.manifest.read_text(encoding="utf-8")
        + caplog.text
    )
    assert pq.read_table(paths.evidence).column_names == [
        "note_id",
        "category",
        "entity_class",
        "entity",
        "status",
        "cue",
        "expression",
        "mentions",
        "start",
    ]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("slots", "slots_sha256"),
        ("reference", "reference_sha256"),
        ("cohort", "cohort_sha256"),
        ("assertion", "configs_sha256"),
        ("missing_rules", "rules"),
        ("missing_row", "Zmínky neodpovídají nálezům pravidel"),
        ("changed_status", "Zmínky neodpovídají nálezům pravidel"),
        ("outside_rules", "Zmínky neodpovídají nálezům pravidel"),
    ],
)
def test_foreign_input_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str, reason: str
) -> None:
    """Cizí původ i přepočtené nekonzistentní nálezy zastaví publikaci T5."""
    paths = errors_inputs(tmp_path)
    if case in {"slots", "reference", "cohort"}:
        path = paths.slots[1] if case == "slots" else getattr(paths, case)
        path.write_bytes(path.read_bytes() + b"foreign")
    elif case == "assertion":
        config = json.loads(paths.assertion.read_text(encoding="utf-8"))
        config["cues"]["uncertain"]["before"].append("perhaps synthetic")
        path = tmp_path / "assertion.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        paths = replace(paths, assertion=path)
    elif case == "missing_rules":
        paths = replace(
            paths,
            methods=paths.methods[1:],
            slots=paths.slots[1:],
            slots_manifests=paths.slots_manifests[1:],
        )
    else:
        index = 1 if case == "outside_rules" else 0
        table = pq.read_table(paths.slots[index])
        rows = table.to_pylist()
        manifest_path = paths.slots_manifests[index]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = next(
            r
            for r in rows
            if r["entity"] == "copd" and r["note_id"] == "synthetic-note-a"
        )
        counts = manifest["counts"]["diagnoses"]["copd"]
        if case == "missing_row":
            rows.remove(row)
            counts["affirmed"] -= 1
        elif case == "changed_status":
            row["status"] = "uncertain"
            counts["affirmed"] -= 1
            counts["uncertain"] += 1
        else:
            rows.append(row | {"note_id": "synthetic-note-b"})
            counts["affirmed"] += 1
        pq.write_table(
            pa.Table.from_pylist(rows, schema=table.schema), paths.slots[index]
        )
        manifest["slots_sha256"] = file_sha256(paths.slots[index])
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert reason in caplog.text
    assert "synthetic-note-" not in caplog.text
    assert not paths.errors.parent.exists()
