"""Obnova nastavení výpočetních vláken po měření."""

from importlib import import_module

import pytest
from threadpoolctl import threadpool_info

from mediparse.infrastructure.measurement_threads import ProcessThreads


def test_blas_threads_are_restored() -> None:
    """OpenBLAS během okna změní počet vláken a po něm obnoví původní."""
    import_module("numpy")
    before = [
        item["num_threads"]
        for item in threadpool_info()
        if item["internal_api"] == "openblas"
    ]
    assert before
    target = before[0] + 1
    with ProcessThreads().limit(target):
        assert [
            item["num_threads"]
            for item in threadpool_info()
            if item["internal_api"] == "openblas"
        ] == [target] * len(before)
    assert [
        item["num_threads"]
        for item in threadpool_info()
        if item["internal_api"] == "openblas"
    ] == before


def test_torch_threads_are_restored() -> None:
    """Na prostředí s torch se obnoví i jeho vlastní počet vláken."""
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    target = before + 1
    with ProcessThreads().limit(target):
        assert torch.get_num_threads() == target
    assert torch.get_num_threads() == before
