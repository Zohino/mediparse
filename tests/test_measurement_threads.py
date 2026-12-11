"""Obnova nastavení výpočetních vláken po měření."""

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from mediparse.infrastructure.measurement_threads import ProcessThreads


def test_blas_threads_are_restored() -> None:
    """OpenBLAS během okna používá dvě vlákna a po něm původní počet."""
    np.zeros((2, 2)) @ np.ones((2, 2))
    before = [
        item["num_threads"]
        for item in threadpool_info()
        if item["internal_api"] == "openblas"
    ]
    assert before
    with ProcessThreads().limit(2):
        assert [
            item["num_threads"]
            for item in threadpool_info()
            if item["internal_api"] == "openblas"
        ] == [2] * len(before)
    assert [
        item["num_threads"]
        for item in threadpool_info()
        if item["internal_api"] == "openblas"
    ] == before


def test_torch_threads_are_restored() -> None:
    """Na prostředí s torch se obnoví i jeho vlastní počet vláken."""
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    with ProcessThreads().limit(2):
        assert torch.get_num_threads() == 2
    assert torch.get_num_threads() == before
