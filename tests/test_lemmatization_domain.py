"""Souvislé díly tvoří úplný uspořádaný rozklad kohorty."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from mediparse.domain.lemmatization import Shard


@given(total=st.integers(0, 10_000), count=st.integers(1, 50))
def test_shards_partition_all_rows(total: int, count: int) -> None:
    """Spojení dílů obsahuje každý řádek právě jednou a ve správném pořadí."""
    assert [
        row
        for k in range(1, count + 1)
        for row in Shard(index=k, count=count).rows(total)
    ] == list(range(total))


def test_shards_follow_integer_boundaries() -> None:
    """Deset řádků ve třech dílech má ručně vypočtené hranice."""
    assert [Shard(index=k, count=3).rows(10) for k in range(1, 4)] == [
        range(3),
        range(3, 6),
        range(6, 10),
    ]


@pytest.mark.parametrize("index", [0, 4])
def test_rejects_index_outside_shards(index: int) -> None:
    """Index musí označovat existující díl."""
    with pytest.raises(ValidationError):
        Shard(index=index, count=3)
