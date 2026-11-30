"""Rozhodnutí o cache a publikace pouze úspěšného měření."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.application.cached_measurement import CachedMeasurement

if TYPE_CHECKING:
    from collections.abc import Generator


def test_current_cache_skips_measurement() -> None:
    """Platný klíč neotevře transakci ani měření."""
    cache = Mock(source="cache")
    cache.key.return_value = "key"
    cache.is_current.return_value = True
    measurement = Mock()
    assert CachedMeasurement(cache, measurement).run() is False
    cache.is_current.assert_called_once_with("key")
    cache.pending.assert_not_called()
    measurement.measure.assert_not_called()


def test_pending_cache_receives_measured_sink() -> None:
    """Stejný klíč ověřuje i publikuje měření do poskytnutého sinku."""
    cache = Mock(source="cache")
    cache.key.return_value = "key"
    cache.is_current.return_value = False
    sink = object()
    cache.pending.return_value.__enter__ = Mock(return_value=sink)
    cache.pending.return_value.__exit__ = Mock(return_value=False)
    measurement = Mock()
    measurement.measure.return_value = 5
    assert CachedMeasurement(cache, measurement).run() is True
    cache.is_current.assert_called_once_with("key")
    cache.pending.assert_called_once_with("key")
    measurement.measure.assert_called_once_with(sink)


def test_failed_measurement_does_not_publish() -> None:
    """Výjimka projde ven a transakce se úspěšně neuzavře."""
    published = []

    @contextmanager
    def pending(key: str) -> Generator[object]:
        assert key == "key"
        try:
            yield object()
        except ValueError:
            published.append(False)
            raise
        else:
            published.append(True)

    cache = Mock(source="cache", pending=pending)
    cache.key.return_value = "key"
    cache.is_current.return_value = False
    measurement = Mock()
    measurement.measure.side_effect = ValueError("measurement")
    with pytest.raises(ValueError, match="measurement"):
        CachedMeasurement(cache, measurement).run()
    assert published == [False]
