"""Otisky: celý SHA-1 commitu a otisk sady souborů."""

import hashlib
import operator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain.digest import commit_sha, fingerprint, listing_sha256, text_sha256


def test_fingerprint_ignores_order_but_not_content_or_names() -> None:
    """Otisk nezávisí na pořadí souborů, ale na jejich obsahu i jménech ano."""
    files = [("en/a.txt", b"one"), ("cs/a.txt", b"two")]
    base = fingerprint(files)

    assert fingerprint(reversed(files)) == base
    assert fingerprint([("en/a.txt", b"one!"), ("cs/a.txt", b"two")]) != base
    assert fingerprint([("en/b.txt", b"one"), ("cs/a.txt", b"two")]) != base


@pytest.mark.parametrize("value", ["abc123", "HEAD", "C" * 40, "c" * 41])
def test_commit_sha_rejects_anything_but_full_hash(value: str) -> None:
    """Commit je jen celý SHA-1 hash malými písmeny."""
    with pytest.raises(ValueError, match="SHA-1"):
        commit_sha(value)


def test_text_sha256_preserves_utf8_bytes() -> None:
    """Otisk zachová diakritiku i CRLF."""
    assert text_sha256("č\r\n") == hashlib.sha256(b"\xc4\x8d\r\n").hexdigest()


@given(st.lists(st.tuples(st.text(), st.binary()), unique_by=operator.itemgetter(0)))
def test_listing_sha256_matches_fingerprint_of_contents(
    files: list[tuple[str, bytes]],
) -> None:
    """Hotové otisky dávají stejný seznam jako původní obsahy."""
    assert listing_sha256(
        (n, hashlib.sha256(b).hexdigest()) for n, b in files
    ) == fingerprint(files)
