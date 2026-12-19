"""Sdílený profil vlastnostních testů nezávisí na rychlosti stroje."""

from hypothesis import settings


def test_examples_have_no_deadline() -> None:
    """Příklady ověřují správnost bez časového limitu."""
    assert settings.get_profile("default").deadline is None
