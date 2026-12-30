"""Ruční orákulum překryvu úseků S77."""

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer import Gazetteer
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.mention_linking import linked_spans
from mediparse.domain.mention_span import MentionSpan


def test_linked_spans() -> None:
    """Překryv zachová celý výraz, sousedství nepočítá."""
    gazetteer = Gazetteer(
        phrases={
            name: frozenset({Entity(EntityClass.DIAGNOSES, name)})
            for name in ("pneumonia", "diabetes", "diabetes insipidus")
        },
        acronyms={},
    )
    terms = GazetteerSearch(gazetteer).mentions(
        "Severe pneumonia, diabetes insipidus and unsteady gait."
    )
    assert tuple(terms) == (MentionSpan(7, 16), MentionSpan(18, 36))
    for span, expected in (
        ((0, 16), ((7, 16),)),
        ((18, 26), ((18, 36),)),
        ((41, 54), ()),
        ((16, 18), ()),
    ):
        assert linked_spans(terms, MentionSpan(*span)) == expected
