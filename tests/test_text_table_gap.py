"""Ruční počty nesouladu nad konstruovanými zprávami S80."""

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_entity import Entity, selected_entities
from mediparse.domain.extraction_scope import EntityClass, EntityScope
from mediparse.domain.note_slots import COUNTED_STATUSES, SlotManifest
from mediparse.domain.text_table_gap import (
    SharedCounts,
    TextCounts,
    entity_gaps,
    summarize_gaps,
)
from mediparse.infrastructure.extraction_config import load_entity_selection
from tests.note_slots_support import SLOTS
from tests.support import REPOSITORY_ENTITY_SELECTION, fixed_revision
from tests.text_table_gap_support import (
    assert_summary,
    reference_manifest,
    repository_categories,
)


def test_gaps_of_constructed_notes() -> None:
    """Oba směry a celá zpráva odpovídají nezávislému orákulu T1."""
    categories = repository_categories()
    slots = SlotManifest(
        slots_sha256="0" * 64,
        cohort_sha256="1" * 64,
        configs_sha256={"terms": "2" * 64, "candidates": "3" * 64},
        environment=Environment(packages={}, source=fixed_revision()),
        notes=4,
        counts={},
    )
    reference = reference_manifest(slots, "4" * 64)
    counts = {}
    for name, category in categories.categories.items():
        counts[name] = {
            key: dict.fromkeys(COUNTED_STATUSES, 0)
            for key in reference.counts[category.entity_class]
        }
    for _, name, _, key, status, _ in SLOTS:
        counts[name][key][AssertionStatus(status)] += 1
    slots = slots.model_copy(update={"counts": counts})
    shared = SharedCounts(
        by_category={
            (
                "diagnoses",
                Entity(EntityClass.DIAGNOSES, "diabetes"),
                AssertionStatus.AFFIRMED,
            ): 1,
            (
                "diagnoses",
                Entity(EntityClass.DIAGNOSES, "copd"),
                AssertionStatus.UNCERTAIN,
            ): 1,
            (
                "hospital_medications",
                Entity(EntityClass.DRUGS, "heparin"),
                AssertionStatus.AFFIRMED,
            ): 1,
            (
                "home_medications",
                Entity(EntityClass.DRUGS, "aspirin"),
                AssertionStatus.AFFIRMED,
            ): 1,
            (
                "allergies",
                Entity(EntityClass.DRUGS, "aspirin"),
                AssertionStatus.AFFIRMED,
            ): 1,
            (
                "procedures",
                Entity(EntityClass.PROCEDURES, "216"),
                AssertionStatus.AFFIRMED,
            ): 1,
        },
        whole_note={
            Entity(EntityClass.DIAGNOSES, "atrial_fibrillation"): TextCounts(
                text=1, both=0
            ),
            Entity(EntityClass.DIAGNOSES, "copd"): TextCounts(text=3, both=1),
            Entity(EntityClass.DIAGNOSES, "diabetes"): TextCounts(text=1, both=1),
            Entity(EntityClass.DIAGNOSES, "sepsis"): TextCounts(text=1, both=0),
            Entity(EntityClass.DRUGS, "aspirin"): TextCounts(text=1, both=1),
            Entity(EntityClass.DRUGS, "heparin"): TextCounts(text=1, both=1),
            Entity(EntityClass.DRUGS, "magnesium citrate"): TextCounts(text=1, both=0),
            Entity(EntityClass.PROCEDURES, "216"): TextCounts(text=1, both=1),
        },
    )
    entities = entity_gaps(
        slots=slots, reference=reference, categories=categories, shared=shared
    )
    copd = entities[EntityClass.DIAGNOSES]["copd"]
    assert copd.table == 1
    assert copd.categories["diagnoses"] == {
        AssertionStatus.AFFIRMED: TextCounts(text=2, both=0),
        AssertionStatus.UNCERTAIN: TextCounts(text=1, both=1),
    }
    assert copd.whole_note == TextCounts(text=3, both=1)
    aspirin = entities[EntityClass.DRUGS]["aspirin"]
    assert aspirin.table == 2
    for name in ("allergies", "home_medications"):
        assert aspirin.categories[name][AssertionStatus.AFFIRMED] == TextCounts(
            text=1, both=1
        )
    assert aspirin.categories["hospital_medications"][
        AssertionStatus.AFFIRMED
    ] == TextCounts(text=0, both=0)
    assert aspirin.whole_note == TextCounts(text=1, both=1)
    assert_summary({
        EntityScope.CANDIDATES: summarize_gaps(
            entities,
            categories,
            {
                Entity(cls, key)
                for cls, counts in reference.counts.items()
                for key in counts
            },
        ),
        EntityScope.SELECTED: summarize_gaps(
            entities,
            categories,
            selected_entities(load_entity_selection(REPOSITORY_ENTITY_SELECTION)),
        ),
    })
