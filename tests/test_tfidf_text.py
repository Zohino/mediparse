"""TF-IDF a sdílené předzpracování textu."""

from __future__ import annotations

import functools
import re
from math import log
from typing import Final

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from mediparse.domain.clinical_text import (
    NUMBER_PLACEHOLDER,
    TextNormalization,
    expand_diagnosis_acronyms,
    normalize_clinical_text,
    rewrite_diagnosis_variants,
)
from mediparse.domain.section_headers import strip_diagnostic_sections
from mediparse.infrastructure.diagnosis_candidates_file import load_text_normalization
from mediparse.infrastructure.tfidf_text import (
    TRUSTED_FUNCTIONS,
    tfidf_preprocessor,
    tfidf_vectorizer,
)
from tests.section_support import REPOSITORY_LEXICON, mimic_shaped_notes
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES


def test_sublinear_tf_weight_ratio_matches_definition() -> None:
    """Poměr vah odpovídá ručnímu výpočtu sublineárního TF a vyhlazeného IDF."""
    vectorizer = tfidf_vectorizer(None)

    weights = vectorizer.fit_transform([
        "alpha alpha alpha beta",
        "beta gamma",
    ]).toarray()

    alpha = weights[0, vectorizer.vocabulary_["alpha"]]
    beta = weights[0, vectorizer.vocabulary_["beta"]]
    assert alpha / beta == pytest.approx((1 + log(3)) * (log(3 / 2) + 1) / 1)


_NORMALIZATION: Final = TextNormalization(
    variants={
        "T2DM": "diabetes",
        "NIDDM": "diabetes",
        "IDDM": "diabetes",
        "PNA": "pneumonia",
        "afib": "atrial fibrillation",
        "a-fib": "atrial fibrillation",
        "a fib": "atrial fibrillation",
        "kindey": "kidney",
    },
    acronyms={
        "COPD": "chronic obstructive pulmonary disease",
        "AF": "atrial fibrillation",
    },
)


def test_preprocessor_lowercases_after_normalization() -> None:
    """Vlastní preprocessor vypíná lowercase vectorizeru, snížení písmen nese funkce."""
    text = "CAST 500mg ___yo"

    assert tfidf_preprocessor(text, {}, {}) == normalize_clinical_text(text).lower()
    assert "cast" in tfidf_preprocessor(text, {}, {})


def test_preprocessor_expands_acronym_next_to_marker_and_lowercases() -> None:
    """Zkratka za značkou se rozvine před snížením písmen."""
    result = tfidf_preprocessor(
        "___COPD", _NORMALIZATION.acronyms, _NORMALIZATION.variants
    )

    assert "chronic obstructive pulmonary disease" in result
    assert "copd" not in result


def test_trusted_functions_are_exact_full_names() -> None:
    """Seznam nese přesné plné jméno funkce, přejmenování spadne tady, ne při načtení."""
    assert (
        "functools.partial",
        f"{tfidf_preprocessor.__module__}.{tfidf_preprocessor.__qualname__}",
    ) == TRUSTED_FUNCTIONS


@pytest.mark.parametrize("name", sorted(mimic_shaped_notes()))
def test_analyzer_sees_normalized_stripped_fixture(name: str) -> None:
    """Analyzátor modelu vidí text po stripu a normalizaci tokeny výchozího vzoru."""
    text = mimic_shaped_notes()[name]
    analyzer = tfidf_vectorizer(_NORMALIZATION).build_analyzer()
    stripped = strip_diagnostic_sections(text, REPOSITORY_LEXICON)

    expected = TfidfVectorizer().build_analyzer()(
        rewrite_diagnosis_variants(
            expand_diagnosis_acronyms(
                normalize_clinical_text(stripped), _NORMALIZATION.acronyms
            ),
            _NORMALIZATION.variants,
        ).lower()
    )

    tokens = analyzer(stripped)
    assert tokens == expected
    assert not any("___" in token for token in tokens)
    assert not any(token.isdigit() for token in tokens)
    if re.search(r"(?<![A-Za-z0-9_])[0-9]", stripped):
        assert NUMBER_PLACEHOLDER in tokens


def test_analyzer_tokens_after_strip_normalization_and_expansion() -> None:
    """Doslovný seznam tokenů po stripu, normalizaci a rozvinutí, bez produkčních funkcí."""
    analyzer = tfidf_vectorizer(_NORMALIZATION)
    text = "Discharge Diagnosis:\nCOPD\n\nHistory of Present Illness:\nPt ___yo with COPD and AF, 500 mg."

    stripped = strip_diagnostic_sections(text, REPOSITORY_LEXICON)

    assert analyzer.build_analyzer()(stripped) == [
        "history",
        "of",
        "present",
        "illness",
        "pt",
        "__age__",
        "with",
        "chronic",
        "obstructive",
        "pulmonary",
        "disease",
        "and",
        "atrial",
        "fibrillation",
        "__num__",
        "mg",
    ]


def test_vectorizer_without_normalization_has_no_preprocessor_and_lowercases() -> None:
    """Ablace nonorm nemá preprocessor, písmena snižuje sám vectorizer."""
    vectorizer = tfidf_vectorizer(None)

    assert vectorizer.preprocessor is None
    assert vectorizer.build_analyzer()("CAST 5mg") == ["cast", "5mg"]


def test_vectorizer_with_normalization_carries_preprocessor_with_dictionary() -> None:
    """Preprocessor je partial s oběma slovníky jako holými dicty."""
    vectorizer = tfidf_vectorizer(_NORMALIZATION)

    assert isinstance(vectorizer.preprocessor, functools.partial)
    assert vectorizer.preprocessor.func is tfidf_preprocessor
    assert vectorizer.preprocessor.keywords == {
        "acronyms": dict(_NORMALIZATION.acronyms),
        "variants": dict(_NORMALIZATION.variants),
    }


def test_vectorizer_variants_differ_only_in_preprocessor() -> None:
    """Obě varianty z jednoho konstruktoru: liší se jen klíčem preprocessor."""
    plain = tfidf_vectorizer(None).get_params()
    prepared = tfidf_vectorizer(_NORMALIZATION).get_params()

    assert plain.pop("preprocessor") is None
    assert prepared.pop("preprocessor") is not None
    assert plain == prepared


def test_analyzer_rewrites_variant_after_deid_normalization() -> None:
    """Podtržítka se odstraní dřív, než hranice varianty hledá T2DM."""
    analyzer = tfidf_vectorizer(_NORMALIZATION).build_analyzer()
    assert analyzer("___T2DM") == ["__deid__", "diabetes"]


def test_preprocessor_expands_acronyms_and_variants_before_lowercase() -> None:
    """Zkratka i varianta dají stejný název diagnózy v ručně sestavené větě."""
    assert (
        tfidf_preprocessor(
            "h/o AF, afib", _NORMALIZATION.acronyms, _NORMALIZATION.variants
        )
        == "h/o atrial fibrillation, atrial fibrillation"
    )


def test_preprocessor_repairs_misspelling_inside_multiword_variant() -> None:
    """Oprava překlepu odhalí víceslovnou variantu už v témže předzpracování."""
    normalization = load_text_normalization(
        REPOSITORY_DIAGNOSIS_CANDIDATES, variants=True
    )
    assert (
        tfidf_preprocessor(
            "chronic obstuctive lung disease",
            normalization.acronyms,
            normalization.variants,
        )
        == "chronic obstructive pulmonary disease"
    )


def test_char_ngrams_apply_shared_preprocessor() -> None:
    """Znakové příznaky vznikají z rozvinutého COPD, ručně určené n-gramy mají 3 až 5 znaků."""
    vectorizer = tfidf_vectorizer(
        TextNormalization(
            acronyms={"COPD": "chronic obstructive pulmonary disease"}, variants={}
        ),
        analyzer="char_wb",
        ngram_range=(3, 5),
    )
    vectorizer.fit_transform(["COPD"])
    vocabulary = set(vectorizer.get_feature_names_out())
    assert {"chr", "chron", "pulmo", " dise"} <= vocabulary
    assert "cop" not in vocabulary
    minimum, maximum = 3, 5
    assert all(minimum <= len(feature) <= maximum for feature in vocabulary)
