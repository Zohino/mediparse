"""TF-IDF, společné předzpracování textu a diagnostika konvergence."""

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer

from mediparse.domain.clinical_text import (
    TextNormalization,
    expand_diagnosis_acronyms,
    normalize_clinical_text,
    rewrite_diagnosis_variants,
)
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

EMPTY_VOCABULARY: Final = (
    "Trénovací texty neobsahují žádný token, slovník by byl prázdný."
)


class TfidfParameters(BaseModel):
    """Typové meze reprezentace TF-IDF na hranici sklearn."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    ngram_min: PositiveInt = 1
    ngram_max: PositiveInt
    min_df: PositiveInt
    max_df: Annotated[float, Field(gt=0, le=1)]
    sublinear_tf: bool


def tfidf_preprocessor(
    text: str, acronyms: Mapping[str, str], variants: Mapping[str, str]
) -> str:
    """Normalizace, rozvinutí zkratek, přepis variant a snížení písmen před tokenizací TF-IDF.

    Returns:
        Normalizovaný text malými písmeny, zkratky rozvinuté a varianty i překlepy přepsané.
    """
    # Rozvinutí rozlišuje velikost písmen, proto jde před .lower(). Zkratky i
    # varianty běží po normalizaci, aby podtržítka v ___COPD či ___T2DM
    # neblokovala hranici slova.
    expanded = expand_diagnosis_acronyms(normalize_clinical_text(text), acronyms)
    # Vlastní preprocessor vypíná lowercase vectorizeru, snížení písmen proto nese
    # tato funkce. Bez něj by CAST a Cast byly dva příznaky.
    return rewrite_diagnosis_variants(expanded, variants).lower()


def tfidf_vectorizer(  # ruff: ignore[too-many-arguments]
    normalization: TextNormalization | None,
    *,
    analyzer: Literal["word", "char_wb"] = "word",
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 1,
    max_df: float = 1.0,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Vectorizer pro trénink, ladění i měření v sešitu EDA.

    Args:
        normalization: Slovníky sdíleného preprocessoru, nebo None pro jeho vypnutí.
            Preprocessor se uplatní i u znakového analyzátoru char_wb.
        analyzer: Typ analyzátoru word nebo char_wb; výchozí word zachovává slovník
            tréninku a EDA.
        ngram_range: Nejmenší a největší délka n-gramu; výchozí (1, 1) zachovává
            unigramový slovník tréninku a EDA.
        min_df: Nejmenší počet dokumentů s příznakem.
        max_df: Největší podíl dokumentů s příznakem.
        sublinear_tf: Zda použít logaritmickou frekvenci místo počtu výskytů.

    Returns:
        Nenatrénovaný vectorizer; bez normalizace je to ablace bez preprocessoru.
    """
    preprocessor = (
        None
        if normalization is None
        # Holý dict, ne Mapping ani pydantic objekt: skops uloží dict, jiný typ
        # by vyžadoval další důvěryhodný typ.
        else functools.partial(
            tfidf_preprocessor,
            acronyms=dict(normalization.acronyms),
            variants=dict(normalization.variants),
        )
    )
    return TfidfVectorizer(
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_df=max_df,
        preprocessor=preprocessor,
        analyzer=analyzer,
        ngram_range=ngram_range,
    )


def ensure_tokens(vectorizer: TfidfVectorizer, texts: Sequence[str]) -> None:
    """Odmítne texty, ze kterých analyzátor nevytvoří žádný příznak.

    Raises:
        InvalidInputError: Trénovací slovník by byl prázdný.
    """
    analyzer = vectorizer.build_analyzer()
    require_tokens(analyzer(text) for text in texts)


def require_tokens(documents: Iterable[Sequence[str]]) -> None:
    """Odmítne dokumenty bez jediného tokenu.

    Raises:
        InvalidInputError: Trénovací slovník by byl prázdný.
    """
    if not any(documents):
        raise InvalidInputError(EMPTY_VOCABULARY)


TRUSTED_FUNCTIONS: Final = (
    "functools.partial",
    "mediparse.infrastructure.tfidf_text.tfidf_preprocessor",
)


def fit_converged(fit: Callable[[], object]) -> bool:
    """Fitne estimator a zachová ostatní varování jako diagnostiku volajícího.

    Returns:
        Zda všechny fity estimatoru konvergovaly.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fit()
    # record=True zachytí i jiné kategorie; jejich diagnostika nesmí zmizet.
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.warn_explicit(
                item.message, item.category, item.filename, item.lineno
            )
    return not any(issubclass(item.category, ConvergenceWarning) for item in caught)


def joined_tokens(normalization: TextNormalization | None) -> Callable[[str], str]:
    """Sestaví funkci spojující tokeny společného analyzátoru.

    Returns:
        Předzpracování textu na tokeny oddělené mezerou.
    """
    analyzer = tfidf_vectorizer(normalization).build_analyzer()
    return lambda text: " ".join(analyzer(text))
