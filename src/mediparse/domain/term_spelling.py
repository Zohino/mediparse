"""Pravopisné varianty výrazů slovníku entit."""

from mediparse.domain.extraction_entity import normalized_name


def canonical_spelling(term: str) -> str:
    """Sjednotí spojovníky, mezery, apostrofy a velikost písmen.

    Returns:
        Kanonický klíč fráze.
    """
    return normalized_name(term.replace("-", " ").replace("'", ""))
