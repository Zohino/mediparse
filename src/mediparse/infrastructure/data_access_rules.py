"""Načtení sdíleného pravidla přístupu z dat balíčku."""

from importlib.resources import files

from mediparse.domain.data_access import DataAccessRules
from mediparse.infrastructure.input_file import parse_config_file


def load_data_access_rules() -> DataAccessRules:
    """Přečte a ověří pravidla, která čtou Python i R.

    Returns:
        Validovaná pravidla v pořadí přednosti důvodů.

    Raises:
        InvalidInputError: Soubor nelze přečíst, neodpovídá schématu nebo obsahuje duplicitní klíč.
    """
    return parse_config_file(
        files("mediparse.domain").joinpath("data_access.json"),
        DataAccessRules.model_validate_json,
    )
