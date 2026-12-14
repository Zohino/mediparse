"""Načtení sdíleného pravidla přístupu z dat balíčku."""

from importlib.resources import files

from pydantic import ValidationError

from mediparse.domain.data_access import DataAccessRules
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.input_file import reject_duplicate_keys


def load_data_access_rules() -> DataAccessRules:
    """Přečte a ověří pravidla, která čtou Python i R.

    Returns:
        Validovaná pravidla v pořadí přednosti důvodů.

    Raises:
        InvalidInputError: Soubor nelze přečíst, neodpovídá schématu nebo obsahuje duplicitní klíč.
    """
    try:
        content = (
            files("mediparse.domain")
            .joinpath("data_access.json")
            .read_text(encoding="utf-8")
        )
        rules = DataAccessRules.model_validate_json(content)
    except (OSError, UnicodeError, ValidationError) as error:
        msg = "Soubor data_access.json nelze přečíst nebo neodpovídá schématu."
        raise InvalidInputError(msg) from error
    # Validace nejdřív přeloží syntaktickou chybu; balíčková data nejsou Path pro parse_config_file.
    reject_duplicate_keys(content)
    return rules
