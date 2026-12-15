"""Čtení vstupního souboru kroku: chybějící soubor i chybu schématu překládá na doménovou výjimku."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import TYPE_CHECKING

from pydantic import ValidationError

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from importlib.resources.abc import Traversable


def parse_file[T](path: Traversable, parse: Callable[[str], T]) -> T:
    """Přečte soubor v UTF-8 a předá jeho text parseru.

    Returns:
        Výsledek parseru.

    Raises:
        InvalidInputError: Soubor neexistuje, nelze ho přečíst v UTF-8 nebo jeho obsah
            neodpovídá schématu.
    """
    with input_errors(path):
        return parse(path.read_text(encoding="utf-8"))


def parse_config_file[T](path: Traversable, parse: Callable[[str], T]) -> T:
    """Přečte config JSON psaný člověkem a odmítne opakovaný klíč.

    Args:
        path: Cesta ke configu v UTF-8.
        parse: Parser, který syntakticky neplatný JSON odmítne výjimkou
            pydantic.ValidationError, aby ji bylo možné přeložit na chybu schématu.

    Returns:
        Výsledek parseru.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho přečíst, neodpovídá schématu
            nebo obsahuje duplicitní klíč.
    """

    def strict(text: str) -> T:
        # Validace přeloží i syntaktickou chybu; json.loads by propustil JSONDecodeError.
        result = parse(text)
        _reject_duplicate_keys(text)
        return result

    return parse_file(path, strict)


@contextmanager
def input_errors(path: Traversable) -> Generator[None]:
    """Přeloží chyby čtení a validace vstupního souboru na doménovou výjimku.

    Yields:
        Kontext čtení a validace.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho přečíst nebo neodpovídá schématu.
    """
    try:
        yield
    except FileNotFoundError as error:
        msg = f"Soubor {path} neexistuje."
        raise InvalidInputError(msg) from error
    except (OSError, UnicodeError) as error:
        msg = f"Soubor {path} nelze přečíst."
        raise InvalidInputError(msg) from error
    except ValidationError as error:
        msg = f"Soubor {path} neodpovídá schématu:\n{error}"
        raise InvalidInputError(msg) from error


def _reject_duplicate_keys(text: str) -> None:
    """Odmítne opakované klíče v syntakticky platném JSON.

    Raises:
        InvalidInputError: Některý objekt obsahuje duplicitní klíč.
    """

    def check_pairs(pairs: list[tuple[str, object]]) -> None:
        keys: set[str] = set()
        for key, _ in pairs:
            if key in keys:
                msg = f"JSON obsahuje duplicitní klíč: {key}."
                raise InvalidInputError(msg)
            keys.add(key)

    json.loads(text, object_pairs_hook=check_pairs)
