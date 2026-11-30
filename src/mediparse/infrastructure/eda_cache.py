"""Invalidace a publikace cache měření zpráv mimo adresář tabulek MIMIC."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Final

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.code_fingerprint import code_key

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from contextlib import AbstractContextManager

FORMAT_VERSION: Final = "1"
CACHE_FILE: Final = "cache.json"


def cache_key(inputs: Sequence[tuple[str, bytes]]) -> str:
    """Spojí pojmenované vstupy skupiny s formátem a obsahem balíčku.

    Returns:
        SHA-256 klíč cache.

    Raises:
        InvalidInputError: Kód balíčku nelze přečíst.
    """
    return code_key([("format", FORMAT_VERSION.encode()), *inputs])


def is_current(directory: Path, key: str, artifacts: Sequence[str]) -> bool:
    """Ověří klíč a existenci všech artefaktů bez čtení řádkových dat.

    Returns:
        Zda lze cache použít.
    """
    try:
        manifest = json.loads((directory / CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest, dict)
        and manifest.get("key") == key
        and all((directory / name).is_file() for name in artifacts)
    )


@contextmanager
def pending_cache(
    directory: Path, key: str, artifacts: Sequence[str]
) -> Generator[Path]:
    """Publikuje hotové soubory atomicky po souborech s klíčem jako posledním.

    Yields:
        Dočasný podadresář pro výpočet.

    Raises:
        InvalidInputError: Cache nelze publikovat.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="pending-", dir=directory) as temporary:
            staging = Path(temporary)
            yield staging
            _publish(staging, directory, key, artifacts)
    except OSError as error:
        msg = f"Cache měření zpráv nelze publikovat: {type(error).__name__}."
        raise InvalidInputError(msg) from None


def _publish(
    staging: Path, directory: Path, key: str, artifacts: Sequence[str]
) -> None:
    (staging / CACHE_FILE).write_text(json.dumps({"key": key}) + "\n", encoding="utf-8")
    # Starý klíč nesmí zplatnit směs souborů, pokud publikaci přeruší chyba.
    (directory / CACHE_FILE).unlink(missing_ok=True)
    for name in [*artifacts, CACHE_FILE]:
        (staging / name).replace(directory / name)


@dataclass(frozen=True)
class EdaCache[S]:
    """Souborová cache s transakčním zapisovačem artefaktů."""

    directory: Path
    artifacts: tuple[str, ...]
    key_of: Callable[[], str]
    writer: Callable[[Path], AbstractContextManager[S]]

    @property
    def source(self) -> str:
        """Vrátí cestu cache pro log.

        Returns:
            Textová cesta.
        """
        return str(self.directory)

    def key(self) -> str:
        """Spočte klíč vstupů.

        Returns:
            Aktuální klíč.
        """
        return self.key_of()

    def is_current(self, key: str) -> bool:
        """Ověří přítomnost artefaktů a jejich klíč.

        Returns:
            Zda lze cache použít.
        """
        return is_current(self.directory, key, self.artifacts)

    @contextmanager
    def pending(self, key: str) -> Generator[S]:
        """Uzavře zapisovač před publikací hotových artefaktů.

        Yields:
            Zapisovač do dočasného adresáře.
        """
        with (
            pending_cache(self.directory, key, self.artifacts) as temporary,
            self.writer(temporary) as sink,
        ):
            yield sink
