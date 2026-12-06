"""Stažení a ověření připnutého českého modelu MorphoDiTa."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Final
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import file_sha256


@dataclass(frozen=True)
class MorphoditaModel:
    """Zdroj modelu a očekávaný otisk rozbaleného taggeru."""

    url: str
    member: str
    sha256: str

    @property
    def path(self) -> Path:
        """Konvenční cesta připnutého taggeru."""
        return Path("resources/morphodita") / PurePosixPath(self.member).name

    def install(self, target: Path) -> bool:
        """Nainstaluje ověřený model atomickou náhradou cíle.

        Returns:
            True po stažení, False pro již ověřený existující model.

        Raises:
            InvalidInputError: Archiv je poškozený, neobsahuje člen nebo nesouhlasí jeho otisk.
        """
        if target.is_file() and file_sha256(target) == self.sha256:
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        # Stejný souborový systém zajistí atomický replace bez EXDEV na tmpfs.
        with TemporaryDirectory(dir=target.parent) as directory:
            archive = Path(directory) / "model.zip"
            # URL je připnutý veřejný model nebo lokální archiv v testech.
            with urlopen(self.url) as source, archive.open("wb") as destination:  # ruff: ignore[suspicious-url-open-usage]
                shutil.copyfileobj(source, destination)
            extracted = Path(directory) / "model.tagger"
            try:
                with ZipFile(archive) as stream:
                    extracted.write_bytes(stream.read(self.member))
            except (KeyError, BadZipFile) as error:
                msg = f"Archiv modelu je poškozený nebo neobsahuje {self.member}."
                raise InvalidInputError(msg) from error
            if file_sha256(extracted) != self.sha256:
                msg = "SHA-256 staženého modelu MorphoDiTa nesouhlasí."
                raise InvalidInputError(msg)
            extracted.replace(target)
        return True


CZECH_TAGGER: Final = MorphoditaModel(
    url="https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/a5d20e52-fc3d-4bc4-9df9-5b4c36839dcc/content",
    member="czech-morfflex2.1-pdtc2.0-250909/czech-morfflex2.1-pdtc2.0-250909.tagger",
    sha256="173ea80a38d4ebb53a3e85a74f91ad02827738472809f155d965ce225d27cc3e",
)
