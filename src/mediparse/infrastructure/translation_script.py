"""Načtení samostatných PEP 723 skriptů překladu bez kopírování jejich pravidel."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import NoteSplit
from mediparse.domain.translation_pilot import DefectCount, NoteTranslation

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from types import ModuleType

    from transformers import PreTrainedTokenizerBase

    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.infrastructure.translation_workdir import TranslationOutput


@dataclass(frozen=True)
class TranslationScript:
    """Typovaná hranice přípravy, dělení, skládání a diagnostiky vad překladů."""

    _prepare: ModuleType
    _collect: ModuleType
    _defects: ModuleType

    def assemble(
        self,
        outputs: Sequence[TranslationOutput],
        source: str,
        *,
        note_id: str,
        source_sha256: str,
        parts: Sequence[dict[str, int]],
    ) -> NoteTranslation:
        """Složí zprávu skriptem a předá doméně pouze její měření.

        Returns:
            Kvalita a identita zprávy bez textu.
        """
        records = [
            {"text": output.text, "finish_reason": output.finish_reason}
            for output in outputs
        ]
        assembled = self._collect.assemble(records, source, parts=parts)
        problems = assembled.placeholders
        return NoteTranslation(
            note_id=note_id,
            source_sha256=source_sha256,
            parts=len(outputs),
            source_chars=assembled.source_chars,
            target_chars=len(assembled.text),
            source_content_chars=self._collect.content_chars(source),
            target_content_chars=self._collect.content_chars(assembled.text),
            source_digits=_digits(source),
            target_digits=_digits(assembled.text),
            truncated_parts=assembled.truncated_parts,
            empty_parts=assembled.empty_parts,
            untranslated_parts=assembled.untranslated_parts,
            missing_markers=len(problems.missing),
            extra_markers=len(problems.extra),
            duplicated_markers=len(problems.duplicated),
            marker_mismatch_parts=len(assembled.mismatched_marker_parts),
            part_content_ratios=assembled.content_ratios,
            content_outlier_parts=len(assembled.content_outlier_indices),
            defects=tuple(
                DefectCount(kind=kind, context=context, outcome=outcome, tokens=count)
                for (kind, context, outcome), count in self._defects.note_defects(
                    records, source, parts
                ).items()
            ),
        )

    @property
    def model(self) -> str:
        """Identifikátor překladového modelu."""
        return self._prepare.MODEL

    @property
    def revision(self) -> str:
        """Pevná revize překladového modelu."""
        return self._prepare.REVISION

    @property
    def window(self) -> int:
        """Počet tokenů okna překladu."""
        return self._prepare.WINDOW

    @property
    def split_ratio(self) -> float:
        """Rezerva tokenů pro překlad vůči zdroji."""
        return self._prepare.SPLIT_RATIO

    def prompt_ids(self, tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
        """Sestaví prompt stejnou chat šablonou jako příprava překladu.

        Returns:
            Tokeny promptu včetně právě jednoho BOS.
        """
        # PEP 723 příprava je jediným zdrojem chat promptu pro překlad.
        return self._prepare.prompt_ids(tokenizer, text)

    def fits(self, tokenizer: PreTrainedTokenizerBase, text: str) -> bool:
        """Ověří okno překladu po maskování celé zprávy.

        Returns:
            Zda se vejde celý text včetně rezervy na překlad.
        """
        # Stejná kontrola maskované celé zprávy jako v parts brání tomu,
        # aby sešit 4 držel vlastní kopii maskování.
        return self._prepare.note_fits(tokenizer, text)

    def split(
        self, tokenizer: PreTrainedTokenizerBase, lexicon: SectionLexicon, text: str
    ) -> NoteSplit:
        """Použije přípravu překladu včetně maskování před dělením.

        Returns:
            Maskovaný text a části.
        """
        # PEP 723 příprava je jediným zdrojem pořadí maskování a dělení.
        return NoteSplit(
            self._prepare.mask(text),
            tuple(self._prepare.parts(tokenizer, lexicon, text)),
        )

    def budget(self, tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, int]:
        """Změří rozpočet původní přípravou překladu.

        Returns:
            Počty tokenů promptu a zdroje.
        """
        return self._prepare.budget(tokenizer, text)


@dataclass(frozen=True)
class ScriptSplitter:
    """Adaptér přesného okna a dělení ze stejné přípravy jako překlad."""

    script: TranslationScript
    tokenizer: PreTrainedTokenizerBase

    def fits(self, text: str) -> bool:
        """Ověří okno původní přípravou překladu.

        Returns:
            Zda se zpráva vejde včetně rezervy.
        """
        return self.script.fits(self.tokenizer, text)

    def split(self, text: str, lexicon: SectionLexicon) -> NoteSplit:
        """Rozdělí zprávu původní přípravou překladu.

        Returns:
            Maskovaný text a části.
        """
        return self.script.split(self.tokenizer, lexicon, text)

    def budget(self, part: str) -> tuple[int, int]:
        """Změří rozpočet připravené části.

        Returns:
            Počty tokenů promptu a zdroje.
        """
        return self.script.budget(self.tokenizer, part)


def load_translation(directory: Path) -> TranslationScript:
    """Načte skripty překladu i diagnostiky vad a obnoví původní stav interpretu.

    Returns:
        Skripty přípravy, dělení, skládání a diagnostiky vad,
        platné i po úklidu sys.modules.

    Raises:
        InvalidInputError: Skripty nejde načíst.
    """
    # Bez mediparse běží jen translate.py; skripty nejsou balíček, proto dočasná
    # cesta zachová sourozenecké importy a úklid brání použití jiné kopie skriptů.
    names = (
        "prepare",
        "note_parts",
        "markers",
        "collect",
        "records",
        "corpus",
        "defects",
    )
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(directory.resolve()))
        prepare = _load_prepare(directory)
        return TranslationScript(
            prepare,
            importlib.import_module("collect"),
            importlib.import_module("defects"),
        )
    except (OSError, ImportError, SyntaxError) as error:
        msg = f"Skripty překladu nelze načíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None
    finally:
        sys.path[:] = original_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def _load_prepare(directory: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare", directory / "prepare.py")
    if spec is None or spec.loader is None:
        msg = "Chybí loader translation/prepare.py."
        raise InvalidInputError(msg)
    prepare = importlib.util.module_from_spec(spec)
    sys.modules["prepare"] = prepare
    spec.loader.exec_module(prepare)
    return prepare


def _digits(text: str) -> int:
    return sum(char.isdecimal() for char in text)
