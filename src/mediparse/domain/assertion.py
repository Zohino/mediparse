"""Pravidla a stavy asertace zmínek podle ConText."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Final, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from mediparse.domain.extraction_entity import normalized_name
from mediparse.domain.extraction_scope import NonemptyString
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_sections import section_at
from mediparse.domain.note_text import alternation
from mediparse.domain.term_spelling import canonical_spelling, spelling_pattern

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.note_sections import SectionSpan
    from mediparse.domain.section_headers import SectionLexicon


class AssertionStatus(StrEnum):
    """Stav zmínky s prioritou při souběhu více signálů."""

    # Pořadí rozhoduje souběh: negace popírá nemoc i v rodinné anamnéze.
    NEGATED = "negated"
    FAMILY_HISTORY = "family_history"
    HYPOTHETICAL = "hypothetical"
    UNCERTAIN = "uncertain"
    AFFIRMED = "affirmed"


# Později deklarovaný stav je silnější doklad při slučování zmínek.
STRENGTH: Final = tuple(reversed(AssertionStatus))
AFFIX_CUE: Final = "<affix>"
FAMILY_SECTION_CUE: Final = "<family_section>"


class Assessment(NamedTuple):
    """Stav zmínky a rozhodující signál z pravidel."""

    status: AssertionStatus
    cue: str | None


class Cues(BaseModel):
    """Signální fráze působící před zmínkou nebo za ní."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    before: tuple[NonemptyString, ...]
    after: tuple[NonemptyString, ...]


class NegationReach(BaseModel):
    """Nejvyšší počet slov mezi popřením a zmínkou v části výčtu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    words: PositiveInt
    exceptions: dict[NonemptyString, PositiveInt]


class AssertionRules(BaseModel):
    """Pravidla ConText (Harkema 2009) vycházející z medspaCy context_rules.json (MIT).

    Vyšetření jako „evaluate for“ značí nejistotu. Chybí partneři, „resolved“
    před zmínkou a „prophylaxis“; přibyla ukončení jako „and was“.
    NegEx (Chapman 2001) používá okno 5 slov. Počítání po částech výčtu
    bylo vybrané na ladicí části MIMIC-III-Ext-Notes. Dosah „not“ 2 slova
    byl ověřený jen proti volnému „not“ a spojením z NegEx; jiné hodnoty
    dosahu „not“ se nezkoušely.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    negation_reach: NegationReach | None
    cues: dict[AssertionStatus, Cues]
    negated_prefixes: Annotated[tuple[NonemptyString, ...], Field(min_length=1)]
    negated_suffixes: Annotated[tuple[NonemptyString, ...], Field(min_length=1)]
    negated_answers: Annotated[tuple[NonemptyString, ...], Field(min_length=1)]
    pseudo: tuple[NonemptyString, ...]
    terminations: tuple[NonemptyString, ...]
    family_sections: tuple[NonemptyString, ...]

    @model_validator(mode="after")
    def _distinct_normalized_roles(self) -> Self:
        if AssertionStatus.AFFIRMED in self.cues:
            msg = "Tvrzený stav nesmí mít signální fráze."
            raise ValueError(msg)
        roles = {
            status.value: (*cues.before, *cues.after)
            for status, cues in self.cues.items()
        } | {"pseudo": self.pseudo, "terminations": self.terminations}
        owners: dict[str, str] = {}
        for role, phrases in roles.items():
            for phrase in phrases:
                if phrase != normalized_name(phrase) or not re.fullmatch(
                    r"[A-Za-z0-9](?:.*[A-Za-z0-9])?", phrase
                ):
                    msg = f"Fráze {phrase!r} musí být normalizovaná a ohraničená písmeny či číslicemi."
                    raise ValueError(msg)
                key = canonical_spelling(phrase)
                if key in owners and owners[key] != role:
                    msg = f"Fráze {phrase!r} má více rolí."
                    raise ValueError(msg)
                owners[key] = role
        if self.negation_reach is not None:
            negated = self.cues.get(AssertionStatus.NEGATED)
            if negated is None or self.negation_reach.exceptions.keys() - set(
                negated.before
            ):
                msg = "Dosah popření a jeho výjimky vyžadují signály popření před zmínkou."
                raise ValueError(msg)
        return self


# Zalomená věta pokračuje, seznam diagnóz ne; tečka v „98.4“ není konec věty.
_SEGMENT_END = re.compile(
    r"[.!?](?=\s|$)|;|\n[ \t]*(?=\n)|(?<![,\s])[ \t]*\n(?![ \t]*[a-z])"
    r"|\n(?=[ \t]*(?:[-*•#]|\d+[.)]))"
)


# Počítání po částech zachová celý dlouhý výčet popřených příznaků.
_ENUMERATION_SEPARATOR = re.compile(r",|/|\b(?:and|or)\b", re.IGNORECASE)


@dataclass(frozen=True)
class AssertionClassifier:
    """Přiřazení jednoho stavu každé zmínce podle dosahu signálů ConText."""

    rules: AssertionRules

    @cached_property
    def _before(self) -> dict[str, AssertionStatus]:
        return _cue_roles(
            (status, cues.before) for status, cues in self.rules.cues.items()
        )

    @cached_property
    def _negation_limits(self) -> dict[str, int]:
        reach = self.rules.negation_reach
        if reach is None:
            return {}
        return {
            canonical_spelling(phrase): reach.exceptions.get(phrase, reach.words)
            for phrase in self.rules.cues[AssertionStatus.NEGATED].before
        }

    @cached_property
    def _after(self) -> dict[str, AssertionStatus]:
        return _cue_roles(
            (status, cues.after) for status, cues in self.rules.cues.items()
        )

    @cached_property
    def _pseudo(self) -> frozenset[str]:
        return frozenset(map(canonical_spelling, self.rules.pseudo))

    @cached_property
    def _terminations(self) -> frozenset[str]:
        return frozenset(map(canonical_spelling, self.rules.terminations))

    @cached_property
    def _signals(self) -> re.Pattern[str]:
        phrases = set(self.rules.pseudo) | set(self.rules.terminations)
        for cues in self.rules.cues.values():
            phrases.update(cues.before)
            phrases.update(cues.after)
        return re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + spelling_pattern(sorted(phrases))
            + r")(?![A-Za-z0-9])",
            re.IGNORECASE | re.ASCII,
        )

    @cached_property
    def _prefix(self) -> re.Pattern[str]:
        return re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + alternation(self.rules.negated_prefixes)
            + r")[-\s]\s*\Z",
            re.IGNORECASE | re.ASCII,
        )

    @cached_property
    def _ending(self) -> re.Pattern[str]:
        # Konec odpovědi brání tomu, aby „Diabetes: no fever“ negovalo diabetes.
        return re.compile(
            r"[-\s](?:"
            + alternation(self.rules.negated_suffixes)
            + r")(?![A-Za-z0-9])|\s*:\s*(?:"
            + alternation(self.rules.negated_answers)
            + r")(?=\s*(?:[.,;)\n]|\Z))",
            re.IGNORECASE | re.ASCII,
        )

    def statuses(
        self,
        text: str,
        mentions: Sequence[MentionSpan],
        sections: Sequence[SectionSpan],
    ) -> tuple[AssertionStatus, ...]:
        """Určí stavy bez filtrování nebo změny pořadí zmínek.

        Returns:
            Jeden stav pro každou vstupní zmínku.
        """
        return tuple(
            assessment.status
            for assessment in self.assessments(text, mentions, sections)
        )

    def assessments(
        self,
        text: str,
        mentions: Sequence[MentionSpan],
        sections: Sequence[SectionSpan],
    ) -> tuple[Assessment, ...]:
        """Vrátí stavy a rozhodující signály v pořadí zmínek.

        Returns:
            Jeden posudek pro každou vstupní zmínku.
        """
        # „Do Not Resuscitate“ nesmí negovat samo sebe ani následující zmínky.
        signals = [
            match
            for match in self._signals.finditer(text)
            if not any(
                span.start <= match.start() and match.end() <= span.end
                for span in mentions
            )
        ]
        starts = [match.start() for match in signals]
        ends = [match.end() for match in signals]
        boundaries = [
            0,
            *(match.end() for match in _SEGMENT_END.finditer(text)),
            len(text),
        ]
        result = []
        for mention in mentions:
            left = boundaries[bisect_right(boundaries, mention.start) - 1]
            right = boundaries[bisect_left(boundaries, mention.end)]
            before = signals[
                bisect_left(starts, left) : bisect_right(ends, mention.start)
            ]
            after = signals[
                bisect_left(starts, mention.end) : bisect_right(ends, right)
            ]
            found = self._cue_statuses(
                (
                    signal
                    for signal in reversed(before)
                    if self._within_negation_reach(text, signal, mention.start)
                ),
                self._before,
            )
            for status, cue in self._cue_statuses(after, self._after).items():
                found.setdefault(status, cue)
            if self._negated_by_affix(text, mention, left):
                found.setdefault(AssertionStatus.NEGATED, AFFIX_CUE)
            if self._in_family_section(mention, sections):
                found.setdefault(AssertionStatus.FAMILY_HISTORY, FAMILY_SECTION_CUE)
            status = next(
                (status for status in AssertionStatus if status in found),
                AssertionStatus.AFFIRMED,
            )
            result.append(Assessment(status, found.get(status)))
        return tuple(result)

    def _within_negation_reach(
        self, text: str, signal: re.Match[str], mention_start: int
    ) -> bool:
        limit = self._negation_limits.get(canonical_spelling(signal.group()))
        return limit is None or all(
            len(re.findall(r"\w+", part)) <= limit
            for part in _ENUMERATION_SEPARATOR.split(text[signal.end() : mention_start])
        )

    def _cue_statuses(
        self, signals: Iterable[re.Match[str]], roles: Mapping[str, AssertionStatus]
    ) -> dict[AssertionStatus, str]:
        found = {}
        for signal in signals:
            phrase = canonical_spelling(signal.group())
            if phrase in self._terminations:
                break
            if phrase in roles:
                found.setdefault(roles[phrase], phrase)
        return found

    def _negated_by_affix(self, text: str, mention: MentionSpan, left: int) -> bool:
        if self._ending.match(text, mention.end):
            return True
        prefix = self._prefix.search(text, left, mention.start)
        if prefix is None:
            return False
        signal = self._signals.match(text, prefix.start())
        # „non-STEMI“ je infarkt, proto klamná fráze potlačí negující předponu.
        return signal is None or canonical_spelling(signal.group()) not in self._pseudo

    def _in_family_section(
        self, mention: MentionSpan, sections: Sequence[SectionSpan]
    ) -> bool:
        return section_at(sections, mention.start) in self.rules.family_sections


def _cue_roles(
    cues: Iterable[tuple[AssertionStatus, tuple[str, ...]]],
) -> dict[str, AssertionStatus]:
    roles = {}
    for status, phrases in cues:
        roles.update(dict.fromkeys(map(canonical_spelling, phrases), status))
    return roles


def ensure_family_sections(rules: AssertionRules, lexicon: SectionLexicon) -> None:
    """Ověří, že rodinné oddíly patří do lexikonu.

    Raises:
        InvalidInputError: Rodinný oddíl není ve slovníku.
    """
    if missing := set(rules.family_sections) - lexicon.sections.keys():
        msg = f"Rodinné oddíly jsou mimo lexikon: {', '.join(sorted(missing))}."
        raise InvalidInputError(msg)
