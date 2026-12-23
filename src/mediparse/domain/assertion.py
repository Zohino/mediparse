"""Pravidla a stavy asertace zmínek podle ConText."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.extraction_entity import normalized_name
from mediparse.domain.extraction_scope import NonemptyString
from mediparse.domain.note_text import alternation
from mediparse.domain.term_spelling import canonical_spelling, spelling_pattern

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.note_sections import SectionSpan


class AssertionStatus(StrEnum):
    """Stav zmínky s prioritou při souběhu více signálů."""

    # Pořadí rozhoduje souběh: negace popírá nemoc i v rodinné anamnéze.
    NEGATED = "negated"
    FAMILY_HISTORY = "family_history"
    HYPOTHETICAL = "hypothetical"
    UNCERTAIN = "uncertain"
    AFFIRMED = "affirmed"


class Cues(BaseModel):
    """Signální fráze působící před zmínkou nebo za ní."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    before: tuple[NonemptyString, ...]
    after: tuple[NonemptyString, ...]


class AssertionRules(BaseModel):
    """Pravidla ConText (Harkema 2009), z medspaCy context_rules.json (MIT)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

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
        return self


_SEGMENT_END = re.compile(
    r"[.!?](?=\s|$)|;|\n[ \t]*(?=\n)|(?<![,\s])[ \t]*\n(?![ \t]*[a-z])"
    r"|\n(?=[ \t]*(?:[-*•#]|\d+[.)]))"
)


@dataclass(frozen=True)
class AssertionClassifier:
    """Přiřazení jednoho stavu každé zmínce podle dosahu signálů ConText."""

    rules: AssertionRules

    @cached_property
    def _phrase_roles(self) -> dict[str, dict[str, AssertionStatus]]:
        roles: dict[str, dict[str, AssertionStatus]] = {"before": {}, "after": {}}
        for status, cues in self.rules.cues.items():
            roles["before"].update(
                dict.fromkeys(map(canonical_spelling, cues.before), status)
            )
            roles["after"].update(
                dict.fromkeys(map(canonical_spelling, cues.after), status)
            )
        return roles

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
            found = self._cue_statuses(reversed(before), "before")
            found.update(self._cue_statuses(after, "after"))
            prefix = self._prefix.search(text, 0, mention.start)
            if prefix is not None:
                signal = self._signals.match(text, prefix.start())
                if (
                    signal is None
                    or canonical_spelling(signal.group()) not in self._pseudo
                ):
                    found.add(AssertionStatus.NEGATED)
            if self._ending.match(text, mention.end):
                found.add(AssertionStatus.NEGATED)
            if any(
                section.section in self.rules.family_sections
                and section.body_start <= mention.start < section.body_end
                for section in sections
            ):
                found.add(AssertionStatus.FAMILY_HISTORY)
            result.append(
                next(
                    (status for status in AssertionStatus if status in found),
                    AssertionStatus.AFFIRMED,
                )
            )
        return tuple(result)

    def _cue_statuses(
        self, signals: Iterable[re.Match[str]], direction: str
    ) -> set[AssertionStatus]:
        found = set()
        for signal in signals:
            phrase = canonical_spelling(signal.group())
            if phrase in self._terminations:
                break
            if phrase in self._phrase_roles[direction]:
                found.add(self._phrase_roles[direction][phrase])
        return found
