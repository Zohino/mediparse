"""Export parametrů pětice ze souboru JSON, který zapsal sešit 8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.repository_layout import RESULTS_ROOT
from mediparse.synthetic.domain.synthetic_parameters import SyntheticParameters

if TYPE_CHECKING:
    from pathlib import Path

PARAMETERS_PATH: Final = RESULTS_ROOT / "eda/8-mentions/parametry-syntetiky.json"


@dataclass(frozen=True)
class SyntheticParametersFile:
    """Adaptér exportu: čte soubor a překládá chyby na doménovou chybu vstupu."""

    path: Path

    def load(self) -> SyntheticParameters:
        """Přečte export a ověří ho schématem.

        Returns:
            Parametry pětice.
        """
        return parse_file(self.path, SyntheticParameters.model_validate_json)
