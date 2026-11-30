"""Značka syntetického původu tabulek nebo odvozených artefaktů."""

from pydantic import BaseModel, ConfigDict


class SyntheticMarker(BaseModel):
    """Syntetický původ adresáře tabulek nebo odvozených artefaktů.

    ``prefix`` je prefix buněk, nebo ``None``, pokud zdroj prefix nepoužívá.
    ``rows`` je počet syntetických zpráv zdroje.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    prefix: str | None
    rows: int
