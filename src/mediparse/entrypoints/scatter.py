"""Převod označení scatter/gather na doménový díl."""

import re

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.shard import Shard


def shard_of(scatteritem: str) -> Shard:
    """Převede označení Snakemake na platný díl.

    Returns:
        Index a počet dílů.

    Raises:
        InvalidInputError: Označení není platné k-of-N.
    """
    match = re.fullmatch(r"(\d+)-of-(\d+)", scatteritem)
    if match is not None:
        try:
            return Shard(index=int(match[1]), count=int(match[2]))
        except ValueError:
            pass
    msg = "Díl musí mít platný tvar k-of-N."
    raise InvalidInputError(msg)
