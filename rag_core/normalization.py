"""Shared Unicode normalization for Persian and mixed-script retrieval."""

import unicodedata

NORMALIZATION_VERSION = 2


_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "\u200c": " ",
        "\u200d": "",
    }
)


def normalize_search_text(value: str) -> str:
    """Normalize common Arabic/Persian variants while retaining source text."""
    if not isinstance(value, str):
        raise TypeError("search text must be a string")
    return unicodedata.normalize("NFKC", value).translate(_TRANSLATION)
