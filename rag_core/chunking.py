"""Bounded whitespace chunking with source-exact character offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass


DEFAULT_TARGET_WORDS = 400
DEFAULT_OVERLAP_WORDS = 60
DEFAULT_MAX_CHUNKS = 512
WHITESPACE_CHUNKER_VERSION = "whitespace-400-overlap-60-v1"
MAX_WORDS = 100_000
MAX_WORD_CHARACTERS = 16_384
_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    char_start: int
    char_end: int
    text: str

    @property
    def start(self) -> int:
        return self.char_start

    @property
    def end(self) -> int:
        return self.char_end


def chunk_text(
    text: str,
    *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    max_words: int = MAX_WORDS,
    max_word_characters: int = MAX_WORD_CHARACTERS,
) -> list[TextChunk]:
    """Split text into bounded overlapping chunks and retain exact offsets."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("article text must not be empty")
    if (
        isinstance(target_words, bool)
        or not isinstance(target_words, int)
        or target_words < 1
        or isinstance(overlap_words, bool)
        or not isinstance(overlap_words, int)
        or overlap_words < 0
        or overlap_words >= target_words
        or isinstance(max_chunks, bool)
        or not isinstance(max_chunks, int)
        or max_chunks < 1
        or isinstance(max_words, bool)
        or not isinstance(max_words, int)
        or not 1 <= max_words <= MAX_WORDS
        or isinstance(max_word_characters, bool)
        or not isinstance(max_word_characters, int)
        or not 1 <= max_word_characters <= MAX_WORD_CHARACTERS
    ):
        raise ValueError("chunk target, overlap, and maximum are invalid")

    words = []
    for word in _WORD_RE.finditer(text):
        if len(words) >= max_words:
            raise ValueError("article exceeds the word-count limit")
        if len(word.group()) > max_word_characters:
            raise ValueError("article contains an overlong token")
        words.append(word)
    chunks: list[TextChunk] = []
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + target_words, len(words))
        start = words[start_word].start()
        end = words[end_word - 1].end()
        chunks.append(TextChunk(len(chunks), start, end, text[start:end]))
        if len(chunks) > max_chunks:
            raise ValueError("article would produce too many chunks")
        if end_word == len(words):
            break
        start_word = end_word - overlap_words
    return chunks
