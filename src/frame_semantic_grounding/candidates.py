"""Contiguous lexical lookup over FrameNet lemmas and attested word forms."""

import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from .registry import Registry

TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\s\w]")


def _words(text):
    return tuple(word.casefold().replace("’", "'") for word in TOKEN.findall(text))


@dataclass(frozen=True)
class Candidate:
    """One or more matching senses at identical half-open Unicode offsets."""

    spans: tuple[tuple[int, int], ...]
    frames: tuple[str, ...]
    lus: tuple[str, ...]


class CandidateGenerator:
    """Look up all contiguous matches, retaining overlaps and competing senses."""

    def __init__(self, registry: Registry):
        index = defaultdict(set)
        for lu, frames in registry.lu_to_frames.items():
            lemma = re.sub(r"\s*\[[^]]*]", "", lu.rpartition(".")[0])
            for frame in frames:
                key = (lu, frame)
                index[_words(lemma)].add(key)
                for components in product(*registry.forms.get(key, ())):
                    if components:
                        index[_words(" ".join(components))].add(key)
        index.pop((), None)
        self._index = dict(index)
        self._sizes = sorted({len(parts) for parts in index})

    def find(self, text: str) -> tuple[Candidate, ...]:
        """Match spans in the original text, without POS filtering or gap inference."""
        tokens = _words(text)
        spans = tuple(m.span() for m in TOKEN.finditer(text))
        matches = []
        for start in range(len(tokens)):
            for length in self._sizes:
                stop = start + length
                if stop > len(tokens):
                    break
                senses = self._index.get(tokens[start:stop])
                if senses:
                    matches.append(
                        Candidate(
                            spans[start:stop],
                            tuple(sorted({s[1] for s in senses})),
                            tuple(sorted({s[0] for s in senses})),
                        )
                    )
        return tuple(matches)
