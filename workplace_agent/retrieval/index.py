"""Hybrid retrieval over company policy documents.

Two retrievers with different failure modes, fused with Reciprocal Rank Fusion:

* BM25 (lexical): exact policy terms ("premium economy", "cost centre").
* Character n-gram TF-IDF vectors (sub-word): typos, inflections and
  paraphrases ("hotal", "procuring", "monitors" vs "monitor").

Built from scratch, without a vector DB, so each component can be benchmarked
on its own in the eval suite (recall@k / MRR per retriever). An embedding model
plugs in as a third retriever through the same `search()` interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

STOP = set("""a an the of to and or for in on at by is are be with as it this that from any all may must
not no per each than then their they them up between above below over under within before after into""".split())


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "travel_policy#3"
    doc: str         # "Business Travel Policy"
    section: str     # "3. Flight class"
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.id}]"


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in toks if t not in STOP]


def _stem(t: str) -> str:
    """Tiny suffix stripper: approve/approval/approves -> approv, purchases -> purchas."""
    for suf in ("ations", "ation", "ings", "ing", "ies", "als", "al", "es", "ed", "s", "e"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def ngrams(text: str, n: int = 4) -> list[str]:
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "
    t = re.sub(r"\s+", " ", t)
    return [t[i:i + n] for i in range(len(t) - n + 1)]


def load_chunks(folder: str | Path) -> list[Chunk]:
    """Split each markdown policy into one chunk per numbered section."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        title, section, buf, idx = path.stem, None, [], 0
        for line in path.read_text().splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if section and buf:
                    chunks.append(Chunk(f"{path.stem}#{idx}", title, section, " ".join(buf).strip()))
                section, buf = line[3:].strip(), []
                idx = int(re.match(r"(\d+)", section).group(1)) if re.match(r"\d+", section) else idx + 1
            elif line.strip():
                buf.append(line.strip())
        if section and buf:
            chunks.append(Chunk(f"{path.stem}#{idx}", title, section, " ".join(buf).strip()))
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(1, len(docs))
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


class NgramVectors:
    def __init__(self, texts: list[str]) -> None:
        grams = [Counter(ngrams(t)) for t in texts]
        df: Counter[str] = Counter()
        for g in grams:
            df.update(g.keys())
        n = len(texts)
        self.idf = {k: math.log((1 + n) / (1 + v)) + 1 for k, v in df.items()}
        self.vecs = [self._vec(g) for g in grams]

    def _vec(self, g: Counter[str]) -> dict[str, float]:
        v = {k: (1 + math.log(c)) * self.idf.get(k, 0.0) for k, c in g.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    def scores(self, query: str) -> list[float]:
        q = self._vec(Counter(ngrams(query)))
        return [sum(w * d.get(k, 0.0) for k, w in q.items()) for d in self.vecs]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int]


class PolicyIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25([tokenize(f"{c.doc} {c.section} {c.text}") for c in chunks])
        self.vec = NgramVectors([f"{c.doc} {c.section} {c.text}" for c in chunks])

    @classmethod
    def from_folder(cls, folder: str | Path) -> PolicyIndex:
        return cls(load_chunks(folder))

    def _rank(self, scores: list[float]) -> list[int]:
        return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "hybrid", rrf_k: int = 60) -> list[Hit]:
        lex = self._rank(self.bm25.scores(tokenize(query)))
        sem = self._rank(self.vec.scores(query))
        if mode == "bm25":
            order, ranks = lex, {"bm25": lex}
        elif mode == "ngram":
            order, ranks = sem, {"ngram": sem}
        else:
            fused: dict[int, float] = defaultdict(float)
            for lst in (lex, sem):
                for r, i in enumerate(lst):
                    fused[i] += 1 / (rrf_k + r + 1)
            order = sorted(fused, key=lambda i: -fused[i])
            ranks = {"bm25": lex, "ngram": sem}
        hits = []
        for i in order[:k]:
            hits.append(Hit(self.chunks[i], 0.0, {name: (lst.index(i) + 1 if i in lst else -1)
                                                  for name, lst in ranks.items()}))
        if mode == "hybrid":
            for h, i in zip(hits, order[:k], strict=False):
                h.score = round(fused[i], 5)
        return hits

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)
