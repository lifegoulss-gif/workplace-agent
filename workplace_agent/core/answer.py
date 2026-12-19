"""Grounded policy answers with enforced citations and abstention.

Rules:
1. Every sentence the agent states about policy carries a citation to a
   retrieved chunk.
2. A citation must point to a chunk that was actually retrieved for this
   question; anything else is rejected (catches hallucinated sources).
3. If retrieval doesn't support an answer, the agent says so and routes the
   question to a human, instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..retrieval.index import Hit, PolicyIndex, tokenize

ABSTAIN_MIN_OVERLAP = 0.40  # chosen from the sweep in results/REPORT.md

# small domain thesaurus: how employees phrase things -> how policies phrase them
SYNONYMS = {"overseas": "international", "abroad": "international", "sign": "approv", "signoff": "approv",
            "show": "no-show", "aircon": "air", "ac": "air", "guest": "visitor", "reserve": "book",
            "cancel": "cancel", "fees": "fee", "refund": "recover", "boss": "manager", "screen": "monitor",
            "pc": "laptop", "computer": "laptop", "ticket": "flight", "lodging": "hotel", "accommodation": "hotel"}


def _alts(t: str) -> set[str]:
    return {t} | (set(tokenize(SYNONYMS[t])) if t in SYNONYMS else set())


@dataclass
class Answer:
    text: str
    citations: list[str]
    abstained: bool
    hits: list[Hit]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


_IDF: dict[str, float] = {}


def _w(t: str) -> float:
    # terms the corpus never uses get a median weight: informative, but not dominant
    if t not in _IDF:
        vals = sorted(_IDF.values()) or [1.0]
        return vals[len(vals) // 2]
    return _IDF[t]


def _overlap(q: set[str], sent: str) -> float:
    """IDF-weighted share of the question's terms that the text covers."""
    toks = set(tokenize(sent))
    total = sum(_w(t) for t in q)
    covered = sum(_w(t) for t in q if _alts(t) & toks)  # a synonym counts as covering the term, once
    return covered / total if total else 0.0


AMOUNT_RX = re.compile(r"(\d[\d,]*)\s?AED", re.I)


def _amount_fit(amount: float | None, sent: str) -> float:
    """Numeric reasoning: boost the sentence whose range actually contains the amount asked about."""
    if amount is None:
        return 0.0
    nums = [float(n.replace(",", "")) for n in AMOUNT_RX.findall(sent)]
    low = sent.lower()
    if "between" in low and len(nums) >= 2:
        return 0.5 if nums[0] < amount <= nums[1] else -0.2
    if ("above" in low or "over" in low) and nums:
        return 0.3 if amount > nums[0] else -0.2
    if "up to" in low and nums:
        return 0.5 if amount <= nums[0] else -0.2
    return 0.0


def answer_question(index: PolicyIndex, question: str, k: int = 4) -> Answer:
    if not _IDF:
        _IDF.update(index.bm25.idf)
    hits = index.search(question, k=k)
    q = set(tokenize(question)) - {"can", "do", "need", "what", "how", "much", "many", "allow", "policy", "i", "my",
                                     "we", "get", "happen", "does", "should", "who", "which", "when"}
    q = {t for t in q if len(t) > 2 and t not in {"don", "isn", "can't", "won"}}  # drop contraction fragments
    m = AMOUNT_RX.search(question) or re.search(r"(\d{1,3}(?:,\d{3})+|\d{4,})", question)
    amount = float(m.group(1).replace(",", "")) if m else None
    scored = []
    for rank, h in enumerate(hits):
        for s in _sentences(h.chunk.text):
            # relevance (section title counts) + numeric fit + a small prior for higher-ranked chunks
            rel = _overlap(q, f"{h.chunk.section} {s}") + _amount_fit(amount, s)
            scored.append((rel + 0.08 * (k - rank) / k, s, h.chunk.id))
    scored.sort(key=lambda x: -x[0])
    # abstain unless the best chunk as a whole covers enough of the question
    support = max((_overlap(q, f"{h.chunk.section} {h.chunk.text}") for h in hits), default=0.0)
    # typo tolerance: strong character-level similarity also counts as support
    if hits and support < ABSTAIN_MIN_OVERLAP:
        sims = index.vec.scores(question)
        best_i = index.chunks.index(hits[0].chunk)
        if sims[best_i] > 0.3 and hits[0].ranks.get("ngram") == 1:
            support = ABSTAIN_MIN_OVERLAP
    if not scored or support < ABSTAIN_MIN_OVERLAP:
        return Answer("I couldn't find this in the company policies, so I won't guess. I've routed your question "
                      "to the People & Operations team.", [], True, hits)
    best = scored[0]
    picked = [best]
    for cand in scored[1:3]:  # a second supporting sentence if it adds something
        if cand[2] == best[2] and cand[0] >= best[0] * 0.75 and cand[1] != best[1] and len(picked) < 2:
            picked.append(cand)
    text = " ".join(f"{s} [{cid}]" for _, s, cid in picked)
    return Answer(text, sorted({cid for _, _, cid in picked}), False, hits)


def validate_citations(text: str, retrieved_ids: set[str]) -> tuple[bool, list[str]]:
    """For LLM-written answers: every [doc#n] cited must have been retrieved, and there must be at least one."""
    cited = re.findall(r"\[([a-z_]+#\d+)\]", text)
    bad = [c for c in cited if c not in retrieved_ids]
    return (bool(cited) and not bad), bad
