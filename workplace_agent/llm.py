"""Optional generative answers, with a hard guard.

If OPENAI_API_KEY (or any OpenAI-compatible endpoint via OPENAI_BASE_URL) is set, the agent may let a model
phrase the answer from the retrieved clauses. The model's output is only accepted if every citation it uses was
actually retrieved and it cites at least one; otherwise we fall back to the extractive answer. The model can
make the wording nicer, never the facts looser.
"""

from __future__ import annotations

import json
import os
import urllib.request

from .core.answer import Answer, answer_question, validate_citations
from .retrieval.index import PolicyIndex

SYSTEM = ("You answer employee questions using ONLY the policy excerpts given. Cite each fact with its id in square "
          "brackets, e.g. [travel_policy#3]. If the excerpts don't answer the question, reply exactly: ABSTAIN.")


def _chat(messages: list[dict], model: str) -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    req = urllib.request.Request(f"{base}/chat/completions", method="POST",
                                 data=json.dumps({"model": model, "messages": messages, "temperature": 0}).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def generative_answer(index: PolicyIndex, question: str, model: str = "gpt-4o-mini", chat=_chat) -> Answer:
    extractive = answer_question(index, question)
    if extractive.abstained or not (os.environ.get("OPENAI_API_KEY") or chat is not _chat):
        return extractive  # abstention is decided by retrieval, not by the model
    context = "\n\n".join(f"[{h.chunk.id}] {h.chunk.section}\n{h.chunk.text}" for h in extractive.hits)
    try:
        text = chat([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"}], model)
    except Exception:
        return extractive
    ok, _bad = validate_citations(text, {h.chunk.id for h in extractive.hits})
    if text == "ABSTAIN" or not ok:
        return extractive
    import re
    return Answer(text, sorted(set(re.findall(r"\[([a-z_]+#\d+)\]", text))), False, extractive.hits)
