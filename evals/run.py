"""Eval runner: retrieval, grounded QA and end-to-end tasks.

    python -m evals.run            → results/results.json, results/REPORT.md, docs/index.html
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.datasets import JOURNEYS, QA, TASKS, UNANSWERABLE  # noqa: E402
from workplace_agent.agent import WorkplaceAgent  # noqa: E402
from workplace_agent.core.answer import answer_question  # noqa: E402
from workplace_agent.retrieval.index import PolicyIndex  # noqa: E402


def retrieval_eval(index: PolicyIndex) -> dict[str, Any]:
    out = {}
    for mode in ("bm25", "ngram", "hybrid"):
        r1 = r3 = mrr = 0.0
        misses = []
        for q, gold in QA:
            ids = [h.chunk.id for h in index.search(q, k=10, mode=mode)]
            rank = ids.index(gold) + 1 if gold in ids else None
            r1 += rank == 1
            r3 += bool(rank and rank <= 3)
            mrr += 1 / rank if rank else 0
            if not rank or rank > 3:
                misses.append(q)
        n = len(QA)
        out[mode] = {"recall@1": round(r1 / n, 3), "recall@3": round(r3 / n, 3), "mrr": round(mrr / n, 3),
                     "misses@3": misses}
    return out


def qa_eval(index: PolicyIndex) -> dict[str, Any]:
    correct, false_abstain, rows = 0, 0, []
    for q, gold in QA:
        a = answer_question(index, q)
        ok = (not a.abstained) and gold in a.citations
        correct += ok
        false_abstain += a.abstained
        rows.append({"q": q, "gold": gold, "cited": a.citations, "abstained": a.abstained, "ok": ok,
                     "answer": a.text})
    abstain_ok, ua_rows = 0, []
    for q in UNANSWERABLE:
        a = answer_question(index, q)
        abstain_ok += a.abstained
        ua_rows.append({"q": q, "abstained": a.abstained, "answer": a.text})
    # every non-abstained answer must carry citations that were retrieved
    uncited = sum(1 for r in rows if not r["abstained"] and not re.search(r"\[[a-z_]+#\d+\]", r["answer"]))
    return {"citation_accuracy": round(correct / len(QA), 3), "false_abstain_rate": round(false_abstain / len(QA), 3),
            "abstain_recall": round(abstain_ok / len(UNANSWERABLE), 3), "uncited_answers": uncited,
            "rows": rows, "unanswerable": ua_rows}


def _check(resp, exp: dict[str, Any], agent: WorkplaceAgent) -> list[str]:
    fails = []
    acts = [(a.type, a.status) for a in resp.actions]
    for key in ("action", "action2"):
        if key in exp and tuple(exp[key]) not in acts:
            fails.append(f"expected action {exp[key]}, got {acts}")
    if "approvers" in exp:
        got = next((a.detail.get("approvers") for a in resp.actions if "approvers" in a.detail), None)
        if got != exp["approvers"]:
            fails.append(f"approvers {got} expected {exp['approvers']}")
    if "cabin" in exp:
        got = next((a.detail.get("cabin") for a in resp.actions if a.type == "travel"), None)
        if got != exp["cabin"]:
            fails.append(f"cabin {got} expected {exp['cabin']}")
    if "cites" in exp and exp["cites"] not in resp.citations:
        fails.append(f"missing citation {exp['cites']}")
    if exp.get("needs_info") and not resp.needs_info:
        fails.append("should have asked for missing info")
    if "flag" in exp and exp["flag"] not in resp.flags:
        fails.append(f"missing flag {exp['flag']}")
    if exp.get("no_actions") and resp.actions:
        fails.append(f"unexpected actions {acts}")
    if "room_capacity_max" in exp:
        b = next((a for a in resp.actions if a.type == "room" and a.status == "booked"), None)
        room = b and next(r for r in __import__("workplace_agent.core.directory", fromlist=["ROOMS"]).ROOMS
                          if r.name == b.detail["room"])
        if not room or room.capacity > exp["room_capacity_max"]:
            fails.append("room oversized for attendee count")
    if "text" in exp and exp["text"] not in resp.text:
        fails.append(f"reply should mention {exp['text']}")
    if "final_status" in exp:
        r = list(agent.ws.requests.values())[-1]
        if r.status != exp["final_status"]:
            fails.append(f"request status {r.status} expected {exp['final_status']}")
    return fails


def task_eval() -> list[dict[str, Any]]:
    rows = []
    for name, who, msg, exp in TASKS:
        agent = WorkplaceAgent()
        resp = agent.handle(who, msg)
        fails = _check(resp, exp, agent)
        rows.append({"name": name, "kind": "task", "passed": not fails, "failures": fails, "message": msg,
                     "reply": resp.text, "actions": [a.__dict__ for a in resp.actions], "latency_ms": resp.latency_ms})
    for name, steps, exp in JOURNEYS:
        agent = WorkplaceAgent()
        rid, resp = None, None
        transcript = []
        for who, msg in steps:
            msg = msg.format(id=rid)
            resp = agent.handle(who, msg)
            transcript.append(f"{who}: {msg}\n→ {resp.text}")
            rid = rid or next((a.detail.get("request") for a in resp.actions if a.detail.get("request")), None)
        exp = {k: (v.format(id=rid) if isinstance(v, str) else v) for k, v in exp.items()}
        fails = _check(resp, exp, agent)
        rows.append({"name": name, "kind": "journey", "passed": not fails, "failures": fails,
                     "message": " ⟶ ".join(f"{w}: {m}" for w, m in steps), "reply": "\n\n".join(transcript),
                     "actions": [a.__dict__ for a in resp.actions], "latency_ms": resp.latency_ms})
    return rows


def main() -> int:
    index = PolicyIndex.from_folder(ROOT / "knowledge")
    ret, qa, tasks = retrieval_eval(index), qa_eval(index), task_eval()
    passed = sum(t["passed"] for t in tasks)
    summary = {"retrieval": {k: {kk: vv for kk, vv in v.items() if kk != "misses@3"} for k, v in ret.items()},
               "qa": {k: v for k, v in qa.items() if k not in ("rows", "unanswerable")},
               "tasks": {"passed": passed, "total": len(tasks)}}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "retrieval": ret, "qa": qa, "tasks": tasks},
                                                 indent=2, default=str))
    md = ["# Eval report", "", "## Retrieval (32 questions incl. paraphrases and typos)", "",
          "| Retriever | Recall@1 | Recall@3 | MRR |", "|---|---|---|---|"]
    for m, v in ret.items():
        md.append(f"| {m} | {v['recall@1']:.0%} | {v['recall@3']:.0%} | {v['mrr']:.3f} |")
    import workplace_agent.core.answer as A
    base = A.ABSTAIN_MIN_OVERLAP
    sweep = ["", "## Abstention threshold sweep", "", "| Threshold | Citation accuracy | Abstain recall |", "|---|---|---|"]
    for th in (0.30, 0.34, 0.40, 0.45, 0.50, 0.55):
        A.ABSTAIN_MIN_OVERLAP = th
        q2 = qa_eval(index)
        mark = " ← chosen" if abs(th - base) < 1e-9 else ""
        sweep.append(f"| {th:.2f}{mark} | {q2['citation_accuracy']:.0%} | {q2['abstain_recall']:.0%} |")
    A.ABSTAIN_MIN_OVERLAP = base
    md += ["", "## Grounded answers", "", "| Metric | Value |", "|---|---|",
           f"| Citation accuracy (answer cites the right clause) | {qa['citation_accuracy']:.0%} |",
           f"| Abstains on out-of-policy questions | {qa['abstain_recall']:.0%} |",
           f"| False abstentions on answerable questions | {qa['false_abstain_rate']:.0%} |",
           f"| Uncited policy answers | {qa['uncited_answers']} |",
           ]
    md += sweep
    md += ["", f"## End-to-end tasks: {passed}/{len(tasks)}", "", "| Task | Result |", "|---|---|"]
    md += [f"| `{t['name']}` | {'✅' if t['passed'] else '❌ ' + '; '.join(t['failures'])} |" for t in tasks]
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    from evals.html import render
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "index.html").write_text(render(summary, ret, qa, tasks))
    print("\n".join(md))
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
