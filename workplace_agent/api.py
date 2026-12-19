"""HTTP API.  uvicorn workplace_agent.api:app --reload  → http://localhost:8000"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .agent import WorkplaceAgent
from .core.directory import EMPLOYEES

app = FastAPI(title="Workplace Agent", version="1.0.0")
agent = WorkplaceAgent()


class Ask(BaseModel):
    employee_id: str
    message: str


@app.post("/ask")
def ask(body: Ask) -> dict:
    if body.employee_id not in EMPLOYEES:
        raise HTTPException(404, "unknown employee")
    r = agent.handle(body.employee_id, body.message)
    return {"text": r.text, "citations": r.citations, "actions": [asdict(a) for a in r.actions],
            "needs_info": r.needs_info, "flags": r.flags, "latency_ms": r.latency_ms}


@app.get("/requests")
def requests(status: str | None = None) -> list[dict]:
    return [{"id": r.id, "type": r.kind, "requester": r.requester, "status": r.status,
             "summary": r.summary, "steps": r.steps, "approvals": r.approvals, "reference": r.reference}
            for r in agent.ws.requests.values() if status is None or r.status == status]


@app.get("/approvals/{employee_id}")
def approvals(employee_id: str) -> list[str]:
    return [r.id for r in agent.ws.pending_for(employee_id)]


@app.get("/search")
def search(q: str, mode: str = "hybrid") -> list[dict]:
    return [{"id": h.chunk.id, "section": h.chunk.section, "score": round(h.score, 4), "ranks": h.ranks}
            for h in agent.index.search(q, k=5, mode=mode)]


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (Path(__file__).parent / "static" / "console.html").read_text()
