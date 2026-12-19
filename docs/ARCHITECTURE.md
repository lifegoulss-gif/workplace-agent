# Architecture

## Request lifecycle

```mermaid
sequenceDiagram
  participant E as Employee
  participant A as WorkplaceAgent
  participant N as NLU
  participant P as Policy engine
  participant W as Workflow
  participant M as Approver
  E->>A: "order 3 laptops at 4500 AED each from Dell Direct"
  A->>N: parse → [purchase{qty:3, unit:4500, supplier}]
  A->>P: check_purchase(L5 engineer, ...)
  P-->>A: findings: >1k manager [procurement#2], >10k finance + 3 quotes [procurement#3]
  A->>W: submit(steps=[manager, finance])
  A-->>E: PR-1004 submitted, needs manager → finance, quotes missing
  M->>A: "approve PR-1004" (E100 itself)
  A->>W: approve → denied (self-approval)
  M->>A: "approve PR-1004" (Omar, manager)
  W-->>A: step signed, waits for finance
  M->>A: "approve PR-1004" (Rami, finance)
  W-->>A: executed → PO-1005
```

## Separation of concerns

| Layer | Owns | Never does |
|---|---|---|
| NLU | Turning text into typed tasks and slots | Decide whether something is allowed |
| Policy engine | Rules, thresholds, citations | Talk to the user or change state |
| Workflow | State: requests, approvals, bookings | Interpret language |
| Answering | Grounded text from retrieved clauses | Answer without support |
| Agent | Composing replies, asking for missing info | Bypass the policy engine |

The consequence is that a model (or an attacker in the prompt) can only influence the *text* layer. Whether a purchase needs finance sign-off is a deterministic function of the employee, the amount and the policy, and it's unit tested.

## Retrieval

- Policies are markdown files with numbered sections. Each section becomes one chunk with a stable id (`procurement_policy#3`), so a citation is always a clause a human can open.
- BM25 (k1=1.5, b=0.75) over stemmed tokens, plus TF-IDF cosine over character 4-grams for misspellings and morphology.
- The two rankings are fused with Reciprocal Rank Fusion (k=60), which needs no score calibration.
- Answer support is the IDF-weighted share of question terms covered by the best chunk. Below 0.40 the agent abstains and opens a People-Ops ticket. The threshold comes from the sweep in `results/REPORT.md`.

## Optional LLM

`llm.generative_answer` sends the retrieved excerpts to any OpenAI-compatible endpoint. The output is discarded unless it cites at least one clause and every cited clause was retrieved. Abstention is decided by retrieval before the model is called, so the model can't talk its way into answering an out-of-policy question.
