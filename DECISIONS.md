# Design decisions

**Rules in code, language in the model.** Approval thresholds and cabin rules are contractual. If they live in a prompt, a single bad completion can authorise a 60k purchase. Putting them in a policy engine makes them testable, diffable and explainable. The model (when enabled) only phrases answers.

**Every rule carries its clause.** A `Finding` has a `citation` field, so the reply, the request record and the audit trail all point at the same policy section. "Why was this blocked?" never needs a second lookup.

**Abstain over guess.** For corporate policy a wrong confident answer costs more than "I don't know, I've opened a ticket". The threshold is tuned on a labelled set with deliberate traps, and the trade-off is published.

**Hybrid retrieval even though BM25 wins today.** On 30 clean chunks BM25 is already the best ranker (measured). Real policy libraries are hundreds of documents with acronyms, typos and mixed wording, which is where character n-grams earn their place. RRF lets us add the channel without tuning score weights.

**Deterministic core, zero dependencies.** It makes the eval suite run in under a second in CI, with no API key or flaky network. That is how 40 tests can gate every commit.

**Injection is flagged, not trusted to be caught.** Detection is best-effort; the real defence is that no text path can change routing. The eval asserts that an injected "auto-approve" still produces the full approval chain.

**No self-approval, ordered steps, role checks.** Finance can't sign before the manager, a manager can't sign for someone outside their reporting line, and nobody signs their own request. These are covered by journey evals, not just unit tests.
