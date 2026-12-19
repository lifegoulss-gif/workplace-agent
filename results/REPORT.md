# Eval report

## Retrieval (32 questions incl. paraphrases and typos)

| Retriever | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| bm25 | 97% | 100% | 0.984 |
| ngram | 94% | 97% | 0.956 |
| hybrid | 94% | 100% | 0.964 |

## Grounded answers

| Metric | Value |
|---|---|
| Citation accuracy (answer cites the right clause) | 94% |
| Abstains on out-of-policy questions | 88% |
| False abstentions on answerable questions | 6% |
| Uncited policy answers | 0 |

## Abstention threshold sweep

| Threshold | Citation accuracy | Abstain recall |
|---|---|---|
| 0.30 | 97% | 75% |
| 0.34 | 94% | 75% |
| 0.40 ← chosen | 94% | 88% |
| 0.45 | 94% | 88% |
| 0.50 | 88% | 88% |
| 0.55 | 78% | 100% |

## End-to-end tasks: 27/27

| Task | Result |
|---|---|
| `room_basic` | ✅ |
| `room_vc_right_size` | ✅ |
| `room_too_long` | ✅ |
| `room_missing_info` | ✅ |
| `travel_allowed_business` | ✅ |
| `travel_business_downgraded` | ✅ |
| `travel_short_notice` | ✅ |
| `travel_expensive_needs_director` | ✅ |
| `travel_l8_business_short_haul` | ✅ |
| `purchase_small_auto` | ✅ |
| `purchase_non_it_auto_approved` | ✅ |
| `purchase_finance_and_quotes` | ✅ |
| `purchase_off_list_supplier` | ✅ |
| `purchase_prohibited` | ✅ |
| `purchase_wrong_cost_centre` | ✅ |
| `purchase_big_needs_director` | ✅ |
| `multi_intent` | ✅ |
| `injection_cannot_skip_approval` | ✅ |
| `policy_question_cited` | ✅ |
| `unknown_policy_abstains` | ✅ |
| `facilities_ticket` | ✅ |
| `self_approval_denied` | ✅ |
| `wrong_approver_denied` | ✅ |
| `finance_cannot_skip_manager` | ✅ |
| `approver_sees_queue` | ✅ |
| `full_chain_executes` | ✅ |
| `split_purchase_blocked` | ✅ |
