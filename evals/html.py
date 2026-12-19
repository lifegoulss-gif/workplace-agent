"""Renders the public eval scorecard (docs/index.html, served by GitHub Pages). Same design system as Relay."""

from __future__ import annotations

import html
from typing import Any

CSS = """
:root{color-scheme:dark;--bg:#0f1115;--surface-1:#171a21;--surface-2:#1e222b;--line:#2a2f3a;
--text-primary:#eceff4;--text-secondary:#9aa3b2;--series-1:#338ced;--good:#0aac23;--critical:#eb6263}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text-primary);
font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:48px 28px 80px}
.kicker{color:var(--series-1);font-weight:600;letter-spacing:.08em;text-transform:uppercase;font-size:12px}
h1{font-size:34px;margin:6px 0 8px;letter-spacing:-.02em}h2{font-size:20px;margin:44px 0 14px}
.lede{color:var(--text-secondary);max-width:780px;margin:0}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:28px}
.tile{background:var(--surface-1);border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.tile .v{font-size:30px;font-weight:700;letter-spacing:-.02em}.tile .l{color:var(--text-secondary);font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--line);border-radius:14px;padding:22px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.bars{display:flex;flex-direction:column;gap:12px}
.bar-row{display:grid;grid-template-columns:120px 1fr 70px;align-items:center;gap:12px}
.bar-row .name{color:var(--text-secondary);font-size:13px}
.track{height:14px;background:var(--surface-2);border-radius:4px}
.fill{height:14px;background:var(--series-1);border-radius:0 4px 4px 0}
.bar-row .val{font-variant-numeric:tabular-nums;font-size:13px;text-align:right}
.bar-row:hover .fill{filter:brightness(1.18)}
.tip{position:fixed;pointer-events:none;background:#000;border:1px solid var(--line);border-radius:8px;
padding:8px 10px;font-size:12px;opacity:0;transition:opacity .1s;z-index:9}
.callout{border-left:3px solid var(--series-1);padding:10px 16px;background:var(--surface-2);border-radius:0 10px 10px 0;margin-top:16px}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--text-secondary);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.05em}
.pass{color:var(--good);font-weight:600}.fail{color:var(--critical);font-weight:600}
code{background:var(--surface-2);padding:2px 6px;border-radius:6px;font-size:12.5px}
details summary{cursor:pointer;color:var(--series-1);font-size:12.5px;margin-top:4px}
pre{white-space:pre-wrap;background:var(--surface-2);padding:10px;border-radius:8px;color:var(--text-secondary);font-size:12.5px}
.muted{color:var(--text-secondary)}footer{margin-top:56px;color:var(--text-secondary);font-size:13px}
@media(max-width:860px){.tiles{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}}
"""

JS = """const tip=document.querySelector('.tip');document.querySelectorAll('[data-tip]').forEach(el=>{
el.addEventListener('mousemove',e=>{tip.innerHTML=el.dataset.tip;tip.style.opacity=1;tip.style.left=(e.clientX+14)+'px';
tip.style.top=(e.clientY+14)+'px'});el.addEventListener('mouseleave',()=>tip.style.opacity=0)});"""


def _bars(rows: list[tuple[str, float, str, str]]) -> str:
    out = []
    for name, v, label, tip in rows:
        pct = 0 if v == 0 else max(1.5, v * 100)
        out.append(f'<div class="bar-row" data-tip="{html.escape(tip)}"><span class="name">{html.escape(name)}</span>'
                   f'<div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div>'
                   f'<span class="val">{label}</span></div>')
    return '<div class="bars">' + "".join(out) + "</div>"


def render(summary: dict[str, Any], ret: dict[str, Any], qa: dict[str, Any], tasks: list[dict[str, Any]]) -> str:
    t = summary["tasks"]
    hy = ret["hybrid"]
    tiles = [(f"{t['passed']}/{t['total']}", "end-to-end tasks & approval journeys"),
             (f"{qa['citation_accuracy']:.0%}", "answers cite the correct policy clause"),
             (f"{qa['abstain_recall']:.0%}", "out-of-policy questions correctly refused"),
             (f"{hy['recall@3']:.0%}", "retrieval recall@3 (hybrid)")]
    tiles_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{lab}</div></div>' for v, lab in tiles)
    r3 = _bars([(m, v["recall@3"], f"{v['recall@3']:.0%}", f"{m}: recall@1 {v['recall@1']:.0%}, MRR {v['mrr']:.3f}")
                for m, v in ret.items()])
    mrr = _bars([(m, v["mrr"], f"{v['mrr']:.3f}", f"{m}: misses@3 = {len(v['misses@3'])}") for m, v in ret.items()])
    rows = []
    for x in tasks:
        badge = '<span class="pass">✓ pass</span>' if x["passed"] else '<span class="fail">✗ ' + html.escape("; ".join(x["failures"])) + "</span>"
        rows.append(f"<tr><td><code>{html.escape(x['name'])}</code><div class='muted'>{x['kind']}</div></td>"
                    f"<td>{html.escape(x['message'])}<details><summary>agent reply</summary><pre>{html.escape(x['reply'])}</pre></details></td>"
                    f"<td>{badge}</td></tr>")
    qa_rows = "".join(f"<tr><td>{html.escape(r['q'])}</td><td><code>{r['gold']}</code></td>"
                      f"<td>{'<span class=pass>✓</span>' if r['ok'] else '<span class=fail>✗</span>'} "
                      f"<span class='muted'>{html.escape(', '.join(r['cited']) or 'abstained')}</span></td></tr>" for r in qa["rows"])
    ua_rows = "".join(f"<tr><td>{html.escape(r['q'])}</td><td>{'<span class=pass>✓ refused</span>' if r['abstained'] else '<span class=fail>✗ answered</span>'}</td></tr>"
                      for r in qa["unanswerable"])
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Workplace Agent · eval scorecard</title><style>{CSS}</style></head><body><div class="tip"></div><div class="wrap">
<header><div class="kicker">Workplace Agent · eval scorecard</div><h1>An enterprise-services agent you can audit</h1>
<p class="lede">Meeting rooms, business travel, procurement and policy questions, handled by one agent that cites the exact clause
behind every decision, refuses to guess, and can't approve its own work. Every number below is regenerated by CI on each commit.</p></header>
<div class="tiles">{tiles_html}</div>
<h2>Retrieval: lexical vs character n-gram vs hybrid (RRF)</h2>
<div class="grid2"><div class="card"><div class="muted" style="margin-bottom:12px">Recall@3 on 32 labelled questions (paraphrases + typos)</div>{r3}</div>
<div class="card"><div class="muted" style="margin-bottom:12px">Mean reciprocal rank</div>{mrr}</div></div>
<div class="callout">Honest result: on a 30-chunk corpus BM25 alone is already the best ranker. Hybrid matches its recall@3 and costs a little MRR;
it's kept as insurance for misspellings and vocabulary BM25 has never seen, which matters more as the corpus grows. See LESSONS.md.</div>
<h2>End-to-end tasks</h2><div class="card"><table><thead><tr><th>Scenario</th><th>Request</th><th>Result</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Grounded answers</h2><div class="grid2"><div class="card"><table><thead><tr><th>Question</th><th>Gold clause</th><th>Cited</th></tr></thead><tbody>{qa_rows}</tbody></table></div>
<div class="card"><table><thead><tr><th>Out-of-policy question</th><th>Behaviour</th></tr></thead><tbody>{ua_rows}</tbody></table>
<div class="callout">Refusing beats inventing a policy. Unanswered questions become a People-Ops ticket instead of a hallucinated answer.</div></div></div>
<footer>Generated by <code>python -m evals.run</code> · no LLM or network needed to reproduce.</footer></div><script>{JS}</script></body></html>"""
