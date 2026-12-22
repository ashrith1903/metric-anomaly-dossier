# Metric Anomaly Dossier

> ⚠️ **Synthetic data** — not real user behavior or business results.

An agentic AI system that investigates a SaaS revenue drop alert by gathering evidence across multiple data sources, tracking claim provenance, detecting conflicts between signals, and surfacing findings for human review — all within a bounded LangGraph workflow.

---

## Stakeholder & Decision

**Who:** Analytics engineer on-call responding to a revenue anomaly alert.  
**Decision:** Is this a real incident? What caused it? Which claims are credible enough to act on?  
**Constraint:** The agent must stop within a bounded number of investigation rounds and produce a structured dossier, not an open-ended chat.

---

## What It Does

```
Alert: Revenue dropped 35% in March 2024
         ↓
[initialize] → [analyze_metrics] → [analyze_notes] → [detect_conflicts]
                      ↑                                        ↓
                      └──────── new_leads ──────── [route: continue?]
                                                            ↓
                                                   [human_review] ← interrupt()
                                                            ↓
                                                   [synthesize_dossier]
```

- **Round 0:** Analyze the primary anomalous metric (revenue), compute z-scores, identify correlated signals (orders, support tickets)
- **Round 1+:** Follow correlation leads — analyze newly discovered metrics for anomalies
- **Conflict detection:** Temporal conflicts (Alice says March onset, Carol says February), causal conflicts (pricing bug vs. seasonal exhaustion)
- **Human review:** `interrupt()` pauses the graph; a reviewer accepts/rejects/requests-more-data on flagged claims
- **Dossier synthesis:** Structured output with confidence scores, all claims with provenance, deduplicated conflicts

---

## Key Design Decisions

| Decision | Why |
|---|---|
| `operator.add` on `claims`, `conflicts`, `new_leads` | LangGraph state fields accumulate across rounds without overwriting |
| `simulated_human_responses: dict \| None` | `None` triggers real `interrupt()`; `{}` bypasses it for testing |
| Conflict deduplication via `frozenset({a_id, b_id})` | `detect_conflicts` runs after every round; same pair would appear N times without dedup |
| Correlation leads gated: add claims only in round 1+ | Prevents double-counting metrics analyzed in round 0 |
| Confidence formula: `weight × (1 + 0.15n_sup − 0.25n_counter)` | Counterevidence penalizes more than supporting evidence boosts |

---

## Running It

```bash
# Requires Python 3.10+ and a project-local venv with LangGraph
uv venv .venv --python 3.13
source .venv/bin/activate
uv pip install langgraph

PYTHONPATH=. python3 src/demo.py
```

**Demo output (simulated mode — no API key needed):**
```
Investigation round 1/2 — analyzing: ['revenue']
Investigation round 2/2 — analyzing: ['orders', 'support_tickets']
Human review: 2 claims queued (simulated responses applied)
...
VERDICT: MEDIUM_CONFIDENCE | 6 unique conflicts | 5 claims reviewed
```

---

## Tests

```bash
# Stats and provenance (no LangGraph required)
python3 -m unittest tests/test_statistics.py tests/test_provenance.py tests/test_edge_cases.py -v

# Full suite including graph integration (requires .venv active)
source .venv/bin/activate
python3 -m unittest discover tests/ -v
# 61 tests, 9 skipped when LangGraph unavailable
```

---

## Project Structure

```
src/
  data/
    synthetic_dataset.py   # 18-month SaaS metrics, seed=42, anomaly planted at index 14
    analyst_notes.py       # 5 notes with planted temporal + causal conflicts
  tools/
    statistics.py          # Leave-one-out z-score, correlations, onset detection
    provenance.py          # EvidenceRef, Claim dataclasses, ProvenanceTracker
    conflict_detector.py   # Temporal + causal conflict detection, confidence scoring
  graph/
    state.py               # InvestigationState TypedDict with Annotated reducers
    nodes.py               # 5 node functions (initialize, analyze_metrics, ...)
    edges.py               # Routing: continue_investigation → human_review → synthesize
    graph.py               # build_graph() → compiled StateGraph with MemorySaver
  demo.py                  # Single invoke(), simulated human responses
tests/
  test_statistics.py       # 19 tests
  test_provenance.py       # 15 tests
  test_graph.py            # 15 tests (7 routing + 8 integration)
  test_edge_cases.py       # 12 edge case tests
```

---

## Interview Notes

- **Why LangGraph over a plain loop?** State persistence across rounds, `interrupt()` for genuine human-in-the-loop, conditional routing as explicit graph edges rather than buried `if` chains.
- **Why claim-level provenance?** A dossier without sources is just an opinion. Every claim traces back to a data signal or analyst note, with supporting/counter evidence tracked separately.
- **What would you change for production?** Replace `synthetic_dataset` + `analyst_notes` with real data connectors; wire `interrupt()` to a Slack/PagerDuty approval flow; add persistence beyond in-memory `MemorySaver`.
