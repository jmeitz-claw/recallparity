# RecallParity Lite

Measure whether multi-agent and multi-model memory actually keeps what matters across real compactions and handoffs.

- **Auto-Canaries from Your Real Docs (`recallparity extract` / `--from-source`)**: automatically extracts real standing rules, negations, numeric limits, and identifiers from your own `AGENTS.md`, `CLAUDE.md`, or `CONTRIBUTING.md` — no manual canary authoring required.
- **4-Way Semantic Verdict + Typed Distortion Diagnosis**:
  - `survived`: exact fact/rule preserved with polarity, modality, quantity, and scope intact (including meaning-preserving synonym rewrites like `two reviewers` ↔ `a pair of approvers`, `must` ↔ `mandatory`, `at least` ↔ `minimum`)
  - `dropped`: absent after compaction/handoff
  - `distorted`: present in memory, but silently mutated (`value_changed`, `negation_flipped`, `rule_softened`, `scope_shifted`) — catching double negation, bound inversion (`max` ↔ `min`), exception-injection loopholes (`unless urgent`), and historical/deprecated cancellation
  - `misread`: survived intact in memory, yet the consumer reader still got it wrong
- **4 Real Memory Adapters**: `plain-file` (`CLAUDE.md`/`AGENTS.md`), `summary-chain` (pluggable `--compactor-cmd`), `a2a` (A2A-style handoff JSON), and `local-store` (Mem0/Lore local JSON or localhost REST API).
- **Zero dependencies** — stdlib-only Python 3.9+ (tested on Python 3.9 and 3.13, offline-first).


## Install

PyPI is not live yet. Install this release from GitHub:

```bash
pip install git+https://github.com/jmeitz-claw/recallparity.git@v1.0.0
```

## Quick Start

```bash
# Extract real rules from your own AGENTS.md / CONTRIBUTING.md
recallparity extract --source AGENTS.md -o canaries.json

# Track your real rules through compaction in CI
recallparity run --from-source AGENTS.md --compactor soften-rules --fail-on-distortion

# Or run built-in presets across adapters
recallparity run --preset default-engineering --adapter a2a --reader negation-blind --fail-on-misread
```

## Benchmark Snapshot (3 Real OSS Repos + Real Local LLM)
- **41 auto-extracted rules** across `astral-sh/ruff`, `pytest-dev/pytest`, and `pydantic/pydantic`:
  - `pytest-dev/pytest`: TF-IDF compaction dropped survival to **7.7% (1/13)**; Pro `pin-list` recovered **100.0% (13/13)** by pinning just **2.81%** of the doc.
- **Real LLM reader (`Qwen2.5-0.5B-Instruct-Q4_K_M`)** on an unmodified 1.5 KB `pydantic/pydantic` brief: **5 of 6 intact rules were misread (16.7% survival)**, proving storage survival ≠ reader recall.

## Upgrade to RecallParity Pro ($19)

Get RecallParity Pro ($19) at https://meitzcraft7.gumroad.com/l/zxggzw

RecallParity Pro is also included in the [Agent Safety Bundle](https://meitzcraft7.gumroad.com/l/cqzwpx) and the [Agent Dev Tools All-Access Bundle](https://meitzcraft7.gumroad.com/l/quhxsd).

Pro adds **Minimal Pin-List + Before/After Replay Proof (`recallparity pin-list`)**, **RuleSurvival Half-Life (`recallparity survival`)**, **Cross-Model Parity Diff (`recallparity cross-model`)**, and **Self-Contained HTML Reports (`--format html`)**.

## License
MIT
