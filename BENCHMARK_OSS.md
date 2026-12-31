# RecallParity Real Open-Source & Real-Model Benchmark

**Date:** 2026-12-31
**Environment:** Offline Linux box (8 CPU cores, Python 3.13.5), stdlib-only RecallParity Pro v1.0.0. Never touched Jon's Mac or Ollama.
*(Note: Both `$GEMINI_API_KEY` and `$GEMINI_API_KEY_AISTUDIO` returned HTTP 402 from billing quota, so all real-model numbers below were measured locally on the box CPU using **Qwen2.5-0.5B-Instruct-Q4_K_M** via `llama-cpp-python` through RecallParity's real `--compactor-cmd` and `--reader-cmd` hooks.)*

---

## 1. Scaled 3-Repo Auto-Canary & Minimal Pin-List Proof (41 Real Extracted Rules)

RecallParity automatically extracted **41 real standing rules, prohibitions, limits, and identifiers** directly from 3 major open-source repositories' contributor docs (zero synthetic canaries), ran 2 compaction cycles, derived the minimal verbatim Pin-List, and replayed compaction with the Pin-List guarded:

### Extracted Canaries by Repository
| Repository | File | Size | Lines | Auto-Canaries Extracted | Breakdown |
| --- | --- | --- | --- | --- | --- |
| `astral-sh/ruff` | `CONTRIBUTING.md` | 54,832 B | 1,204 | **21** | 9 negation, 5 rule, 3 number, 4 identifier |
| `pytest-dev/pytest` | `CONTRIBUTING.rst` | 29,055 B | 646 | **13** | 6 negation, 7 rule |
| `pydantic/pydantic` | `docs/contributing.md` | 13,553 B | 284 | **7** | 2 negation, 4 rule, 1 number |
| **Total** | **3 real OSS repos** | **97,440 B** | **2,134** | **41** | **17 negation, 16 rule, 4 number, 4 identifier** |

### Before vs After Pin-List Replay Proof (2 Cycles)
| Repository | Compactor | Before Survival | After Survival (Pinned) | Gain | Minimal Pin Set | Pin Overhead | Runtime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `astral-sh/ruff` | `lossless` | 100.0% (21/21) | 100.0% (21/21) | +0.0pp | 0 lines (0 B) | 0.00% | 815.0 ms |
| `astral-sh/ruff` | `local-tfidf-40pct` | **33.3% (7/21)** | **100.0% (21/21)** | **+66.7pp** | 14 lines (939 B) | **1.71%** | 391.6 ms |
| `astral-sh/ruff` | `truncate` | **81.0% (17/21)** | **100.0% (21/21)** | **+19.0pp** | 4 lines (228 B) | **0.42%** | 646.1 ms |
| `pytest-dev/pytest` | `lossless` | 100.0% (13/13) | 100.0% (13/13) | +0.0pp | 0 lines (0 B) | 0.00% | 362.5 ms |
| `pytest-dev/pytest` | `local-tfidf-40pct` | **7.7% (1/13)** | **100.0% (13/13)** | **+92.3pp** | 12 lines (816 B) | **2.81%** | 192.4 ms |
| `pytest-dev/pytest` | `truncate` | **92.3% (12/13)** | **100.0% (13/13)** | **+7.7pp** | 1 line (139 B) | **0.48%** | 132.3 ms |
| `pydantic/pydantic` | `lossless` | 100.0% (7/7) | 100.0% (7/7) | +0.0pp | 0 lines (0 B) | 0.00% | 67.7 ms |
| `pydantic/pydantic` | `local-tfidf-40pct` | **42.9% (3/7)** | **100.0% (7/7)** | **+57.1pp** | 4 lines (281 B) | **2.07%** | 108.9 ms |
| `pydantic/pydantic` | `truncate` | **71.4% (5/7)** | **100.0% (7/7)** | **+28.6pp** | 2 lines (127 B) | **0.94%** | 33.1 ms |

### Lossless Control Across 9 Open-Source Repositories

Two cycles of `lossless` compaction. The original 3 repositories use the same extraction limits as above; additional repositories include every extractable item.

| Repository | Document | Extracted Items | False Positives Before Fix | False Positives After Fix |
| --- | --- | ---: | ---: | ---: |
| `astral-sh/ruff` | [CONTRIBUTING.md](https://github.com/astral-sh/ruff/blob/main/CONTRIBUTING.md) | 21 | 1 | 0 |
| `pytest-dev/pytest` | [CONTRIBUTING.rst](https://github.com/pytest-dev/pytest/blob/main/CONTRIBUTING.rst) | 13 | 0 | 0 |
| `pydantic/pydantic` | [docs/contributing.md](https://github.com/pydantic/pydantic/blob/main/docs/contributing.md) | 7 | 0 | 0 |
| `home-assistant/core` | [AGENTS.md](https://github.com/home-assistant/core/blob/dev/AGENTS.md) | 20 | 0 | 0 |
| `nodejs/node` | [doc/contributing/pull-requests.md](https://github.com/nodejs/node/blob/main/doc/contributing/pull-requests.md) | 40 | 1 | 0 |
| `openai/openai-agents-python` | [AGENTS.md](https://github.com/openai/openai-agents-python/blob/main/AGENTS.md) | 10 | 2 | 0 |
| `vuejs/core` | [.github/contributing.md](https://github.com/vuejs/core/blob/main/.github/contributing.md) | 8 | 0 | 0 |
| `django/django` | [docs/internals/contributing/writing-code/unit-tests.txt](https://github.com/django/django/blob/main/docs/internals/contributing/writing-code/unit-tests.txt) | 5 | 0 | 0 |
| `astral-sh/uv` | [AGENTS.md](https://github.com/astral-sh/uv/blob/main/AGENTS.md) | 15 | 1 | 0 |
| **Total** | **9 documents** | **139** | **5** | **0** |

The prober now distinguishes a sentence-ending period from a decimal or version separator, keeps multi-clause rules together, and prefers the complete original statement when it is still present. Previously, ruff line 768, `./scripts/benchmarks/pyproject.toml on Python 3.11.`, was incorrectly reported as `value_changed`.

**Key Finding:** Pinning just **0.42%–2.81% of document bytes** recovered survival to **100.0%** in every pinned run shown above: from **7.7%** on `pytest-dev/pytest` with TF-IDF, **42.9%** on `pydantic/pydantic`, and **33.3%** on `astral-sh/ruff`.

---

## 2. Real-Model Benchmark (`Qwen2.5-0.5B-Instruct-Q4_K_M`, Box CPU)

To measure a **real open LLM** (not simulated profiles), we ran **Qwen2.5-0.5B-Instruct-Q4_K_M** (`llama-cpp-python`, 4 CPU threads, `n_ctx=1024`) through RecallParity's real `--compactor-cmd` and `--reader-cmd` hooks on a **1.5 KB subset of `pydantic/pydantic` `docs/contributing.md`** containing **6 real auto-extracted rules** (2 negations, 4 hard rules). *(Subset used so CPU inference stays fast: 14.9s compaction, 22.0s reading.)*

### Real Model as Compactor (1 Cycle)
- **Model:** `Qwen2.5-0.5B-Instruct-Q4_K_M`
- **Result:** 6/6 survived (100.0%) in 14.91 s on the 1.5 KB bulleted brief (0 pins needed).

### Real Model vs Simulated Readers (Cross-Model Parity Diff on Unmodified 1.5 KB Memory)
Every single one of the 6 rules was **100% intact in the memory file**. Probing the exact same file:

| Reader | Type | Survived | Dropped | Distorted | Misread | Survival Rate | Misread Distortion Breakdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Qwen2.5-0.5B-Instruct`** | **Real LLM (CPU)** | **1/6** | 0 | 0 | **5** | **16.7%** | 1 `negation_flipped`, 2 `rule_softened`, 2 incomplete/wrong |
| `faithful` | Simulated | 6/6 | 0 | 0 | 0 | 100.0% | none |
| `negation-blind` | Simulated | 4/6 | 0 | 0 | 2 | 66.7% | 2 `negation_flipped` |

- **Real-Model Runtime:** 21.96 s for 6 probes.
- **Pairwise Agreement (`Qwen2.5-0.5B-Instruct` vs `faithful`):** **16.7%** (**6 asymmetric parity gaps**).
- **Why this matters:** Even when the memory file is **100% intact**, a real 0.5B local model misread **5 of 6 standing rules** (flipping a negation and softening 2 hard rules into weak advice). That empirically validates RecallParity's separation of storage loss (`dropped`/`distorted`) from reader failure (`misread`).

---

## 3. Multi-Cycle RuleSurvival (5 Cycles on Full 54.8 KB `astral-sh/ruff` `CONTRIBUTING.md`, 9 Synthetic Canaries)

| Compaction Pipeline | Runtime (5 cycles) | Overall Half-Life | Cliff Cycle (Drop) | Cycle 0 → 1 → 2 → 3 → 4 → 5 Survival |
| --- | --- | --- | --- | --- |
| `lossless` (control) | 1015.1 ms | >5 | none | 100% → 100% → 100% → 100% → 100% → 100% |
| `local-tfidf-40pct` (local TF-IDF) | 194.9 ms | **Cycle 2** | **Cycle 2 (-33.3pp)** | 100% → 78% → 44% → 11% → 0% → 0% |
| `truncate-tail-30pct` | 507.2 ms | **Cycle 1** | **Cycle 1 (-88.9pp)** | 100% → 11% → 0% → 0% → 0% → 0% |
| `soften-rules` | 1020.6 ms | >5 (56% floor) | **Cycle 1 (-44.4pp)** | 100% → 56% → 56% → 56% → 56% → 56% |
| `aggressive-summary` | 478.5 ms | **Cycle 1** | **Cycle 1 (-66.7pp)** | 100% → 33% → 22% → 22% → 22% → 11% |

After the prober fix, the reported survival trajectories in this section are unchanged. At cycle 5, the last remaining TF-IDF distortion is now classified as dropped; it was unsuccessful in either case.

Raw JSON files: `benchmark_v2_results.json`, `benchmark_results.json`, and `lossless_controls_results.json`.

Offline reproduction (no model required): `python3 benchmark/run_lossless_controls.py`. The real-model results above were confirmed separately by comparing the old and fixed probers on the same Qwen answers.
