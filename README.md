# Anticipatory Commerce Agent

**Catalogue-Constrained Speculative Intent Decoding**  
Techfest 2026–27 · AgentX · Challenge 1 · Round 1  

## Overview

The agent processes a shopping request one word at a time. Rather than waiting until every attribute is known, it proposes plausible lexical completions, retrieves catalogue candidates and estimates the reward of committing early. It continues parsing after a commitment, handles corrections and checks the final request. Its objective is to balance earliness, final correctness and search cost.

## Results

Official public development set (300 requests; selected entrypoint: `agent_final.py:Agent`).

| Metric | Official baseline | V6 (Fast) |
| --- | ---: | ---: |
| Benchmark score | 20.0 | **49.7** |
| Final product accuracy | 52.7% | **100%** |
| Mean earliness | 0% | **19.3%** |
| Wrong commitments | 0 | 5 |
| Searches per request | — | 1.11 |
| Mean latency per word | — | 0.12 ms |

The score is 2.49× the baseline. The evaluator reports a labelled earliness reference of 16.3%; this is not a mathematical upper bound. Latency was measured in the development test environment and will vary by machine.

## Architecture

```mermaid
flowchart TD
    A[Incoming word] --> B[Streaming constraint parser]
    B --> C[Speculative lexical completion]
    C --> D[Counted catalogue retrieval and cache]
    D --> E[Candidate-level boosted-tree forecasts]
    E --> F{Risk-sensitive commitment policy}
    F -->|Wait| A
    F -->|Commit once| G[Early product ID]
    G --> H[Continue parsing corrections]
    B -->|Request ends| I[Final verification]
    H -->|Request ends| I
```

- **Parser:** English/Hinglish aliases, category, colour, brand, size and numerical budgets; corrections replace previous constraints.
- **Speculation:** Unique partial multiword completions are maintained separately from observed filters.
- **Retrieval:** Bounded searches return up to 25 catalogue rows; complete compatible cached results may be narrowed locally. No mandatory brand or budget gate.
- **Forecasting:** Gradient-boosted trees score up to three competing candidates using structural, linguistic and retrieval features. They estimate candidate correctness and expected correct earliness.
- **Decision:** Commit once only when the estimated incremental gain is positive and the confidence threshold is met; otherwise wait. Continue parsing and revalidate the final request.

### Decision objective

For candidate i at time t, the approximate policy evaluates:

```text
Gain(i,t) = 0.6 E[correct × remaining_fraction]
            − risk × (1 − P(correct))
            − wait_weight × 0.6 × estimated_wait_value
```

Fast uses a minimum estimated confidence of 0.85 and zero waiting weight. This is a score-aware approximate stopping rule, not a proof of globally optimal stopping. Candidate scores are estimates, not perfectly calibrated probabilities.

## Reproduce the benchmark

Requires Python 3.9+; inference uses only the standard library. Run from the repository root.

```bash
python evaluate.py --agent agent_final.py --log submission_results.jsonl
```

The selected competition entrypoint is `agent_final.py:Agent`. The official evaluator and catalogue are unchanged. Exported JSON tree weights are included; no training, API keys or GPU are needed to reproduce inference.

## Interactive demonstration

```bash
python demo.py
```

Enter a complete request, then press Enter for each word. Example:

```text
I want Strydo running shoes no actually Pacevo black size 7 please if available
```

The terminal shows observed filters, internal candidate hypotheses, the formal wait/commit decision and counted searches. Diagnostic hypotheses are not shopper-facing commitments. The final product is checked at the end.

## Robustness and operating modes

| Policy | Public score | Final accuracy | Public wrong commits | Synthetic wrong commits (800 requests) |
| --- | ---: | ---: | ---: | ---: |
| Fast (selected) | 49.7 | 100% | 5 | 187 |
| Balanced | 45.6 | 100% | 4 | 31 |
| Consensus | 44.4 | 100% | 2 | 1 |
| Safe | 42.5 | 100% | 0 | 0 |

Alternative evaluation commands:

```bash
python evaluate.py --agent agent_final.py:BalancedAgent
python evaluate.py --agent agent_final.py:ConsensusAgent
python evaluate.py --agent agent_final.py:SafeAgent
```

Five-fold request-group validation of the fitted model weights yielded 48.0 (100% final accuracy, nine wrong commitments). Parser and policy design used public data; this is not independent end-to-end validation. Synthetic sets intentionally stress late corrections and unusual attribute ordering and informed policy selection. They do not represent real customer frequencies. Hidden-test performance is unknown. Zero observed errors is not a universal guarantee.

## Repository guide

| File | Purpose |
| --- | --- |
| `agent_final.py` | Selected entrypoint and alternative policies |
| `agent_v6.py` | Speculation, retrieval and candidate forecasting |
| `agent.py`, `agent_v2.py` | Supporting parser and utilities |
| `v6_model.json`, `v6_aug_model.json` | Exported forecasting models |
| `evaluate.py`, `search.py` | Official evaluator and counted search interface |
| `catalogue.csv`, `dev.jsonl` | Official catalogue and public development set |
| `train_v6.py`, `train_policy.py`, `validate_final.py` | Offline training and validation |
| `demo.py` | Interactive word-stream simulation |
| `results/` | Benchmark logs, comparisons and validation |

Optional offline model training requires NumPy and scikit-learn:

```bash
pip install numpy scikit-learn
python train_v6.py
python train_policy.py
python validate_final.py
```

## Integrity, cost and limitations

Runtime catalogue rows are obtained through counted `tools.search()` calls. Inference does not read labelled development requests, hidden data, request IDs as features or gold earliest labels. Training is offline. The local software inference has no per-call model API charge; compute, hosting and catalogue infrastructure costs remain deployment-dependent.

The current vocabulary is catalogue-specific. Unsupported brands, ambiguous categories and unavailable exact matches can produce fallback recommendations; a production system should ask for clarification or explicitly label alternatives. Fast prioritises public benchmark performance and is vulnerable to unexpected corrections. Consensus and Safe provide risk-sensitive alternatives. This is a research prototype, not a production shopping assistant.

**Evidence:** [`results/dev_summary.txt`](results/dev_summary.txt), [`results/dev_results.jsonl`](results/dev_results.jsonl), [`results/comparison.json`](results/comparison.json), [`results/validation.txt`](results/validation.txt).

The official starter-kit instructions are preserved in [`STARTER_KIT_README.md`](STARTER_KIT_README.md).
