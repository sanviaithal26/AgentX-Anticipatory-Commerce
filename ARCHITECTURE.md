# Architecture note — AgentX

**Input:** one word at a time. **Output:** observed filters, estimated confidence, optional irreversible early commitment, and verified final product ID.

`Word stream -> explicit parser -> speculative lexical completion -> counted candidate retrieval/cache -> per-candidate boosted-tree forecasting -> risk-sensitive stopping -> final verification`

The parser separates explicit constraints from speculative lexical hypotheses. Retrieval begins once at least two identity fields and three total fields are known or hypothesised. A search returns at most 25 rows; complete cached subsets can be narrowed without another call. Incomplete or incompatible results require counted searches. The predictor considers up to three returned candidates and extracts structural features: candidate count, relative price, available attributes, corrections, unfinished phrases, budget cues, stage and punctuation. It estimates `P(correct)`, `E[correct * remaining fraction]` and approximate future reward. No product identifiers, request identifiers, labels or unseen words are model inputs. A constrained probability mass is shared among the candidate set, leaving residual uncertainty.

For each candidate the policy compares expected incremental reward with an estimated value of waiting. The default fast configuration commits only for positive estimated immediate gain and confidence >= 0.85; a second model trained on augmented corrections is available in consensus mode. Completion cues and incomplete corrections can block a commitment. Every mode continues parsing and revalidates on completion. Runtime has no labelled-data access or uncounted catalogue lookup.

**Evaluation:** Public dev 49.7/100, 100% final accuracy, 19.3% earliness, five wrong commits; five-fold grouped model validation 48.0. Safe configuration 42.5 public score, zero wrong commits on tested sets. Synthetic stress results expose substantial risk for aggressive early commitment; uncertainty is not eliminated by the model. No hidden evaluation is available. For actual numbers by policy see results/comparison.json.
