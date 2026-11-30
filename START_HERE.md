# AgentX final — catalogue-constrained speculative inference

## Run now (Windows PowerShell, Python 3.9+)
Extract the ZIP into its own folder and open that folder in VS Code. Runtime requires no pip installs, GPU, or paid API.

```powershell
python evaluate.py --agent agent_final.py --log submission_results.jsonl
```

`agent_final.py:Agent` is the highest-scoring configuration tested on the official public set (49.7). Its risk of premature commitment rises sharply under distribution shift. The following alternatives use the same parser, retrieval and forecasting architecture, with different risk policies:

```powershell
python evaluate.py --agent agent_final.py:ConsensusAgent --log consensus_results.jsonl
python evaluate.py --agent agent_final.py:SafeAgent --log safe_results.jsonl
python evaluate.py --agent agent_final.py:BalancedAgent --log balanced_results.jsonl
```

Select one entrypoint **before** hidden evaluation; do not select a different configuration based on hidden results. If using the fast entrypoint, disclose the stress-test weakness. If minimising wrong commitments is the priority, the consensus or safe policy is preferable. The safe policy has zero wrong commitments on our evaluated sets, not a universal guarantee.

## What is new

* Streaming explicit-constraint parser, with English/Hinglish aliases, numerical prices, corrections and size variants.
* Unique multiword lexical continuation hypotheses (e.g., `running` can predict `running shoes`) kept separate from observed filters.
* Adaptive candidate retrieval with a bounded 25-row search and reuse only of complete counted results; no mandatory brand or budget gate. Candidate-specific prediction even with two or three matching rows.
* Gradient-boosted models estimate candidate correctness, expected correct earliness and an approximate continuation value. These are estimates, not perfectly calibrated probabilities. Missing posterior mass represents candidates or future revisions outside the retrieved set. Commit is irreversible for scoring, so the agent makes at most one early commitment and verifies the full request at finish.
* Score-aware decision: estimated incremental gain `0.6 * E[correct * remaining_share] - risk * (1 - P(correct)) - wait_weight * 0.6 * estimated_wait_value`. Default fast policy uses wait_weight=0; more cautious alternatives incorporate waiting or two model distributions. A separate cross-fitted waiting-value experiment was tested but did not improve the public score; it is not the default.
* Only `tools.search()` obtains runtime catalogue rows. Training scripts are offline; runtime uses exported JSON tree weights, never `dev.jsonl`, synthetic requests, the target, request ID, or gold earliest label.

## Evidence
See `results/dev_summary.txt`, `results/dev_results.jsonl`, `results/comparison.json`, and `results/validation.txt`. The 49.7 is in-sample development performance. Five-fold request-group validation of fitted model weights scores 48.0, with 100% final accuracy and 9 wrong commitments; the parser, feature family and settings were developed on this public dataset, so this is not a fully independent evaluation. The synthetic sets are intentionally difficult and used for policy selection. Their correction rates and wording are not estimates of actual customer behaviour. No access to hidden data. Default fast mode should not be described as zero-error or production-ready.

## Training (optional; not required for running)
`pip install numpy scikit-learn` then `python train_v6.py`. This refits two models and prints offline policy comparisons before search costs. `python train_policy.py` fits the optional continuation experiment. `python validate_final.py` reruns cross-validation and all policy comparisons. The official evaluation files are unmodified. The exported model files are included.

## Demo
`python demo.py` or `python demo.py --mode SafeAgent`. Type a complete sentence, then press Enter repeatedly to simulate streaming input. The diagnostic candidates are for the judges only; they are not displayed as shopper-facing product recommendations before formal commitment. Final verification occurs at the end. Run it with your own fresh examples.

## Submission checklist
- Upload this source code to the team's repository, include the selected class and exact run command in the repo README.
- Include the selected class's official evaluator output and per-request log.
- Add the abstract (see `ABSTRACT_DRAFT.md`, adapt mode and result claims if changing entrypoint), architecture note, and recorded 3-minute demo video to the submission folder.
- The repository upload, final document formatting, demo recording, and submission itself still need to be performed by the team.
