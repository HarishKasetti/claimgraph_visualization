# Stage 5 paper-level experiment plan

This plan is fixed before the tuning analysis. SciFact dev is inspected and is not used to tune this experiment. No HealthVer or CovidFact test run is authorized in this phase.

- Primary metric: claim-level macro-F1 across SUPPORT, CONTRADICT and NOT_ENOUGH_INFO; report the treatment of MIXED explicitly.
- Minimum precision target: 0.80 separately for emitted SUPPORT and CONTRADICT verdicts. A class with no predictions has undefined precision and does not meet the target.
- Improvement criteria: a candidate must improve macro-F1 by at least 0.05 over the baseline and the paired claim-level 95% bootstrap confidence interval for the difference must exclude zero, while both class precision targets are met. Otherwise retain the baseline or report no selection. Thresholds and settings are chosen on tuning/validation only.
- Bootstrap: 2,000 paired claim-level resamples with replacement, seed 42; report percentile 95% intervals for reported statistics and comparisons, including coverage and per-label precision where defined.
- Compare two relevant-unit policies: strict minimum three abstract units, and one relevant abstract unit. In both, one paper is sufficient for a benchmark verdict; two or more distinct supporting or opposing papers are reported as corroborated evidence, not required for the verdict. No missing evidence counts as opposition.
- Mixed requires strong support and strong opposition from different papers, each passing a validation-selected threshold. Record insufficient and mixed separately.
- Compare full-abstract paper classifications from the current fine-tuned DeBERTa and eligible MultiVerS checkpoints. Verify separately the code, checkpoint and dataset licences and training provenance. Generalization tests use checkpoints not trained on the corresponding target dataset; target-trained checkpoints are reported separately. CovidFact test reports label accuracy only because it lacks NEI.
- Report which components each evaluation exercises: retrieval, relevance gate, paper classifier and claim aggregation. Label supplied-evidence results separately from full-corpus retrieval.
- Stop before external test sets, freezing for external evaluation, and leaderboard submissions; await user review.
