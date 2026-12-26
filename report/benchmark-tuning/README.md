# GluCoEnv benchmarking and tuning study

See **BUILD.md** to typeset the paper. The original draft, its associated data and the training archives remain separate. This edition reports a benchmark of established learning methods and a PPO tuning study, with replication results for the same class of methods. It uses existing training runs. No settings were chosen using the fresh test results for this paper.

## Paper and comparison map

| Pages | Evidence |
| --- | --- |
| 1–3 | The six absolute results in Figure 1, motivation, prior work and a cited catalogue of 14 methods or adaptations. |
| 4–6 | The simulator, action mapping, reward and evaluation protocol. Fresh tests after 819,200 and 8,192,000 decisions. |
| 7–8 | PPO update and six-field comparison in Table 4. Search and advancement decisions. |
| 9–12 | Two-day and seven-day outcomes over five and ten fresh training seeds, safety checks, exploratory subject and meal results, clipping and epoch comparisons, and learning curves. |
| 13–15 | Interpretation, limitations, future work and bibliography. |
| 16–23 | Draw assignments, implementation, full-precision hyperparameters in Table 13, wider screens and additional PPO controls. |
| 24–28 | Absolute results with variability, paired comparisons, costs and research configurations. |

The ten-seed study is a retrospective subset of the original larger evaluation. The criterion for retaining final rows was the use of standard PPO, SPO, SAC or TD3 objectives. All seven configurations of PPO and SPO across the two cohorts and all four SAC and TD3 controls are included. The reported ranking applies to this set. The 132 development fits used for additional comparisons include other PPO settings. The replication estimates retain all ten training seeds per included setting. The studies use separate draws with the same virtual subjects. Never pool the training records across studies or treat repeated subject-days as independent fits.

## Exact settings

| Display name | Cohort | Source identifier | File under settings/ |
| --- | --- | --- | --- |
| Baseline PPO | Adults | ppo-feedforward | adult-baseline-ppo.json |
| Tuned PPO | Adults | ppo-c-15 | adult-tuned-ppo.json |
| Baseline PPO | Adolescents | ppo-feedforward | adolescent-baseline-ppo.json |
| PPO (search) | Adolescents | ppo-refine-01 | adolescent-search-ppo.json |

Names in the paper are descriptive. Identifiers in the extracts match the original records. **spo-3** is the Study II penalty width of 0.3. Study III uses **spo-parent** on adult Tuned PPO and adolescent baseline PPO settings, and **spo-refine** on the adolescent search settings. The main SPO rows use the selected settings in their own cohort. The second adolescent SPO row is explicitly labeled SPO (baseline).

The settings files contain the initial training specification, optimizer parameters, final-checkpoint rule, cohort and actual replication seeds. They are structured research records. To reconstruct a policy use the matching simulator and learner revision, a training seed from the list, and the study's scenario and evaluation assignments. The files do not contain trained weights or substitute for the archived study runners. In the underlying trainer schema, some common fields apply only to replay algorithms.

## Reproduce and verify results

Use Python 3.10 with assertions enabled. From this directory run the following commands.

~~~sh
python -m pip install -r requirements.txt
python -B analysis/verify.py
python -B analysis/crosscheck.py
python -B analysis/tables.py
python -B analysis/figures.py
~~~

The scripts are deterministic under the checked environment. They write the derived CSVs, settings files, 17 LaTeX tables and five vector figures. Additional explanatory tables are typeset directly in sections/. Recompile main.tex after changing an exhibit. The console log from the release is **analysis/checks/verification.txt**. To repeat the export from the original research archive, set GLUCO_ARCHIVE and use **analysis/collect.py**. That step is optional and requires the original study directories.

| Resource under analysis/ | Purpose |
| --- | --- |
| data/I-* | Short and long comparisons, checkpoint and stress results, fixed-policy evaluations, protocols and 119 original summary rows. The 355 score rows include repeated evaluations of some policies. |
| data/II-* | All 108 cohort and setting combinations, 302 fits, 100 test and stress outcomes, timing, costs, selection and paired results. |
| data/III-* | In-scope configuration records, 242 training runs, 220 test and stress evaluations, independent draw-level reconstruction, tracking curves, factorial tests and timing. The lock extract retains the original timestamp and digest and the included identifiers. |
| data/source-hashes.json | SHA-256 digests of the 359 archived inputs used in the export. The inputs themselves remain in the original experiment directories. |
| checks/overview.csv | Unrounded values for the opening chart and the original method identifiers. |
| checks/effects.csv | Paired changes, uncertainty, joint wins, failed exposure checks and leave-one-seed-out ranges for two named references per cohort. |
| checks/patient-*.csv, checks/scenario-*.csv | Individual and meal-specific results in the final two-day test, by training seed and averaged over seeds. These are descriptive post hoc analyses. |
| checks/fresh-models.csv | All 110 replication fits with code revisions and the hashes of the exported actor and training checkpoint. |

In Studies II and III, dev and confirm identify development and fresh-training validation scores. Only test and stress are fresh endpoint evaluations. Allocated device seconds charge only the relevant share of a joint workload. The elapsed process times of simultaneously trained policies overlap. The records measure simulated glucose outcomes, with no human participants or clinical validation.

## Code and provenance

The [experiment guide](../../research/benchmark/README.md) maps the 14 methods to code, documents the frozen roster and explains how to run training, tests and stress evaluations. The default analysis reads only the checked-in numerical inputs. From the repository root the command below reconstructs the Study II search from development scores, checks the generated outputs against their reference files and builds the manuscript in a fresh directory.

~~~sh
python -m research.benchmark paper --output results/paper --pdf
~~~

The original releases remain separate. Appendix G identifies the revisions used to collect the data. The portable runner in this branch replays the published settings, including the in-scope subset of Study III. Absolute timings reflect the historical hardware and concurrent scheduling.

### Optional export from the original archives

Only maintainers with the original directory tree need **analysis/collect.py**. It extracts the historical CSVs, settings and hashes. Set the environment variable **GLUCO_ARCHIVE** to the directory containing the releases below and run the script from a disposable copy of the paper. It replaces that copy's data files. The paper and training commands require no archive environment variable.

| Study | Release directory | Starting points |
| --- | --- | --- |
| I | glucose-rl-campaign-20261217/reports/final-01 | research-report.md, EXPERIMENT-HANDOFF.md, research-branch.bundle |
| II | glucose-rl-tuning-20261218/reports/final-01 | ppo-recipes.md, EXPERIMENT-HANDOFF.md, reuse/model-index.csv, reuse/fits/, research-branch.bundle |
| III | glucose-rl-methods-20261219/reports/final-01 | reuse/jobs.csv, reuse/settings.json, selection-lock.json, metrics/, source/ |

Study I also uses directories with suffixes -depth, -depth-stress, -checkpoint-replication, -attenuation, -cost-rerank and -online-cost. The archival scripts and snapshots used at the time remain with those releases. Full simulator traces and original model weights are not included here.
