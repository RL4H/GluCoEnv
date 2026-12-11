# Technical report preparation

The report is the last study step. `outline.tex` is a study outline with explicit pending-results text, not an empirical report. Complete correctness, cloud GPU scaling and RL learning-quality experiments before replacing those placeholders.

The requested template was inspected at `symbiont64/latex-template` commit `3e4196c2de67a6d373ec9a70546485ef8df99b52`. Keep attribution to the upstream template and its authors. No license file was present at that inspected revision; preserve its provenance and resolve redistribution terms before publishing a bundled template.

Prepare an external build directory without a nested Git checkout:

```sh
python report/prepare_template.py --output /tmp/glucoenv-report
cd /tmp/glucoenv-report
latexmk -xelatex -outdir=build report.tex
```

The helper fetches the pinned Git commit over verified HTTPS, confirms the resolved SHA, copies only the original style/brand assets plus this project's outline, and refuses to overwrite an existing directory. It does not publish anything. This staging step passed in the development environment. XeLaTeX and latexmk binaries are present, but compilation failed because TeX Gyre Termes is missing (also check Heros and Termes Math before retrying). A writable font cache alone did not resolve it. Install the upstream template's font prerequisites before compiling; the Python simulator setup does not supply them. The outline has not produced a validated PDF.

Every final numerical table/figure should name its input result files, Git/source archive hashes, generation command and statistical unit. Preserve failed validation records. Archive cloud driver/runtime versions, exact GPU/host allocation and supplied hourly rates. Use vector PDF plots with readable labels, markers/dashes and captioned uncertainty. A draft CPU result may be labeled as such, but must not be presented as a completed GPU experiment.

The user supplied the actual Isaac Gym PDF, arXiv:2108.10470v2, 25 August 2021. Sections 2, 4–6 and Appendices A.2–A.4 have now been reviewed directly. The PDF SHA256 is `a2aa99541e7e9fc60daef471eaecf1bf1331485814f17da9fd5643804e475daa`. [The study protocol](../docs/isaac-gym-study.md) maps its pages/figures to GluCoEnv experiments and specifies the raw data for every proposed report figure. Earlier proxy access failures do not prevent using the attachment, so applying the optional saved network draft is no longer required for this review.

Use five training seeds with mean ± standard deviation, paired wall-time/sample-efficiency curves, explicit parallelism/rollout-batch controls and held-out physiological metrics. Feedforward/windowed-LSTM PPO is an architecture comparison; SAC/TD3 are implemented off-policy alternatives with actual CPU training/evaluation/continuation proof. The short legacy PPO timing CLI does not supply this learning-quality dataset. Check the [research trainer](../docs/learning-pipelines.md), [admission executor](../docs/learning-executor.md) and [readiness contract](../docs/rl-study-readiness.md): actual CUDA qualification and the planned research trials remain unrun. GPU-hour caps are allocation ceilings; prices and completion forecasts require a real quote and measured rates.
