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

Before the final report, retrieve and read the actual Isaac Gym paper (arXiv:2108.10470); the current environment's egress proxy denied CONNECT to its PDF/abstract domains with HTTP403. This does not establish an origin-server refusal. The design discussion in `docs/performance.md` identifies inspiration supplied by the user without inventing paper-specific findings.

The environment draft now adds `arxiv.org` and `export.arxiv.org`. Review and save it in environment settings, then publish the environment. This draft save has not applied the network change, so the paper remains unread until retrieval is retried successfully after the runtime update.
