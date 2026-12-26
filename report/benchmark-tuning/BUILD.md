# Benchmarking and tuning reinforcement learning algorithms for simulated glucose control

This is version 2.0 of the anonymous manuscript. The main file is **main.tex**. The author field is in its reporttitle command. Select XeLaTeX in Overleaf, or run these commands from this directory.

~~~sh
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
~~~

The printed release uses TeX Live 2026 with TeX Gyre Termes, Heros and Termes Math. The supplied symbiont64 style and wordmark are unmodified. The style selects Times New Roman if available, which may change line and page breaks. The bibliography and links are in **sections/references.tex**. All generated tables and vector plots are prebuilt. Typesetting needs no BibTeX, Python, network connection or GPU.

**settings/** contains the exact four PPO configurations. These are configuration records for simulation research. The recommended adult reference is **adult-tuned-ppo.json**. For adolescents the original PPO reference is **adolescent-baseline-ppo.json**. The paper defines the complete follow-up comparisons in Tables 6 and 7. The analysis edition of the source archive includes numerical inputs, checks, scripts and a separate README.

## Regenerate the analysis without PyTorch

Use Python 3.10 with assertions enabled. The checked-in data are sufficient. Run these commands in a separate copy of this directory if you wish to keep the reference files untouched.

~~~sh
python -m pip install -r requirements.txt
python -B analysis/verify.py
python -B analysis/crosscheck.py
python -B analysis/tables.py
python -B analysis/figures.py
~~~

The full verification command, including the independent search reconstruction and byte comparisons, is documented in [the experiment guide](../../research/benchmark/README.md).
