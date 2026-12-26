"""Recompute the paper in a fresh directory, without using a training or test simulator."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from .design import PAPER


def reproduce(output, *, pdf=False):
    from .search import audit
    print('Study II development replay', audit())
    target = Path(output).resolve()
    if target.is_relative_to(PAPER):
        raise ValueError('Build outside the reference tree')
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Analysis checks require Python assertions')
    # Start without any generated tables, figures, checks or settings. A stale file
    # cannot make a missing analysis step look successful.
    generated = ('analysis/checks', 'tables', 'figures', 'settings')
    ignore = shutil.ignore_patterns('__pycache__', 'checks', 'tables', 'figures', 'settings',
                                    'main.pdf', '*.log', '*.aux', '*.out', 'SHA256SUMS')
    shutil.copytree(PAPER, target, ignore=ignore)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    log = ''
    for name in ('verify', 'crosscheck', 'tables', 'figures'):
        result = subprocess.run([sys.executable, '-B', f'analysis/{name}.py'], check=True,
                                cwd=target, env=env, stdout=subprocess.PIPE, text=True)
        print(result.stdout, end='')
        log += result.stdout
    (target / 'analysis/checks/verification.txt').write_text(log)
    for folder in generated:
        reference = {p.name: p.read_bytes() for p in (PAPER / folder).iterdir() if p.is_file()}
        rebuilt = {p.name: p.read_bytes() for p in (target / folder).iterdir() if p.is_file()}
        if reference != rebuilt:
            failed = sorted(k for k in reference.keys() | rebuilt.keys() if reference.get(k) != rebuilt.get(k))
            raise ValueError(f'Regenerated {folder} differ from the release in {failed}. Check library versions.')
        print(f'{len(rebuilt)} files match in {folder}')
    if pdf:
        for i in range(3):
            with (target / f'xelatex-{i}.log').open('w') as log_file:
                subprocess.run(['xelatex', '-no-shell-escape', '-halt-on-error', '-interaction=nonstopmode',
                                'main.tex'], cwd=target, stdout=log_file, check=True)
        print(target / 'main.pdf')
