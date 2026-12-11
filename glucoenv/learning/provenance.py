"""Location-independent source and continuation identities."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import subprocess


def source_identity(root=None):
    package = Path(__file__).resolve().parents[1]
    checkout = Path(root).resolve() if root is not None else package.parent
    simulator = hashlib.sha256()
    pipeline = hashlib.sha256()
    for path in sorted(package.rglob('*')):
        if path.is_file() and path.suffix in ('.py', '.yaml', '.csv'):
            label = ('glucoenv/' + path.relative_to(package).as_posix()).encode()
            content = path.read_bytes()
            simulator.update(label + b'\0' + content)
            pipeline.update(label + b'\0' + content)
    scripts = checkout / 'experiments'
    if scripts.is_dir() and (checkout / 'pyproject.toml').exists():
        for path in sorted(scripts.glob('*.py')):
            pipeline.update(('experiments/' + path.name).encode() + b'\0' + path.read_bytes())

    def git(*arguments):
        result = subprocess.run(['git', '-C', str(checkout), *arguments], capture_output=True, check=False)
        return result.stdout.decode().strip() if result.returncode == 0 else None

    return dict(schema_version=1, simulator_code_parameters_sha256=simulator.hexdigest(),
                learning_pipeline_sha256=pipeline.hexdigest(), git_commit=git('rev-parse', 'HEAD'),
                git_branch=git('branch', '--show-current'), dirty=bool(git('status', '--porcelain')),
                package_version=metadata.version('glucoenv'))


def continuation_identity(identity):
    """Metadata-only Git commits do not alter numerical continuation identity."""
    return {key: identity[key] for key in ('schema_version', 'simulator_code_parameters_sha256',
                                          'learning_pipeline_sha256')}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
