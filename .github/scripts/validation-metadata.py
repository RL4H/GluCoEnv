"""Record identities needed to audit CI science without dumping environment values."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.reference import reference_identity


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The fixture and input-data identities are independent of current GluCoEnv
    # implementation source, so code changes cannot silently refresh expectations.
    inputs = [Path("glucoenv/env/params/vpatient_params.csv"),
              Path(".github/requirements-runtime.lock"),
              Path("benchmarks/requirements-reference.lock")]
    inputs += sorted(Path("tests/fixtures").glob("*"))
    result = {
        "schema_version": 1,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchdiffeq", "numpy", "scipy", "pytest", "torchcubicspline")},
        "native_reference": reference_identity(args.reference_python),
        "input_sha256": {str(path): sha(path) for path in inputs if path.is_file()},
        "engineering_gates": {"bg_max_abs_mg_dl": 0.5, "state_normalized_max": 0.002},
        "scope": "Deterministic patient dynamics; not clinical or full stochastic-environment validation",
    }
    import torch
    result["cuda"] = {"available": torch.cuda.is_available(), "torch_cuda_version": torch.version.cuda,
                      "devices": [{"name": torch.cuda.get_device_name(index),
                                   "capability": torch.cuda.get_device_capability(index)}
                                  for index in range(torch.cuda.device_count())]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
