"""Summarize retained, matched CPU patient-throughput results without rerunning them.

Example::

    python -m benchmarks.summarize --input-glob 'benchmarks/results/cpu/robust-*.json' \
        --output-dir benchmarks/results/cpu/summary

The error bars show observed min/max chunk throughput, not confidence intervals.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
from pathlib import Path
import statistics


BACKENDS = ("glucoenv", "legacy", "simglucose")
MATCH_FIELDS = (
    "mode", "patient", "n_envs", "steps", "warmup", "repetitions", "solver",
    "substeps", "dtype", "device", "threads", "seed", "compile",
)
LABELS = {"glucoenv": "Batched GluCoEnv", "legacy": "Legacy GluCoEnv",
          "simglucose": "Native Simglucose (sequential)"}


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


def read_result(path):
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1 or data.get("status") != "passed":
        raise ValueError(f"{path}: requires a passed schema_version=1 result")
    cfg = data["config"]
    backend = cfg["backend"]
    if backend not in BACKENDS:
        raise ValueError(f"{path}: unsupported backend {backend}")
    if cfg["mode"] != "patient" or cfg["device"] != "cpu":
        raise ValueError(f"{path}: only CPU patient mode is supported")
    if cfg["dtype"] != "float64" or data.get("effective_dtype") != cfg["dtype"]:
        raise ValueError(f"{path}: requested/effective precision must both be float64")
    if cfg["solver"] != "dopri5" or cfg["compile"] is not False:
        raise ValueError(f"{path}: requires uncompiled adaptive dopri5")
    notes = " ".join(data.get("notes", [])).lower()
    if "no meals" not in notes or "basal insulin u2ss*bw/6000" not in notes:
        raise ValueError(f"{path}: cannot verify the no-meal basal-insulin protocol")
    if data.get("minutes_per_transition") != 1:
        raise ValueError(f"{path}: requires one-minute patient transitions")
    if data.get("repetition_state") != "continuing trajectory; no reset between timed repetitions":
        raise ValueError(f"{path}: repetition trajectory semantics do not match")
    metadata = data["metadata"]
    if backend == "legacy" and (metadata.get("legacy_source_matches_ref") is False
                                or metadata.get("source_commit") != cfg["legacy_ref"]):
        raise ValueError(f"{path}: legacy source identity does not match its requested ref")
    source_hash = metadata.get("python_source_sha256", "")
    if len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError(f"{path}: missing valid simulator source hash")
    samples = data["samples"]
    if len(samples) != cfg["repetitions"] or not samples:
        raise ValueError(f"{path}: missing timed repetitions")
    for index, sample in enumerate(samples):
        if sample["repetition"] != index or sample["transitions"] != cfg["steps"] * cfg["n_envs"]:
            raise ValueError(f"{path}: repetition or transition count mismatch")
        positive(sample["seconds"], f"{path}: seconds")
        positive(sample["simulated_patient_minutes_per_second"], f"{path}: throughput")
    rates = [s["simulated_patient_minutes_per_second"] for s in samples]
    median_rate = data["summary"]["median_transitions_per_second"]
    if not math.isclose(median_rate, statistics.median(rates), rel_tol=1e-10):
        raise ValueError(f"{path}: recorded median disagrees with samples")
    row = {
        "backend": backend, "n_envs": cfg["n_envs"], "repetitions": len(samples),
        "median_patient_minutes_per_second": median_rate,
        "min_patient_minutes_per_second": min(rates),
        "max_patient_minutes_per_second": max(rates),
        "median_seconds": positive(data["summary"]["median_seconds"], "median_seconds"),
        "min_seconds": min(s["seconds"] for s in samples),
        "max_seconds": max(s["seconds"] for s in samples),
        "effective_dtype": data["effective_dtype"],
        "python_source_sha256": source_hash,
        "source_commit": metadata.get("source_commit"),
        "source_file": str(path),
        "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return data, row


def summarize(paths):
    groups, hashes, rows = {}, {}, []
    verified_legacy = set()
    for path in paths:
        data, row = read_result(path)
        cfg, backend = data["config"], row["backend"]
        key = cfg["n_envs"]
        group = groups.setdefault(key, {})
        if backend in group:
            raise ValueError(f"duplicate {backend} result for n_envs={key}")
        group[backend] = (data, row)
        if backend == "legacy" and data["metadata"].get("legacy_source_matches_ref") is True:
            verified_legacy.add((row["source_commit"], row["python_source_sha256"]))
        hashes.setdefault(backend, set()).add(row["python_source_sha256"])
        rows.append(row)
    speedups = []
    for count, group in sorted(groups.items()):
        if set(group) != set(BACKENDS):
            raise ValueError(f"n_envs={count}: requires all three backends")
        base_data = group["glucoenv"][0]
        legacy = group["legacy"][1]
        if (legacy["source_commit"], legacy["python_source_sha256"]) not in verified_legacy:
            raise ValueError(f"n_envs={count}: legacy source hash has no verified-ref witness in the inputs")
        for backend in BACKENDS:
            data = group[backend][0]
            for field in MATCH_FIELDS:
                if data["config"][field] != base_data["config"][field]:
                    raise ValueError(f"n_envs={count}: unmatched {field} for {backend}")
            if data["metadata"]["platform"] != base_data["metadata"]["platform"]:
                raise ValueError(f"n_envs={count}: unmatched host platform")
        optimized = group["glucoenv"][1]["median_patient_minutes_per_second"]
        for baseline in ("legacy", "simglucose"):
            row = group[baseline][1]
            speedups.append({"n_envs": count, "optimized_backend": "glucoenv", "baseline": baseline,
                             "ratio_of_median_throughputs": optimized / row["median_patient_minutes_per_second"],
                             "comparison": "matched no-meal basal patient workload; native solver tolerances differ"})
    warnings = [f"{backend}: multiple simulator source hashes across patient counts; preliminary scaling only"
                for backend, values in hashes.items() if len(values) > 1]
    rows.sort(key=lambda r: (r["n_envs"], BACKENDS.index(r["backend"])))
    return rows, speedups, warnings


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 5.3), layout="constrained")
    for backend, marker in zip(BACKENDS, ("o", "s", "^")):
        values = [r for r in rows if r["backend"] == backend]
        x = [r["n_envs"] for r in values]
        y = [r["median_patient_minutes_per_second"] for r in values]
        lower = [r["median_patient_minutes_per_second"] - r["min_patient_minutes_per_second"] for r in values]
        upper = [r["max_patient_minutes_per_second"] - r["median_patient_minutes_per_second"] for r in values]
        ax.errorbar(x, y, yerr=[lower, upper], marker=marker, capsize=4, label=LABELS[backend])
    counts = sorted({r["n_envs"] for r in rows})
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(n) for n in counts])
    ax.set_yscale("log")
    ax.set_xlabel("Parallel patients (one thread / sequential native baseline)")
    ax.set_ylabel("Simulated patient-minutes per wall second")
    ax.set_title("Preliminary CPU patient throughput\nAdaptive integration, effective float64")
    ax.grid(True, which="both", alpha=.2)
    ax.legend(loc="upper left")
    fig.get_layout_engine().set(rect=(0, .12, 1, .88))
    repetitions = sorted({r["repetitions"] for r in rows})
    chunks = f"{repetitions[0]} continuing-trajectory chunks per point" if len(repetitions) == 1 else "Continuing-trajectory chunks"
    fig.text(.5, .02, "Median and observed min–max; ranges are not confidence intervals.\n"
             f"{chunks} on a shared host; source hashes retained.",
             ha="center", va="bottom", fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"cpu-scaling.{extension}", dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", required=True,
                        help="quoted glob of retained throughput JSONs; may be repeated")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = sorted({Path(path) for pattern in args.input_glob for path in glob.glob(pattern)})
    if not paths:
        parser.error("input globs did not match any files")
    rows, speedups, warnings = summarize(paths)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "throughput.csv", rows)
    write_csv(args.output_dir / "matched-speedups.csv", speedups)
    result = {"schema_version": 1, "status": "passed", "scope": "CPU no-meal basal patient dynamics",
              "statistic": "ratio of recorded median throughputs; no retiming or confidence intervals",
              "warnings": warnings, "throughput": rows, "matched_speedups": speedups}
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(rows, args.output_dir)
    print(json.dumps({"status": "passed", "inputs": len(paths), "output_dir": str(args.output_dir),
                      "warnings": warnings}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
