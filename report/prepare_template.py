"""Stage the requested pinned report template in a new external directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

SOURCE = "https://github.com/symbiont64/latex-template.git"
COMMIT = "3e4196c2de67a6d373ec9a70546485ef8df99b52"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    checkout = Path(__file__).resolve().parents[1]
    if output == checkout or output.is_relative_to(checkout):
        parser.error("Choose a build directory outside the repository checkout")
    if output.exists():
        parser.error("Output exists; preserve it and choose a new directory")
    with tempfile.TemporaryDirectory(prefix="glucoenv-template-") as temporary:
        source = Path(temporary) / "upstream"
        subprocess.run(["git", "clone", "--no-checkout", SOURCE, str(source)], check=True)
        subprocess.run(["git", "checkout", "--detach", COMMIT], cwd=source, check=True)
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if actual != COMMIT:
            raise RuntimeError(f"Template commit mismatch: {actual}")
        output.mkdir(parents=True)
        shutil.copy2(source / "symbiont64.sty", output / "symbiont64.sty")
        shutil.copytree(source / "brand", output / "brand")
        shutil.copy2(Path(__file__).with_name("outline.tex"), output / "report.tex")
        (output / "TEMPLATE_PROVENANCE.txt").write_text(
            f"Template: {SOURCE}\nCommit: {COMMIT}\n"
            "Style and brand assets copied unchanged. No upstream license file found at inspected revision.\n"
            "Report body is the GluCoEnv study outline; empirical GPU results remain pending.\n")
    print(f"Staged pinned template and study outline in {output}")


if __name__ == "__main__":
    main()
