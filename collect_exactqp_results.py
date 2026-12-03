# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# Reading entry points: main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Collect an immutable A100 snapshot without replacing any local result file."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
import tarfile
from ablation_experiment import ROOT, OUT

REMOTE = "/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Collect a versioned snapshot, not final results")
    args = parser.parse_args()
    if not args.partial:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "bnl-ic2", "test", "-f",
                        REMOTE + "/results/ablation_exactqp/MATRIX_COMPLETE.json"], check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = OUT / "deployment" / "collections"
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / f"a100_{stamp}.tar.gz"
    with archive.open("xb") as stream:
        tar_options = ["--ignore-failed-read", "--warning=no-file-changed"] if args.partial else []
        subprocess.run(["ssh", "-o", "BatchMode=yes", "bnl-ic2", "tar", *tar_options, "-czf", "-", "-C", REMOTE,
                        "results/ablation_exactqp", "cluster_logs"], stdout=stream, check=True)
    target_root = OUT / "cluster_snapshots" / stamp if args.partial else ROOT
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                if member.isdir(): continue
                raise ValueError(f"Refusing special archive entry: {member.name}")
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(member.name)
            if relative.parts[0] != "cluster_logs" and relative.parts[:2] != ("results", "ablation_exactqp"):
                raise ValueError(f"Unexpected archive prefix: {member.name}")
            if relative.parts[0] == "cluster_logs" and not args.partial:
                destination = OUT / "deployment" / relative
            else:
                destination = target_root / relative
            destination = destination.resolve()
            if not destination.is_relative_to(target_root.resolve()) and not destination.is_relative_to(OUT.resolve()):
                raise ValueError(f"Archive path outside result workspace: {destination}")
            data = tar.extractfile(member).read()
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).digest() == hashlib.sha256(data).digest():
                    continue
                raise FileExistsError(f"Preserving different existing result: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream: stream.write(data)
    print(target_root)
    if not args.partial:
        summary = OUT / "SUMMARY.md"
        comparison = OUT / "reference" / "STORED_COMPARISON.md"
        marker = "## Additional stored references from the IBM repository"
        if comparison.exists() and marker not in summary.read_text(encoding="utf-8"):
            original = summary.read_bytes()
            preserved = OUT / "deployment" / "SUMMARY_before_stored_addendum.md"
            with preserved.open("xb") as stream: stream.write(original)
            with summary.open("a", encoding="utf-8") as stream:
                stream.write("\n" + marker + "\n\n" + comparison.read_text(encoding="utf-8"))


if __name__ == "__main__": main()
