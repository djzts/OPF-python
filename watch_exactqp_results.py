# HANDOVER-NOTE: Run-management utility checking experiment status, resource use, or concurrency limits.
# Reading entry points: validate_final, main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Watch the authorized Slurm pipeline, collect final files, and verify artifacts.

This is a current-experiment supervisor, not a recurring automation. It never
submits/retries jobs or changes scientific settings. Failed jobs stop the
supervisor with a durable failure report.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from ablation_experiment import ROOT, OUT, sha, write_json
from collect_exactqp_results import REMOTE

JOBS = "441417,441418,441431,441426,441427"


def validate_final():
    paths = list((OUT / "runs").glob("*bus/*/init_*/result.json"))
    assert len(paths) == 200, len(paths)
    for path in paths:
        row = json.loads(path.read_text())
        history = json.loads(path.with_name("history.json").read_text())
        assert sha(path.with_name("history.json")) == row["history_sha256"]
        assert row["polish_rounds"] == 30
        assert sum(r["stage"] == "polish" for r in history) == 30
        assert row["best_r2"] <= row["final_r2"]
        assert np.isfinite(row["final_r2"]) and np.isfinite(row["final_objective"])
        if row["proposal"] != "sb": assert row["max_kkt"] <= 1e-7
        calls = 0 if row["refine"] == "off" else 1
        assert all(r["tnc_calls"] == calls for r in history)
        if calls == 0: assert all(r["tnc_nfev"] == 0 for r in history)
    for path in (OUT / "reference").glob("*bus.json"):
        ref = json.loads(path.read_text())
        assert ref["validated"] and ref["r2"] < 1e-8
    import fitz
    report = sorted((OUT / "reports").iterdir())[-1]
    pdf = report / "14bus_convergence.pdf"
    document = fitz.open(pdf)
    assert len(document) == 1
    text = document[0].get_text()
    assert "pending" not in text.lower()
    assert "snapped" in text and "exact" in text
    assert 500 < document[0].rect.width < 550
    document[0].get_pixmap(matrix=fitz.Matrix(2, 2)).save(str(report / "pdf_render_verified.png"))
    write_json(OUT / "FINAL_VALIDATION.json", dict(completed_runs=200, histories_hash_checked=True,
        polish_rounds_checked=True, tnc_switch_checked=True, kkt_gate_checked=True,
        reference_feasibility_checked=True, pdf_pages=1, pdf_render=str(report.relative_to(OUT) / "pdf_render_verified.png"),
        checked_utc=datetime.now(timezone.utc).isoformat()), exclusive=True)


def main():
    log = OUT / "deployment" / "supervisor"
    log.mkdir(parents=True, exist_ok=True)
    n = 0
    while (log / f"start_{n}.json").exists(): n += 1
    write_json(log / f"start_{n}.json", dict(jobs=JOBS, pid=__import__("os").getpid(), remote=REMOTE), exclusive=True)
    previous = None
    for iteration in range(60*24*30):
        marker = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "bnl-ic2",
                                 "test", "-f", REMOTE + "/results/ablation_exactqp/MATRIX_COMPLETE.json"],
                                capture_output=True, timeout=40)
        if marker.returncode == 0:
            subprocess.run([sys.executable, str(ROOT / "collect_exactqp_results.py")], check=True, cwd=ROOT)
            validate_final()
            print("A100 matrix complete, collected and artifact-verified", flush=True)
            return 0
        status = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "bnl-ic2",
                "sacct", "-j", JOBS, "--format=JobID,State,ExitCode", "-n", "-P"],
                capture_output=True, text=True, timeout=40)
        output = status.stdout
        if output != previous:
            write_json(log / f"status_{n}_{iteration}.json", dict(utc=datetime.now(timezone.utc).isoformat(),
                       scheduler=output, ssh_returncode=status.returncode), exclusive=True)
            previous = output
            print(output, flush=True)
        # A checkpoint requeue legitimately cancels an old .batch/.extern
        # step. Judge current job/array-task states, not retired job steps.
        bad = [line for line in output.splitlines()
               if "." not in line.split("|", 1)[0] and any(s in line for s in
               ("FAILED", "CANCELLED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL"))]
        if bad:
            write_json(log / f"failure_{n}.json", dict(scheduler_failures=bad, retry_submitted=False), exclusive=True)
            raise RuntimeError("Slurm pipeline failed; see supervisor failure JSON. No retry submitted.")
        # Fixed bound on unattended monitoring; scientific runtime rules are unchanged.
        time.sleep(60)
    raise TimeoutError("Supervisor 30-day bound reached; jobs were not killed")


if __name__ == "__main__": raise SystemExit(main())
