# HANDOVER-NOTE: Run-management utility checking experiment status, resource use, or concurrency limits.
# Reading entry points: write, command, jobs, checkpoint_snapshot, main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""One-shot user-requested concurrency reduction, preserving accepted checkpoints."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "ablation_exactqp"


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def command(args):
    result = subprocess.run(args, text=True, capture_output=True, timeout=40)
    return dict(command=args, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)


def jobs(array, states="RUNNING"):
    result = command(["squeue", "-h", "-r", "-t", states, "-j", str(array), "-o", "%i"])
    if result["returncode"] and "Invalid job id" not in result["stderr"]:
        raise RuntimeError(result)
    pattern = re.compile(rf"^{array}_(\d+)$")
    found = [line.strip() for line in result["stdout"].splitlines() if pattern.fullmatch(line.strip())]
    return sorted(found, key=lambda value: int(value.split("_")[-1]))


def checkpoint_snapshot(ids):
    tasks = [(bus, proposal, refine, index) for bus in (2, 3, 5, 9, 14)
             for index in range(5) for refine in ("on", "off")
             for proposal in ("sb", "exact", "snapped", "exact_perturbed")]
    records = []
    for job in ids:
        bus, proposal, refine, index = tasks[int(job.split("_")[-1])]
        folder = OUT / "runs" / f"{bus}bus" / f"{proposal}_{refine}" / f"init_{index}"
        files = []
        for name in ("search.pkl", "polish.pkl", "result.json"):
            path = folder / name
            if path.exists():
                data = path.read_bytes()
                files.append(dict(path=str(path.relative_to(OUT)), bytes=len(data),
                                  sha256=hashlib.sha256(data).hexdigest()))
        records.append(dict(job=job, run=str(folder.relative_to(OUT)), checkpoints=files))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--array", type=int, default=441426)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    folder = OUT / "deployment" / ("resource_limit_" + deadline.strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=True)
    if args.launch:
        with (folder / "controller.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, "-u", "-S", str(Path(__file__).resolve()),
                "--deadline-utc", args.deadline_utc, "--array", str(args.array), "--limit", str(args.limit)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(json.dumps(dict(pid=process.pid, deadline_utc=args.deadline_utc,
                              limit=args.limit, journal=str(folder))))
        return
    write(folder / "scheduled.json", dict(deadline_utc=args.deadline_utc, array=args.array,
        limit=args.limit, requested_by_user=True, created_utc=datetime.now(timezone.utc).isoformat()))
    try:
        while time.time() < deadline.timestamp():
            time.sleep(min(30., deadline.timestamp() - time.time()))
        before = jobs(args.array)
        write(folder / "before.json", dict(utc=datetime.now(timezone.utc).isoformat(),
              running=before, checkpoints=checkpoint_snapshot(before)))
        operations = []
        operations.append(command(["scontrol", "update", f"JobId={args.array}",
                                   f"ArrayTaskThrottle={args.limit}"]))
        # Keep the earliest four array tasks; requeue other allocations from
        # their last fully accepted checkpoint. No result file is removed.
        current = jobs(args.array)
        kept, surplus = current[:args.limit], current[args.limit:]
        for job in surplus:
            if job in jobs(args.array):
                operations.append(command(["scontrol", "requeue", job]))
        write(folder / "operations.json", dict(kept=kept, requested_requeues=surplus,
              operations=operations,
              note="Operator preemption can discard an unfinished iteration; accepted checkpoints and completed results remain intact. Scientific settings unchanged."))
        for _ in range(60):
            allocated = jobs(args.array, "RUNNING,COMPLETING")
            if len(allocated) <= args.limit:
                write(folder / "done.json", dict(utc=datetime.now(timezone.utc).isoformat(),
                    limit=args.limit, running_or_completing=allocated, actual_allocations=len(allocated),
                    kept=kept, requeued=surplus, checkpoints=checkpoint_snapshot(surplus)))
                print(f"Concurrency reduced to {len(allocated)} allocations", flush=True)
                return
            time.sleep(2)
        raise RuntimeError(f"Allocations still exceed requested limit: {allocated}")
    except BaseException as exc:
        write(folder / "error.json", dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == "__main__": main()
