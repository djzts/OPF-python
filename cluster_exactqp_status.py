# HANDOVER-NOTE: Run-management utility checking experiment status, resource use, or concurrency limits.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Compact read-only progress snapshot; safe on a submit node."""
import json
import pickle
import sys
from pathlib import Path

root = Path(__file__).resolve().parent / "results" / "ablation_exactqp"
completed = list((root / "runs").glob("*bus/*/init_*/result.json"))
active = []
for folder in sorted((root / "runs").glob("*bus/*/init_*")):
    if (folder / "result.json").exists(): continue
    paths = [p for p in (folder / "polish.pkl", folder / "search.pkl") if p.exists()]
    if not paths:
        active.append(dict(run=str(folder.relative_to(root)), state="initializing"))
        continue
    try:
        with paths[0].open("rb") as stream: state = pickle.load(stream)["state"]
        last = state["metric_history"][-1]
        active.append(dict(run=str(folder.relative_to(root)), round=state["next_iteration"],
                           stage=paths[0].stem, r2=last["l2_norm_h"],
                           seconds_per_last_round=last.get("wall_seconds"),
                           kkt=last.get("proposal_info", {}).get("kkt")))
    except (OSError, EOFError):
        active.append(dict(run=str(folder.relative_to(root)), state="checkpoint update in progress"))
verification = sorted(str(p.relative_to(root)) for p in (root / "verification").glob("*/PASS.json"))
finished = []
for p in completed:
    r = json.loads(p.read_text())
    finished.append({k: r[k] for k in ("bus", "proposal", "refine", "initial_index", "rounds",
                                      "best_r2", "final_r2", "final_objective", "max_kkt")})
verification_progress = {}
for p in (root / "verification").glob("*/*.pkl"):
    with p.open("rb") as stream:
        state = pickle.load(stream)["state"]
    verification_progress[str(p.relative_to(root / "verification"))] = state["next_iteration"]
if "--compact" in sys.argv:
    print(json.dumps(dict(completed=len(completed), passed=len(verification),
        verification_rounds=verification_progress,
        active=[{k:v for k,v in r.items() if k in ("run", "round", "stage", "r2")} for r in active])))
else:
    print(json.dumps(dict(completed=len(completed), verification=verification,
                         verification_rounds=verification_progress,
                         latest_completed=finished[-8:], unfinished=active), indent=2))
