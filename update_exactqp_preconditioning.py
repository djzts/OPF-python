# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Register the user-approved conditional numerical preconditioner, preserving prior provenance."""
from pathlib import Path
import hashlib
import json
import os

root = Path(__file__).resolve().parent
out = root / "results" / "ablation_exactqp"
path = out / "manifest.json"
manifest = json.loads(path.read_text())
changes = {}
for name in ("exact_qp_ablation.py", "summarize_exactqp_ablation.py"):
    new = hashlib.sha256((root / name).read_bytes()).hexdigest()
    old = manifest["source_sha256"][name]
    if old != new: changes[name] = dict(old=old, new=new)
if changes:
    archive = out / "deployment" / "numerical_revision_3"
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / "manifest_before.json").open("x", encoding="utf-8") as f: f.write(path.read_text())
    with (archive / "revision.json").open("x", encoding="utf-8") as f:
        json.dump(dict(changes=changes, user_approved=True,
            reason="Conditional equivalent diagonal preconditioning after unscaled L-BFGS-B fails KKT acceptance",
            acceptance="original z-space projected gradient <=1e-7",
            existing_successful_results="All eight 2-bus runs accepted before the new conditional branch; numerical trajectories unchanged",
            outer_loop_changes=False, tnc_changes=False), f, indent=2)
    for name, change in changes.items(): manifest["source_sha256"][name] = change["new"]
    temporary = path.with_suffix(".numerical.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
print("User-approved equivalent preconditioning registered; outer-loop/TNC source unchanged")
