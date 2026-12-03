# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Preserve the original freeze and record a presentation-only reporting revision."""
from pathlib import Path
import hashlib
import json
import os

root = Path(__file__).resolve().parent
out = root / "results" / "ablation_exactqp"
path = out / "manifest.json"
manifest = json.loads(path.read_text())
name = "summarize_exactqp_ablation.py"
new = hashlib.sha256((root / name).read_bytes()).hexdigest()
old = manifest["source_sha256"][name]
if old != new:
    archive = out / "deployment" / "reporting_revision_2"
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / "manifest_before.json").open("x", encoding="utf-8") as f:
        f.write(path.read_text())
    revision = dict(file=name, previous_sha256=old, new_sha256=new,
                    reason="Separate negative range signs in LaTeX; explicitly count paired SB wins; document approved KKT gate",
                    algorithm_changes=False)
    with (archive / "revision.json").open("x", encoding="utf-8") as f:
        json.dump(revision, f, indent=2)
    manifest["source_sha256"][name] = new
    temporary = path.with_suffix(".reporting.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
print("Reporting revision registered; algorithm source hashes unchanged")
