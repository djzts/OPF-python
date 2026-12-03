# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Read only the current experiment's GPU assignments, never general environment secrets."""
from pathlib import Path
import json
import os
import subprocess

rows = []
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit(): continue
    try:
        if proc.stat().st_uid != os.getuid(): continue
        command = (proc / "cmdline").read_bytes()
        if b"cluster_exactqp_task.py" not in command: continue
        raw = (proc / "environ").read_bytes().split(b"\0")
        env = dict(x.split(b"=", 1) for x in raw if b"=" in x)
        keys = (b"CUDA_VISIBLE_DEVICES", b"SLURM_JOB_ID", b"SLURM_ARRAY_TASK_ID")
        rows.append(dict(pid=int(proc.name), **{k.decode(): env.get(k, b"").decode() for k in keys}))
    except (OSError, PermissionError): pass
gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True)
apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"], capture_output=True, text=True)
print(json.dumps(dict(node=os.uname().nodename, experiment_processes=rows, gpu=gpu.stdout, gpu_processes=apps.stdout), indent=2))
