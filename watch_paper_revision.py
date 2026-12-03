# HANDOVER-NOTE: Run-management utility checking experiment status, resource use, or concurrency limits.
# Reading entry points: stamp, save, query, collect, main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Supervise current authorized repeats; collect and update the paper once done.

No scientific failure retries. Source-hash preconditions prevent replacing a
manuscript edited by the user while the long-running repeats are in progress.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/paper_revision_20261129'
REMOTE='/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7'
JOBS='443119,443121,443196,443197,443198,443199'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','bnl-ic2']

def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')

def save(path,data):
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,indent=2)

def query(command):
    creation=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    process=subprocess.Popen(SSH+[command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=creation)
    try:
        out,err=process.communicate(timeout=50)
    except subprocess.TimeoutExpired:
        if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,creationflags=creation)
        else:process.kill()
        out,err=process.communicate(timeout=10)
        raise TimeoutError('Read-only SSH status query timed out')
    return process.returncode,out.decode('utf-8',errors='replace'),err.decode('utf-8',errors='replace')

def collect():
    mark=stamp();folder=OUT/'cluster_snapshots'/mark;folder.mkdir(parents=True)
    archive=folder/'paper_revision.tar.gz'
    command=f'cd {REMOTE} && tar -czf - results/paper_revision_20261129'
    with archive.open('xb') as stream:
        proc=subprocess.run(SSH+[command],stdout=stream,stderr=subprocess.PIPE,timeout=1200)
    if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace'))
    extracted=folder/'extracted';extracted.mkdir()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            target=(extracted/member.name).resolve()
            if not target.is_relative_to(extracted.resolve()) or not (member.isfile() or member.isdir()):
                raise RuntimeError(f'Unsafe archive entry: {member.name}')
        tar.extractall(extracted,filter='data')
    source=extracted/'results/paper_revision_20261129'
    # These are immutable completed data. Independently generated Windows/Linux
    # manifests can differ in line endings; retain remote manifests in snapshot.
    selected=('beam_legacy','tnc','audit_server','reports','verification','cluster_logs','BENCHMARKS_COMPLETE.json')
    copied=0
    for category in selected:
        item=source/category
        paths=list(item.rglob('*')) if item.is_dir() else [item]
        for path in paths:
            if not path.is_file():continue
            relative=path.relative_to(source);target=OUT/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=path.read_bytes():raise RuntimeError(f'Refusing to overwrite a differing existing file: {target}')
            else:shutil.copy2(path,target);copied+=1
    save(folder/'COLLECTION.json',dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        copied_files=copied,remote_manifests_preserved_in_snapshot=True))
    return folder

def main():
    journal=OUT/'deployment/supervisor';journal.mkdir(parents=True,exist_ok=True)
    save(journal/('start_'+stamp()+'.json'),dict(jobs=JOBS,pid=os.getpid(),old_preflight_array_excluded=443122))
    previous=None
    for _ in range(60*24*30):
        try:
            ready,_,_=query(f'test -f {REMOTE}/results/paper_revision_20261129/BENCHMARKS_COMPLETE.json')
            if ready==0:
                snapshot=collect()
                finalizer=ROOT/'output/paper_ablation_revision_20261129/finalize_repeat_tables.py'
                subprocess.run([sys.executable,str(finalizer)],cwd=ROOT,check=True,timeout=1200)
                save(OUT/'READY_FOR_VISUAL_REVIEW.json',dict(utc=datetime.now(timezone.utc).isoformat(),snapshot=str(snapshot),
                    note='70 repeats collected, audited tables applied and PDF rendered; manual review of the final page images remains.'))
                print('Paper repeat data and compiled manuscript ready for final visual review',flush=True)
                return
            code,status,error=query(f'sacct -j {JOBS} -n -P --format=JobID,State,ExitCode')
            if code:
                print('Status SSH transport issue; scientific jobs left untouched',flush=True)
                time.sleep(60);continue
            if status!=previous:
                save(journal/('status_'+stamp()+'.json'),dict(status=status))
                previous=status
            failed=[line for line in status.splitlines() if '.' not in line.split('|',1)[0] and
                any(word in line for word in ('FAILED','CANCELLED','OUT_OF_MEMORY','TIMEOUT','NODE_FAIL','BOOT_FAIL'))]
            if failed:raise RuntimeError(f'Current scientific pipeline failed, no retry submitted: {failed}')
        except (TimeoutError,subprocess.TimeoutExpired) as exc:
            print(str(exc),flush=True)
        except Exception as exc:
            save(OUT/('SUPERVISOR_FAILURE_'+stamp()+'.json'),dict(error=repr(exc),scientific_retry_submitted=False))
            raise
        time.sleep(60)
    raise TimeoutError('Supervisor bound reached; jobs have not been killed')

if __name__=='__main__':main()
