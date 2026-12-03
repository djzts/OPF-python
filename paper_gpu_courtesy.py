# HANDOVER-NOTE: Run-management utility checking experiment status, resource use, or concurrency limits.
# Reading entry points: scalar, states, gpus, yield_order, decide.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Opt-in courtesy controller for this paper's Slurm array only.

Never changes scientific parameters, phase holds, dependencies, or other jobs.
Requeue resumes the last completed generation; unfinished work can be discarded.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

ARRAY = 443198
OWNER = 'zzhao3'
PARTITION = 'csi'
MINIMUM, MAXIMUM = 4, 16
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/paper_revision_20261129/deployment/gpu_courtesy'
READY_REASONS = {'Resources', 'Priority', 'NodesBusy', 'ReqNodeNotAvail',
                 'None', 'WaitingForScheduling'}


def scalar(value, default=0):
    if isinstance(value, dict):
        return value.get('number', default) if value.get('set', False) else default
    return value if value is not None else default


def states(job):
    value = job.get('job_state', [])
    return {value} if isinstance(value, str) else set(value)


def gpus(job, allocated=False):
    # Generic GPU total avoids double counting gres/gpu plus gres/gpu:ampere.
    value = job.get('tres_alloc_str' if allocated else 'tres_req_str', '') or ''
    match = re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)', value)
    if match:
        return int(match[1])
    typed = re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)', value)
    if typed:
        return sum(map(int, typed))
    if allocated:
        return 0
    # Fallback for older Slurm JSON schemas.
    count = re.search(r'gres/gpu(?::[^,:]+)?:(\d+)', job.get('tres_per_node', '') or '')
    return int(count[1])*int(scalar(job.get('node_count'), 1)) if count else 0


def yield_order(job):
    index = int(scalar(job.get('array_task_id')))
    # First evict14-bus; preserve5/9-bus, then2/3-bus whenever possible.
    priority = 2 if index < 25 else (1 if index >= 35 else 0)
    return priority, int(scalar(job.get('start_time'))), index


def decide(jobs):
    relevant = [j for j in jobs if PARTITION in (j.get('partition') or '').split(',')]
    ours = [j for j in relevant if scalar(j.get('array_job_id')) == ARRAY]
    if any(j.get('user_name') != OWNER for j in ours):
        raise RuntimeError('Array ownership does not match; refusing mutations')
    running = [j for j in ours if states(j) & {'RUNNING', 'CONFIGURING'}]
    others = [j for j in relevant if j.get('user_name') != OWNER]
    requests = [j for j in others if 'PENDING' in states(j) and gpus(j) > 0
                and j.get('state_reason') in READY_REASONS]
    occupied = sum(gpus(j, allocated=True) for j in others
                   if states(j) & {'RUNNING', 'CONFIGURING', 'COMPLETING'})
    target = MINIMUM if requests else max(MINIMUM, MAXIMUM-occupied)
    # User priority:14-bus yields first; within a group newest starts yield first.
    running.sort(key=yield_order, reverse=True)
    excess = running[:max(0, len(running)-target)]
    return dict(target=target, own_running=len(running), other_gpu_allocated=occupied,
                other_waiting=[dict(job_id=j['job_id'], user=j['user_name'],
                                    reason=j['state_reason'], requested_gpus=gpus(j)) for j in requests],
                requeue=[f'{ARRAY}_{scalar(j["array_task_id"])}' for j in excess],
                own_jobs_present=bool(ours))


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=25)
    if result.returncode:
        raise RuntimeError(f'{args!r}: {result.stderr.strip()}')
    return result.stdout


def snapshot():
    return json.loads(command(['squeue', '--json', f'--partition={PARTITION}']))['jobs']


def event(data):
    data = dict(utc=datetime.now(timezone.utc).isoformat(), **data)
    with (OUT/'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(data)+'\n')
    print(json.dumps(data), flush=True)


def self_test():
    def job(i, owner=OWNER, state='RUNNING', reason='None', gpu=1, array=ARRAY):
        return dict(job_id=1000+i, array_job_id={'set':True,'number':array},
                    array_task_id={'set':True,'number':i}, user_name=owner,
                    partition='csi', job_state=[state], state_reason=reason,
                    start_time={'set':True,'number':i},
                    tres_req_str=f'cpu=2,gres/gpu={gpu},gres/gpu:ampere={gpu}',
                    tres_alloc_str=f'cpu=2,gres/gpu={gpu},gres/gpu:ampere={gpu}')
    ours=[job(i) for i in range(10)]
    assert decide(ours)['target']==16 and not decide(ours)['requeue']
    pressure=ours+[job(90,'someone','PENDING','Resources',gpu=8,array=0)]
    result=decide(pressure)
    assert result['target']==4 and len(result['requeue'])==6
    assert result['requeue']==[f'{ARRAY}_{i}' for i in range(9,3,-1)]
    assert decide(ours+[job(90,'someone',gpu=8,array=0)])['target']==8
    assert decide(ours+[job(90,'someone',gpu=16,array=0)])['target']==4
    assert decide(ours+[job(90,'someone','PENDING','Dependency',array=0)])['target']==16
    assert decide(ours+[job(90,'someone','PENDING','Resources',gpu=0,array=0)])['target']==16
    assert not decide(ours[:3]+[job(90,'someone','PENDING','Priority',array=0)])['requeue']
    assert f'{ARRAY}_99' not in decide(pressure+[job(99,state='PENDING',reason='JobHeldUser')])['requeue']
    mixed=[job(i) for i in (35,36,40,41,0,5,10)]
    mixed.append(job(90,'someone','PENDING','Resources',gpu=8,array=0))
    assert set(decide(mixed)['requeue'])=={f'{ARRAY}_{i}' for i in (0,5,10)}
    try:
        decide([job(1,'someone')])
    except RuntimeError:
        pass
    else:
        raise AssertionError('Ownership guard failed')
    assert gpus(job(1,gpu=4))==4  # generic + typed must not count as eight
    print('PASS: pressure, recovery capacity, floor, ownership, phase holds, GPU accounting,14-bus yields first')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inspect', action='store_true', help='Read-only live decision')
    parser.add_argument('--self-test', action='store_true', help='Synthetic tests; no Slurm mutations')
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.inspect:
        print(json.dumps(decide(snapshot()), indent=2)); return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    event(dict(action='started', pid=os.getpid(), array=ARRAY, floor=MINIMUM, ceiling=MAXIMUM))
    applied = None
    quiet_since = None
    previous = None
    started = time.monotonic()
    while True:
        try:
            if time.monotonic()-started > 21.5*3600:
                own_job = os.environ.get('SLURM_JOB_ID')
                if not own_job:
                    raise RuntimeError('Scheduled controller requires its own Slurm job id')
                event(dict(action='controller_requeue', job=own_job))
                command(['scontrol','requeue',own_job])
                return
            plan = decide(snapshot())
            if not plan['own_jobs_present']:
                event(dict(action='finished', note='Target array no longer in queue')); return
            now = time.monotonic()
            if plan['other_waiting']:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            desired = plan['target']
            # Downscale immediately; wait two quiet minutes before scaling up.
            if applied is not None and desired > applied and (quiet_since is None or now-quiet_since < 120):
                desired = applied
            if desired != applied:
                command(['scontrol', 'update', f'JobId={ARRAY}', f'ArrayTaskThrottle={desired}'])
                event(dict(action='throttle', cap=desired, decision=plan))
                applied = desired
            # Lowering the throttle alone does not evict already allocated jobs.
            # Re-read ownership/state and check existing checkpoints before requeue.
            fresh = decide(snapshot())
            count = max(0, fresh['own_running']-applied)
            targets = fresh['requeue'][:count]
            # If hysteresis retains a lower cap than the current decision, derive
            # targets from live running jobs without disturbing phase holds.
            if len(targets) < count:
                live = [j for j in snapshot() if scalar(j.get('array_job_id')) == ARRAY
                        and j.get('user_name') == OWNER and states(j) & {'RUNNING', 'CONFIGURING'}]
                live.sort(key=yield_order, reverse=True)
                targets = [f'{ARRAY}_{scalar(j["array_task_id"])}' for j in live[:count]]
            for job in targets:
                index = int(job.split('_')[1])
                from paper_revision_benchmarks import BEAM_TASKS
                bus, width, refine, initial = BEAM_TASKS[index]
                folder = ROOT/'results/paper_revision_20261129/beam_legacy'/f'{bus}bus'/f'w{width}_{refine}'/f'init_{initial}'
                if (folder/'result.json').exists():
                    continue
                checkpoint = folder/'latest.pkl'
                if not checkpoint.exists():
                    # An uninitialized task has no completed generations to lose.
                    event(dict(action='requeue_uninitialized', job=job))
                else:
                    event(dict(action='requeue_from_checkpoint', job=job,
                               checkpoint=str(checkpoint), bytes=checkpoint.stat().st_size,
                               partial_generation_may_be_discarded=True))
                command(['scontrol', 'requeue', 'Incomplete', job])
            compact = {k:v for k,v in plan.items() if k != 'requeue'}
            if compact != previous:
                event(dict(action='status', applied_cap=applied, **compact)); previous=compact
            temp = OUT/'status.tmp'
            temp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                                           applied_cap=applied, **plan), indent=2))
            temp.replace(OUT/'status.json')
        except Exception as exc:
            # Transport errors never trigger broad cancellation or job mutation.
            event(dict(action='error', error=repr(exc)))
        time.sleep(max(15, args.interval))


if __name__ == '__main__':
    main()
