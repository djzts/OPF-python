# Dynamic GPU sharing (authorized 2026-11-30)

Controller job: **443463**, CPU only, no GPU allocation. Sources:
`paper_gpu_courtesy.py` and `cluster_paper_gpu_courtesy.sh`.

- Checks the csi Slurm GPU queue every 30 seconds.
- Only controls zzhao3's paper array443198. Never edits another user's jobs.
- When another user has an eligible GPU request waiting for scheduling/resources,
  reduces array throttle to4 and requeues excess running tasks from their existing
  completed-generation checkpoints. Incomplete work can be discarded; reported
  timings already exclude discarded partial generations.
- Otherwise allows up to16 minus other users' allocated GPUs, with policy floor4.
  Waits two quiet minutes before increasing the cap to limit oscillation.
- Four is a courtesy floor, not a reservation or a guarantee of allocation.
  Slurm and the number of eligible unfinished tasks determine actual usage.
- Existing phase holds/dependencies (2/3, then5/9, then14) are never released by
  this controller. Initially CPU gate443382 released14-bus after small cases;
  user superseded that order at12:31 EST, permitting concurrent14-bus work.
  Gate443382 was intentionally cancelled and all14-bus tasks released.
- When shrinking,14-bus yields first, then5/9-bus, then2/3-bus. Within a group,
  newer starts yield first. This priority also applies during recovery hysteresis.
- Uses Slurm `requeue`, rather than `suspend`, so GPU allocations are returned.
- Controller requeues itself after21.5hours to remain within the24hour QoS limit.
  It exits once array443198 disappears from the queue.

Live state on server:
`results/paper_revision_20261129/deployment/gpu_courtesy/status.json`.
Audit: `events.jsonl`, and `controller-443463.log` in the same folder.

Validation: synthetic ownership, eligibility, floor, downscale, recovery capacity,
phase-hold and GPU double-counting tests passed. Read-only live decision was
cap16/10 running/0 other allocated/0 other waiting. Deployment confirmed RUNNING
and successful throttle16; no live preemption test or fake GPU request was
submitted.

Manual shutdown if requested: `scancel 443463`; then explicitly set desired array
cap via `scontrol update JobId=443198 ArrayTaskThrottle=N`. Existing phase holds
remain in force. No need to cancel or recreate the scientific array.
