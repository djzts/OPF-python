# QHD project repository synchronization — 2026-12-04

All scientific experiments and automatic restart remain paused. The current manuscript is the 16-page integrated draft in `Paper/revisions/integrated_20261204/`; no unfinished run is presented as completed.

| Repository | Verified remote branch | Commit | Result |
|---|---|---|---|
| [OPF-python](https://github.com/djzts/OPF-python/tree/codex/pause-experiments-20261204) | codex/pause-experiments-20261204 | 766fb5406fe218d576d20698cda9d1cb47801242 (manuscript/data) | 54 complete and 16 partial supplementary histories, audits, source and integrated manuscript uploaded. This synchronization record is a subsequent documentation-only commit. |
| [QHDOPT](https://github.com/djzts/QHDOPT/tree/codex/sync-handover-20261204) | codex/sync-handover-20261204 | be14ac7a97c6cb0b1a5fb589b1702e8785c3290a | The only local uncommitted change was decoding handover-comment punctuation. Uploaded blob exactly matches the local diff. Executable code unchanged. |
| [QHDOPT_SB_OJ](https://github.com/djzts/QHDOPT_SB_OJ/tree/codex/sync-handover-20261204) | codex/sync-handover-20261204 | 235bafc8a45c0254a575ef68451697fb8b93bfd5 | The only local uncommitted change was decoding handover-comment punctuation. Uploaded blob exactly matches the local diff. Executable code unchanged. |
| [QHDOPT_IBM](https://github.com/djzts/QHDOPT_IBM/tree/codex/sync-handover-20261204) | codex/sync-handover-20261204 | ec63b10c1c3b5df41eb09084ce5784366c222d62 | Local and remote histories differed. All 2,447 indexed files were compared by blob hash; a single documentation-comment mismatch was synchronized, then all 2,447 hashes matched. No force-push or history replacement. |
| [OPF-python-SC](https://github.com/djzts/OPF-python-SC) | main | 99980fa11a29e783da0695ef904db2cc1983c253 | Local worktree was clean and its HEAD equaled the live remote main. No new commit needed. |
| [QHDALM_Newtonmethod](https://github.com/djzts/QHDALM_Newtonmethod) | main | b077ca04dc7a0fb60eeb7bc18752601f0f1f03a2 | Local worktree was clean and its HEAD equaled the live remote main. No new commit needed. |

Raw server files and pickle checkpoints remain in the [private paused-experiments Release](https://github.com/djzts/QHDOPT_IBM/releases/tag/paper-revision-paused-20261204), following the existing private-archive policy. The asset digest was verified against the local/server SHA256.

The new synchronization branches are uploaded snapshots; they have not been merged into the default branches. Original local files and existing archived results were retained.
