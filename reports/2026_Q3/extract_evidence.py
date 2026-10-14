"""Recompute quarterly evidence from gzip text and CSV; never load pickle."""
import csv
import gzip
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
rows = []
for path in sorted((ROOT / 'logs').glob('*/*/*.txt.gz')):
    records = []
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if ' evaluation iter=' not in line and ' initial_feasibility_repair iter=' not in line:
                continue
            stamp = re.search(r'\[step (\d{4}-\d\d-\d\d)', line)
            if not stamp or not '2026-07-01' <= stamp[1] <= '2026-09-30':
                continue
            fields = dict(re.findall(r'(iter|objective|l2_norm_h|residual)=([-+0-9.eE]+)', line))
            residual = fields.get('l2_norm_h', fields.get('residual'))
            if residual is not None and 'objective' in fields:
                records.append((float(residual), int(fields['iter']), float(fields['objective'])))
    if records:
        best = min(records)
        rows.append(dict(source=str(path.relative_to(ROOT)), recorded_evaluations=len(records),
                         best_residual=best[0], best_iteration=best[1], objective_at_best_residual=best[2]))
with (OUT / 'historical_evidence.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

with (ROOT / 'reports/multiseed_1e-4/seed_results.csv').open() as stream:
    seeds = list(csv.DictReader(stream))
with (ROOT / 'reports/multiseed_1e-4/case_summary.csv').open() as stream:
    summaries = list(csv.DictReader(stream))
assert len(seeds) == 15
for summary in summaries:
    group = [r for r in seeds if r['n_bus'] == summary['n_bus']]
    assert len(group) == 5
    residuals = sorted(float(r['best_residual']) for r in group)
    assert int(summary['successful_seeds']) == sum(r <= 1e-4 for r in residuals)
    for key, value in zip(('best_residual_q1', 'best_residual_median', 'best_residual_q3'), residuals[1:4]):
        assert abs(float(summary[key]) - value) < 1e-14
    hits = [int(r['iterations_to_threshold']) for r in group if r['success'] == 'True']
    if hits:
        assert statistics.median(hits) == float(summary['median_iterations_to_threshold'])
print(f'Validated 15 seed rows and 3 case summaries; extracted {len(rows)} historical log records.')
