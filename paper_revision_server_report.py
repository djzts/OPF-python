# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# Reading entry points: main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Validate all supplementary repeats and write immutable paper-ready metrics."""
from pathlib import Path
import json
import platform
import statistics
import sys
import time
import numpy as np
import scipy
from ablation_experiment import sha,write_json
from paper_revision_benchmarks import OUT,ABLATION,BEAM_TASKS,TNC_TASKS,native_functions
from paper_stationarity import audit,CACHE

def main():
    assert (OUT/'verification/native_precision_regression/PASS.json').exists()
    paths=list((OUT/'beam_legacy').glob('**/result.json'))
    assert len(paths)==45,len(paths)
    cpu=list((OUT/'tnc').glob('**/result.json'));assert len(cpu)==25,len(cpu)
    rows=[]
    audits=OUT/'audit_server';audits.mkdir(exist_ok=True)
    for kind,items in (('beam',paths),('tnc',cpu)):
        for path in sorted(items):
            row=json.loads(path.read_text())
            assert sha(path.with_name('history.json'))==row['history_sha256']
            history=json.loads(path.with_name('history.json').read_text())
            if kind=='beam':
                assert sha(path.with_name('latest.pkl'))==row['checkpoint_sha256']
                assert row['seed']==42
                assert sum(h['tnc_nfev'] for h in history)==row['tnc_nfev']
                assert np.isclose(sum(h['wall_seconds'] for h in history),row['solve_seconds'])
            else:
                assert sum(s['nfev'] for s in row['stages'])==row['tnc_nfev']
                assert len(history)==row['iterations']
            digest=sha(path)
            target=audits/(kind+'_'+digest[:20]+'.json')
            if target.exists(): assessment=json.loads(target.read_text())
            else:
                assessment=audit(row['bus'],row['final_x'])
                assessment.update(source=str(path),source_sha256=digest)
                write_json(target,assessment,exclusive=True)
            np.testing.assert_allclose(assessment['primal_r2'],row['final_r2'],rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(assessment['objective'],row['final_objective'],rtol=1e-11,atol=1e-11)
            if row['bus'] not in CACHE:CACHE[row['bus']]=native_functions(row['bus'])
            _,f,g,h,j,bounds=CACHE[row['bus']]
            best=np.asarray(row['best_x']);best_h=np.asarray(h(best),dtype=float)
            np.testing.assert_allclose(float(f(best)),row['best_objective'],rtol=1e-11,atol=1e-11)
            np.testing.assert_allclose(np.max(abs(best_h)),row['best_rinf'],rtol=1e-8,atol=1e-11)
            ref=json.loads((ABLATION/'reference'/f'{row["bus"]}bus.json').read_text())
            assert ref['validated'] and ref['r2']<1e-8
            row.update(kind=kind,path=str(path.relative_to(OUT)),source_sha256=digest,
                final_kkt_inf=assessment['kkt_inf'],final_stationarity_inf=assessment['stationarity_inf'],
                final_complementarity_inf=assessment['complementarity_inf'],
                best_gap_pct=100*(row['best_objective']-ref['objective'])/abs(ref['objective']),
                final_gap_pct=100*(row['final_objective']-ref['objective'])/abs(ref['objective']),
                reference_cost=ref['objective'],audit_path=str(target.relative_to(OUT)))
            rows.append(row)
    report=OUT/'reports/native_precision';report.mkdir(parents=True,exist_ok=True)
    write_json(report/'run_metrics.json',rows,exclusive=True)
    groups=[]
    for bus in (2,3,5,9,14):
        for kind,width,refine in [('tnc',None,None)]+[('beam',w,r) for w,r in (((10,'off'),(1,'on'),(2,'on'),(5,'on'),(10,'on')) if bus==14 else ((1,'on'),))]:
            members=[r for r in rows if r['bus']==bus and r['kind']==kind and (kind=='tnc' or (r['width'],r['refine'])==(width,refine))]
            assert len(members)==5,(bus,kind,width,refine,len(members))
            group=dict(bus=bus,kind=kind,width=width,refine=refine,n=5)
            for key in ('best_rinf','best_objective','final_rinf','final_r2','best_gap_pct','final_gap_pct','final_kkt_inf','final_stationarity_inf','solve_seconds','tnc_nfev'):
                a=[r[key] for r in members];group[key]=dict(median=statistics.median(a),minimum=min(a),maximum=max(a))
            for key in ('first_rinf_1e4','first_rinf_1e5'):
                a=[float('inf') if r[key] is None else r[key] for r in members]
                group[key]=dict(hits=sum(np.isfinite(v) for v in a),median=statistics.median(a) if np.isfinite(statistics.median(a)) else None,
                    minimum=min(a) if np.isfinite(min(a)) else None,maximum=max(a) if np.isfinite(max(a)) else None)
                group[key]['hits']=int(group[key]['hits'])
            groups.append(group)
    write_json(report/'group_metrics.json',groups,exclusive=True)
    write_json(OUT/'BENCHMARKS_COMPLETE.json',dict(beam_runs=45,tnc_runs=25,protocol='native legacy single-stage',
        report=str(report.relative_to(OUT)),histories_and_checkpoints_validated=True,
        final_points_audited=True,scipy_version=scipy.__version__,python=sys.version,
        platform=platform.platform(),preflight_float64_excluded=True,
        implementation_sha256={name:sha(Path(__file__).resolve().parent/name) for name in ('paper_revision_benchmarks.py','paper_stationarity.py','paper_revision_server_report.py')}),exclusive=True)
    print('All 70 supplementary repeats validated and summarized',flush=True)

if __name__=='__main__':main()
