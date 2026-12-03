# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: augment, main, add.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Source-backed native-IPOPT gaps and fixed-point audits for legacy tables."""
import csv
import json
from pathlib import Path
import numpy as np
from ablation_experiment import ROOT,OUT as ABLATION,write_json,sha
from paper_revision_benchmarks import OUT
from paper_stationarity import audit

PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
IBM=Path(r'E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results')
REF={b:json.loads((ABLATION/'reference'/f'{b}bus.json').read_text()) for b in (2,3,5,9,14)}

def augment(bus,row,source):
    result=audit(bus,row['x'])
    assert abs(result['objective']-row['objective'])<1e-8,(bus,result['objective'],row['objective'])
    expected=row.get('residual',row.get('r2'))
    assert np.isclose(result['primal_r2'],expected,rtol=1e-7,atol=1e-11),(bus,result['primal_r2'],expected)
    fref=REF[bus]['objective']
    return dict(bus=bus,source=str(source),x=row['x'],objective=row['objective'],r2=expected,
        ipopt_reference=fref,signed_gap_pct=100*(row['objective']-fref)/abs(fref),
        absolute_gap_pct=100*abs(row['objective']-fref)/abs(fref),audit=result)

def main():
    legacy_target=OUT/'legacy_multiseed_ipopt_kkt.json'
    if not legacy_target.exists():
        rows=json.loads((OUT/'legacy_multiseed_points.json').read_text())
        augmented=[]
        for row in rows:
            record=augment(row['bus'],row,row['source']);record['seed']=row['seed']
            augmented.append(record)
        write_json(legacy_target,augmented,exclusive=True)
        print('Audited 25 legacy seed-study endpoints against native model and new IPOPT references',flush=True)
    hardware_target=OUT/'hardware_points_ipopt_kkt.json'
    if not hardware_target.exists():
        state=json.loads((PAPER/'hardware_evidence/adaptive_state.json').read_text())
        local_two=IBM/'qlalm_local_20261102'
        three=IBM/'qlalm_3bus_r4_20261112'
        records=[]
        def add(bus,procedure,point,row,source):
            r=augment(bus,row,source);r.update(procedure=procedure,point=point,round=row['round']);records.append(r)
        for refine in (False,True):
            source=local_two/f'compact_r4_qhd_refine{int(refine)}_s0.json'
            row=json.loads(source.read_text())['trace'][-1]
            add(2,'Local simulation'+(' with TNC' if refine else ''),'Final',row,source)
        coarse=state['arms']['qhd_coarse']['history']
        add(2,'IBM coarse only','Best',min(coarse,key=lambda r:r['residual']),PAPER/'hardware_evidence/adaptive_state.json')
        add(2,'IBM coarse only','Final',coarse[-1],PAPER/'hardware_evidence/adaptive_state.json')
        add(2,'IBM with TNC','Final',state['arms']['qhd_refine']['history'][-1],PAPER/'hardware_evidence/adaptive_state.json')
        source=three/'convergence_50/short-42.json'
        add(3,'Local simulation','Final',json.loads(source.read_text())[-1],source)
        source=three/'hybrid_table/local-tnc-42.json'
        add(3,'Local simulation with TNC','Final',json.loads(source.read_text())['rounds'][-1],source)
        for point,round_ in (('Best',44),('Final',50)):
            source=three/f'hardware_closed_loop/round-{round_}.json'
            row=json.loads(source.read_text());row['round']=round_
            add(3,'IBM coarse only',point,row,source)
        source=three/'hybrid_table/ibm/round-14.json'
        add(3,'IBM with TNC','Final',json.loads(source.read_text()),source)
        original=list(csv.DictReader((PAPER/'hardware_comparison_trajectories.csv').open()))
        arm={'Local simulation':'local','Local simulation with TNC':'local_tnc','IBM coarse only':'ibm_coarse','IBM with TNC':'ibm_tnc'}
        for row in records:
            matches=[r for r in original if (int(r['buses']),r['arm'],int(r['round']))==(row['bus'],arm[row['procedure']],row['round'])]
            assert len(matches)==1
            assert abs(float(matches[0]['objective'])-row['objective'])<1e-12
        write_json(hardware_target,records,exclusive=True)
        print('Audited all ten existing hardware/local selected points; no hardware jobs submitted',flush=True)
    target=OUT/'legacy_table_II_ipopt.json'
    if not target.exists():
        original=list(csv.DictReader((ROOT/'output/tnc_continuous_baseline/summary.csv').open()))
        records=[]
        for row in original:
            bus=int(row['bus'])
            if bus not in (5,9,14): continue
            f=float(row['sb_best_objective']);reference=REF[bus]['objective']
            records.append(dict(bus=bus,source=row['sb_log'],iteration=int(row['sb_best_iteration']),objective=f,
                rinf=float(row['sb_best_max_abs']),r2=float(row['sb_best_l2']),ipopt_reference=reference,
                signed_gap_pct=100*(f-reference)/abs(reference)))
        write_json(target,records,exclusive=True)
    print('Reference updates ready',flush=True)

if __name__=='__main__':main()
