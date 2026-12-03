# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# Reading entry points: save, ingredients, potential, circuits, counts.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Offline logical resource comparison; NO provider access or hardware jobs.

Uses representative coupled quadratic grid potentials to vary M,d under one
compiler and four Strang steps. Counts are not new ACOPF performance results.
The 14-bus row is a structure-only extrapolation of degree-one Walsh circuits,
not an evaluation/compilation of its exponentially large exact profiled grid.
"""
from pathlib import Path
import csv
import json
import math
import time
import numpy as np
import qiskit
from qiskit import QuantumCircuit,transpile
from qiskit.circuit.library import StatePreparation,UnitaryGate
from qiskit.quantum_info import Statevector

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'paper_revision_20261129'/'resources_v2'
OUT.mkdir(parents=True,exist_ok=True)
STEPS=4
SEED=73021

def save(path,value):
    with path.open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2);stream.write('\n')

def ingredients(M,d):
    K=-(M*M/2)*(np.eye(M,k=1)+np.eye(M,k=-1))
    eig,vec=np.linalg.eigh(K)
    initial=(vec*np.exp(-1j*10*eig))@vec.T@(np.ones(M)/np.sqrt(M))
    return eig,vec,initial

def potential(M,d):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,M,d]))
    R=rng.normal(size=(d,d));H=R.T@R/d+np.eye(d)
    a=rng.normal(size=d)
    ids=np.arange(M**d)
    coordinates=np.stack([2*((ids//(M**i))%M)/(M-1)-1 for i in range(d)],axis=1)
    values=.5*np.einsum('bi,ij,bj->b',coordinates,H,coordinates)+coordinates@a
    values=10*(values-values.min())/np.ptp(values)
    coeff=values.copy()
    size=1
    while size<len(coeff):
        for start in range(0,len(coeff),2*size):
            x=coeff[start:start+size].copy();y=coeff[start+size:start+2*size].copy()
            coeff[start:start+size]=x+y;coeff[start+size:start+2*size]=x-y
        size*=2
    coeff/=len(coeff)
    return values,coeff

def circuits(M,d,values,coeff):
    m=int(math.log2(M));q=m*d
    eig,vec,initial=ingredients(M,d)
    qc=QuantumCircuit(q)
    registers=[list(range(i*m,(i+1)*m)) for i in range(d)]
    for reg in registers: qc.append(StatePreparation(initial),reg)
    dense=qc.copy() if values is not None else None
    U=np.eye(M**d,dtype=complex) if values is not None else None
    previous=0.
    for t in (np.arange(STEPS)+.5)/STEPS:
        phase=5*(1+5*t*t)/(2*STEPS)
        for bit in range(q): qc.rz(2*(previous+phase)*coeff[1<<bit] if values is not None else 2*(previous+phase)*coeff[bit],bit)
        kinetic=(vec*np.exp(-1j*5*eig/((1+5*t*t)*STEPS)))@vec.T
        for reg in registers: qc.append(UnitaryGate(kinetic),reg)
        if U is not None:
            U=np.exp(-1j*(previous+phase)*values)[:,None]*U
            full=kinetic
            for _ in range(d-1): full=np.kron(full,kinetic)
            U=full@U
        previous=phase
    # The final potential half-step is diagonal and has no effect on immediate
    # computational-basis measurement probabilities; omit in both constructions.
    if dense is not None: dense.append(UnitaryGate(U),range(q))
    return qc,dense

def counts(qc):
    tick=time.perf_counter()
    native=transpile(qc,basis_gates=['rz','sx','x','cx'],optimization_level=1,seed_transpiler=19,approximation_degree=1.0)
    result=dict(qubits=native.num_qubits,depth=native.depth(),two_qubit=int(native.count_ops().get('cx',0)),
        operations={k:int(v) for k,v in native.count_ops().items()},compile_seconds=time.perf_counter()-tick)
    if qc.num_qubits<=8:
        np.testing.assert_allclose(Statevector.from_instruction(native).probabilities(),Statevector.from_instruction(qc).probabilities(),atol=1e-9,rtol=0)
        result['basis_order_probability_check']=True
    return result

def main():
    cases=((2,2),(2,4),(4,2),(4,3),(4,4),(8,2),(8,4),(4,26),(4,172))
    rows=[]
    for M,d in cases:
        path=OUT/f'M{M}_d{d}.json'
        if path.exists(): rows.append(json.loads(path.read_text()));continue
        q=d*int(math.log2(M));tick=time.perf_counter()
        actual=q<=8
        values,coeff=potential(M,d) if actual else (None,np.linspace(.11,.91,q))
        walsh,dense=circuits(M,d,values,coeff)
        row=dict(M=M,d=d,qubits=q,grid_points=str(M**d),steps=STEPS,qiskit_version=qiskit.__version__,
            seed_potential=SEED,seed_transpiler=19,basis_gates=['rz','sx','x','cx'],optimization_level=1,
            coupling='All-to-all logical basis; no hardware routing, no error correction, no measurements',
            walsh_degree=1,walsh=counts(walsh),dense=counts(dense) if dense is not None else None,
            generic_dense_scaling='O(4^q) synthesis; not a measured count or a lower bound for a particular structured unitary',
            dense_matrix_entries=str(4**q),dense_matrix_complex128_bytes=str(16*4**q),
            measured_potential=actual,structure_only_extrapolation=not actual,
            note='Representative coupled quadratic grid potential, not an ACOPF outcome. Large rows compile only a generic one-body Walsh template; no exact profiled energies computed.',
            seconds=time.perf_counter()-tick)
        save(path,row);rows.append(row)
        print(f'M={M} d={d} q={q} dense={row["dense"]} Walsh1={row["walsh"]}',flush=True)
    if not (OUT/'summary.json').exists(): save(OUT/'summary.json',rows)
    with (OUT/'summary.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['M','d','qubits','grid_points','dense_depth','dense_two_qubit','walsh_depth','walsh_two_qubit','structure_only_extrapolation'])
        writer.writeheader()
        for row in rows:
            writer.writerow({k:row[k] for k in ('M','d','qubits','grid_points','structure_only_extrapolation')}|dict(dense_depth=(row['dense'] or {}).get('depth'),dense_two_qubit=(row['dense'] or {}).get('two_qubit'),walsh_depth=row['walsh']['depth'],walsh_two_qubit=row['walsh']['two_qubit']))

if __name__=='__main__': main()
