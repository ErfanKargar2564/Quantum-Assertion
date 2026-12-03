"""Run from the repository root. Checkpoints refer to slots in the reference."""
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from mqt.bench import get_benchmark_alg
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

cfg = json.loads(Path('experiments/config.json').read_text())
root = Path('benchmarks')
res = Path('results')
engine = AerSimulator(method='statevector', max_parallel_threads=1)


def rng(*keys):
    digest = hashlib.sha256(str((cfg['seed'], keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'big'))


def instruction(qc, gate, args):
    qc.append(gate, list(args))


def materialize(n, slots, stop=None):
    qc = QuantumCircuit(n)
    for gate, args in slots[:stop]:
        if gate is not None:
            instruction(qc, gate, args)
    return qc


def mutants(slots, n, tag):
    for kind in ['delete', 'angle', 'wire', 'order']:
        indices = list(range(len(slots)))
        if kind == 'angle':
            indices = [i for i,(g,_) in enumerate(slots) if g.params]
        if kind == 'order':
            indices = [i for i in indices[:-1] if set(slots[i][1]) & set(slots[i+1][1]) and slots[i] != slots[i+1]]
        i = int(rng(tag,kind).choice(indices))
        gate, args = slots[i]
        out = slots.copy()
        if kind == 'delete':
            out[i] = (None, ())
        elif kind == 'angle':
            out[i] = (type(gate)(float(gate.params[0])+cfg['angle_shift'], *gate.params[1:]), args)
        elif kind == 'wire':
            out[i] = (gate, args[::-1] if len(args)>1 else ((args[0]+1)%n,))
        else:
            out[i:i+2] = reversed(out[i:i+2])
        yield kind, i+1, out


def ideal(n, slots):
    states = []
    state = Statevector.from_int(0,2**n)
    hadamards = QuantumCircuit(n)
    hadamards.h(range(n))
    for gate,args in slots:
        if gate is not None:
            state = state.evolve(gate, qargs=list(args))
        states.append([state.probabilities(), state.evolve(hadamards).probabilities()])
    # Independent simulator checks every prefix, including all mutated inputs.
    check = QuantumCircuit(n)
    for i,(gate,args) in enumerate(slots):
        if gate is not None:
            instruction(check,gate,args)
        check.save_statevector(label=str(i))
    data = engine.run(check).result().data()
    # Compare states in both analysis bases; global phase is immaterial.
    for i,pair in enumerate(states):
        alt = Statevector(data[str(i)])
        for a,other in zip(pair,[alt.probabilities(),alt.evolve(hadamards).probabilities()]):
            np.testing.assert_allclose(a,other,atol=1e-10)
    return np.array(states)


def plans(p):
    length = len(p)
    blocks = np.array_split(np.arange(length), cfg['placement_blocks'])
    uniform = [int(b[-1]) for b in blocks]
    # Concentration distinguishes a reproducible signature from a diffuse one.
    concentration = (p*p).sum(axis=-1)
    refined = []
    for b in blocks[:-1]:
        tail = b[len(b)//2:]
        scores = concentration[tail].max(axis=1).round(10)
        refined.append(int(tail[np.argmax(scores)]))
    refined.append(length-1)
    def select(points, adaptive):
        return [(i,int(np.argmax(concentration[i].round(10))) if adaptive else 0) for i in points]
    return {'final_Z':[(length-1,0)],'manual_mid_end_Z':[(length//2-1,0),(length-1,0)],
            'pattern_chi2':[(length//2-1,0),(length-1,0)],'uniform_Z':select(uniform,False),'uniform_XZ':select(uniform,True),
            'refined_Z':select(refined,False),'proposed':select(refined,True)}


def readout(p, rate):
    q = p.copy()
    keys = np.arange(len(p))
    for j in range(len(p).bit_length()-1):
        q = (1-rate)*q + rate*q[keys ^ (1<<j)]
    q = np.maximum(q,0)
    return q/q.sum()


def score(draws, p, shots, method):
    if method == "pattern_chi2":
        expected = shots*p
        mask = expected > 1e-10
        pearson = (((draws[...,mask]-expected[mask])**2)/expected[mask]).sum(axis=-1)
        return np.where(draws[...,~mask].sum(axis=-1)>0, 1e12, pearson)
    return abs(draws/shots-p).sum(axis=-1)/2


def run(family,n):
    tag = f'{family}_{n}'
    path = root/tag
    path.mkdir(exist_ok=True)
    src = path/'clean.qasm'
    if src.exists():
        qc = qasm2.load(str(src), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    else:
        base = get_benchmark_alg(family,n).remove_final_measurements(inplace=False)
        qc = transpile(base,basis_gates=['u','cx'],optimization_level=0,seed_transpiler=cfg['seed'])
        src.write_text(qasm2.dumps(qc))
    slots = [(op.operation,tuple(qc.find_bit(q).index for q in op.qubits)) for op in qc.data]
    variants = [('clean',0,slots),*mutants(slots,n,tag)]
    prob = {}
    for kind,location,s in variants:
        (path/f'{kind}.qasm').write_text(qasm2.dumps(materialize(n,s)))
        prob[kind] = ideal(n,s)
    design = plans(prob['clean'])
    (path/'design.json').write_text(json.dumps({'plans_zero_based':design,'basis':['Z','X'],
      'fault_slots_one_based':{k:i for k,i,_ in variants}},indent=2))
    variant_slots = {k:s for k,_,s in variants}
    rows = []
    for rate in cfg['readout']:
        for method,points in design.items():
            shots = cfg['shots']//len(points)
            reference = [readout(prob['clean'][i,b],rate) for i,b in points]
            cal = rng(tag,rate,method,'calibration')
            calibration = [score(cal.multinomial(shots,p,cfg['calibration']),p,shots,method) for p in reference]
            threshold = np.sort(np.max(calibration,axis=0))[int(np.ceil((cfg['calibration']+1)*(1-cfg['alpha'])))-1]
            for kind,loc,_ in variants:
                diffs = []
                for j,((i,b),p) in enumerate(zip(points,reference)):
                    actual = readout(prob[kind][i,b],rate)
                    counts = rng(tag,rate,i,b,shots,kind).multinomial(shots,actual,cfg['repeats'])
                    diffs.append(score(counts,p,shots,method))
                for rep,scores in enumerate(np.array(diffs).T):
                    hits = np.flatnonzero(scores>threshold)
                    j = int(hits[0]) if len(hits) else None
                    first = points[j][0]+1 if j is not None else 0
                    prior = points[j-1][0]+1 if j else 0
                    rows.append(dict(circuit=tag,family=family,n=n,length=len(slots),fault=kind,slot=loc,
                        noise=rate,method=method,repeat=rep,alarm=int(bool(first)),first=first,prior=prior,
                        valid_hit=int(bool(loc and first>=loc)),distance=first-loc if loc and first>=loc else '',
                        bracket_contains=int(bool(loc and prior<loc<=first)),threshold=threshold,
                        scores=json.dumps(scores.tolist()),shots=shots*len(points),extra_H=sum(n for _,b in points if b),
                        H_applications=shots*sum(n for _,b in points if b),ancillas=0,
                        prefix_gate_applications=shots*sum(sum(g is not None for g,_ in variant_slots[kind][:i+1]) for i,_ in points)))
    out=res/(tag+'.csv')
    tmp=out.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(out)


if __name__=='__main__':
    res.mkdir(exist_ok=True)
    for family in cfg['families']:
        for n in cfg['widths']:
            if not (res/f'{family}_{n}.csv').exists():
                run(family,n)
    (res/'environment.json').write_text(json.dumps({'platform':platform.platform(),'python':platform.python_version(),
       'versions':{x:version(x) for x in ['mqt.bench','qiskit','qiskit-aer','numpy','scipy','pandas','matplotlib']},
       'run_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
