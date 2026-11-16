#!/usr/bin/env python3
"""Reproduce the supplied gross-only growth diagnostic, with per-shot export.

This is the Fig. 1b fallback, not a new cross-code E2 experiment. Parameters,
sample seeds, selected cohort and time endpoints match research/mechanism/
diag_growth.py. Read-only imports; all saved files belong to the figure bundle.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy
import stim

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"manuscript/figures/data"
sys.path.insert(0,str(ROOT/"research/mechanism"))
from sim import Sim, problem_from_circuit, load_profile


def save_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    start=time.monotonic()
    circuit_path=ROOT/"examples/circuits/bb144_memory_x_p0.004.stim"
    circuit,pb=problem_from_circuit(circuit_path)
    prm=load_profile("bb144")
    det,_=circuit.compile_detector_sampler(seed=11).sample(600,separate_observables=True)
    sim=Sim(pb,prm,mode="bp")
    sim.run(det,150,np.random.default_rng(0))
    selected=np.flatnonzero(sim.active)[:40]
    S=det[selected]
    assert len(S)==40
    print("Selected 40 of 600 shots, elapsed",round(time.monotonic()-start,1),flush=True)
    raw=[];summary=[];T=320
    for gamma in [.02,.05,.1,.15,.2,.3,.4]:
        trace=[]
        sim=Sim(pb,prm,mode="const",gamma0=gamma)
        sim.init(S,np.random.default_rng(1))
        for t in range(T):
            if time.monotonic()-start>240:raise RuntimeError("Short-run wall-clock budget exceeded; no incomplete aggregate is exported")
            sim.step()
            with np.errstate(all="ignore"):
                trace.append(np.where(sim.active,np.log(np.median(np.abs(sim.R),axis=1)),np.nan))
        trace=np.array(trace)
        rate=(trace[T-1]-trace[T//2])/(T-1-T//2)
        eligible=sim.active & np.isfinite(rate)
        v=rate[eligible]
        for j,sid in enumerate(selected):
            raw.append(dict(gamma=gamma,shot_id=int(sid),selected_n=40,active_at320=bool(sim.active[j]),
                            eligible=bool(eligible[j]),log_amplitude_at161=float(trace[160,j]),
                            log_amplitude_at320=float(trace[319,j]),rate=float(rate[j])))
        summary.append(dict(code="gross",gamma=gamma,median=float(np.median(v)),q25=float(np.quantile(v,.25)),
                            q75=float(np.quantile(v,.75)),n=len(v),selected_n=40,
                            precision="full_precision",source="diag_growth.py_reproduced"))
        print(gamma,len(v),np.quantile(v,[.25,.5,.75]).tolist(),"elapsed",round(time.monotonic()-start,1),flush=True)
    save_csv(OUT/"fig1_growth_shots.csv",raw)
    save_csv(OUT/"fig1_growth_reproduced.csv",summary)
    (OUT/"fig1_growth_provenance.json").write_text(json.dumps(dict(
        source="research/mechanism/diag_growth.py",circuit=str(circuit_path.relative_to(ROOT)),
        circuit_sha256=hashlib.sha256(circuit_path.read_bytes()).hexdigest(),
        sim_sha256=hashlib.sha256((ROOT/'research/mechanism/sim.py').read_bytes()).hexdigest(),
        diagnostic_sha256=hashlib.sha256((ROOT/'research/mechanism/diag_growth.py').read_bytes()).hexdigest(),
        extraction_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        profile_sha256=hashlib.sha256((ROOT/'python/tempo_bp/profiles/bb144.json').read_bytes()).hexdigest(),
        selected_shot_ids=selected.tolist(),stim_seed=11,bp_rng_seed=0,uniform_rng_seed=1,
        initial_sample_n=600,bp_selection_iterations=150,selected_n=40,iterations=320,
        rate_start_iteration=161,rate_end_iteration=320,rate_denominator=159,
        amplitude="median(abs(R)) over all variables; active shots only",elapsed_seconds=time.monotonic()-start,
        numpy=np.__version__,scipy=scipy.__version__,stim=stim.__version__),indent=2)+"\n")


if __name__=="__main__":main()
