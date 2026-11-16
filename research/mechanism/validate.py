import sys, time, numpy as np, csv
from sim import *
circuit, pb = problem_from_circuit(ROOT/"examples/circuits/bb144_memory_x_p0.004.stim")
print("M,N,E", pb.M, pb.N, pb.E, "fixed", (~pb.free).sum())
B = int(sys.argv[1]) if len(sys.argv)>1 else 512
T = int(sys.argv[2]) if len(sys.argv)>2 else 1000
det, obs = circuit.compile_detector_sampler(seed=7).sample(B, separate_observables=True)
prm = load_profile("bb144")
budgets=[10,20,50,100,200,500,1000]
ref={}
for r in csv.DictReader(open(ROOT/"data/bb/convergence.csv")):
    if r["n"]=="144": ref[(r["method"],int(r["budget"]))]=float(r["unconverged_rate"])
for mode,key,kw in (("bp","BP",{}),("const","Mem",dict(gamma0=0.15)),("static","SGAM-off",{}),("tempo","SGAM",{})):
    sim = Sim(pb, prm, mode=mode, **kw); rng=np.random.default_rng(1)
    t0=time.time(); out = sim.run(det, T, rng); dt=time.time()-t0
    it=out["iters"]; conv=out["converged"]
    print(mode, "time %.1fs"%dt, "nonfinite", int((~np.isfinite(sim.R)).any(axis=1).sum()))
    for b in budgets:
        if b<=T: print("   budget",b,"unconv sim %.4f"%np.mean(~(conv & (it<=b))), "paper %.4f"%ref[(key,b)])
