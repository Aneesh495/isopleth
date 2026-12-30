from pathlib import Path
import json, math, shutil
import torch
from isopleth.numerics.burgers import Burgers1DSolver, BurgersSolverConfig
from isopleth.viewer.app import ScientificVisualizationBuilder

root=Path(__file__).resolve().parents[1]
out=root/"build-demo";out.mkdir(exist_ok=True)
torch.set_num_threads(1)
cases=[]
for n,nu in [(32,0.01),(64,0.01),(64,0.04)]:
    dx=1/n;dt=0.002
    x=(torch.arange(n,dtype=torch.float64)+0.5)*dx
    u=1.0+0.25*torch.sin(2*math.pi*x)+0.10*torch.cos(4*math.pi*x)
    solver=Burgers1DSolver(BurgersSolverConfig(viscosity=nu))
    frames=[u.clone()]
    for _ in range(30):
        u=solver.step(u,dx=dx,dt=dt)
        frames.append(u.clone())
    payload=ScientificVisualizationBuilder.build_1d_payload(torch.stack(frames),dt=dt)
    checks=[]
    initial=math.fsum(frames[0].tolist())*dx
    for k,(actual,balance) in enumerate(zip(payload.snapshots_1d,payload.conservation_balances,strict=True)):
        values=actual.values_predicted
        assert all(math.isfinite(v) for v in values) and len(values)==n
        mass=math.fsum(values)*dx
        energy=math.fsum(v*v for v in values)*dx/2
        assert abs(balance.mass_total*dx-mass)<1e-13
        assert abs(mass-initial)<1e-12
        assert k==actual.step_index
        if checks: assert energy<=checks[-1]["energy"]+1e-12
        checks.append({"step":k,"time":actual.time,"mass":mass,"energy":energy,"values":values})
    cases.append({"name":f"{n} cells · viscosity {nu:.2f}","n":n,"nu":nu,"dt":dt,"frames":checks,"x":x.tolist(),"source":"Burgers1DSolver.step and ScientificVisualizationBuilder"})
assert len(cases)==3 and all(len(c["frames"])==31 for c in cases)
(out/"native.json").write_text(json.dumps(cases,allow_nan=False),encoding="utf-8")
for path in ["index.html","style.css","app.mjs"]:shutil.copy(root/"pages-viewer"/path,out/path)
print("Actual reference finite-volume solver and existing viewer payload: 93 frames, independent mass/energy checks.")
