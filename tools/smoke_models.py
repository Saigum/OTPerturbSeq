"""Small CPU smoke check for the standalone package; no full data or training."""
from __future__ import annotations
import tempfile
from pathlib import Path
import yaml
import numpy as np
import torch
from otperturbseq.train import build_model, sinkhorn_cost

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
torch.manual_seed(4)
for family in ('transport_potential','no_potential','aido','film','hypernetwork'):
    cfg=yaml.safe_load((ROOT/'configs'/f'{family}.yaml').read_text())
    cfg['model'].update(hidden_dim=16,nhead=4)
    cfg['training'].update(t_iter=1,f_iter=1)
    genes,nperts,batch=8,3,4; zdim=max(16,genes//64)
    tm,pot=build_model(cfg,genes,nperts)
    x=torch.randn(batch,genes); y=torch.randn(batch,genes); q=torch.tensor([1]*batch)
    tm.train(); opt_t=torch.optim.Adam(tm.parameters(),lr=1e-4)
    if pot is not None: opt_f=torch.optim.Adam(pot.parameters(),lr=1e-4)
    pred=tm(torch.cat([x.repeat_interleave(2,0),torch.randn(batch*2,zdim)],dim=1),q.repeat_interleave(2))
    loss=sinkhorn_cost(pred,y)+0.2*(1-torch.nn.functional.cosine_similarity((pred.mean(0)-x.mean(0))[None],(y.mean(0)-x.mean(0))[None]).mean())
    if pot is not None: loss=loss-0.1*pot(pred).mean()
    opt_t.zero_grad();loss.backward();opt_t.step()
    if pot is not None:
        with torch.no_grad(): fake=tm(torch.cat([x.repeat_interleave(2,0),torch.randn(batch*2,zdim)],1),q.repeat_interleave(2))
        critic=pot(fake).mean()-pot(y).mean(); opt_f.zero_grad();critic.backward();opt_f.step()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'state.pt'; torch.save({'transport':tm.state_dict(),'potential':pot.state_dict() if pot else None,'genes':genes,'nperts':nperts,'config':cfg},path)
        saved=torch.load(path,weights_only=False); clone,newpot=build_model(cfg,genes,nperts);clone.load_state_dict(saved['transport'])
        out=clone(torch.cat([x,torch.randn(batch,zdim)],1),q)
        assert out.shape==(batch,genes) and torch.isfinite(out).all()
    print(f'{family}: forward/backward/checkpoint/inference OK; loss={float(loss.detach()):.5f}')
