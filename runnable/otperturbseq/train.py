"""Small standalone OT trainer for H5AD or paired NPZ data."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .models import TransportMap, PotentialNetwork, PotentialNetworkv2, FiLMPotentialNetwork, AIDOCellPotentialNetwork, TransportMapHyperNet

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = (ROOT / 'configs' / 'transport_potential.yaml') if (ROOT / 'configs' / 'transport_potential.yaml').exists() else (PACKAGE_DIR / 'configs' / 'transport_potential.yaml')

def load_data(path: Path):
    load_data.condition_names=None
    load_data.control_mean=None
    if path.suffix == '.npz':
        d=np.load(path,allow_pickle=False); return d['control'].astype('float32'),d['perturbed'].astype('float32'),d['pertnum'].astype('int64')
    import anndata
    a=anndata.read_h5ad(path)
    if 'split' not in a.obs:
        raise ValueError('H5AD requires obs[split] with a train partition. Alternatively create paired NPZ from prepartitioned training data.')
    if 'split' in a.obs:
        keep=np.asarray(a.obs['split'].astype(str)=='train'); a=a[keep].copy()
    x=a.X.toarray() if hasattr(a.X,'toarray') else np.asarray(a.X)
    x=np.asarray(x,dtype=np.float32); conditions=np.asarray(a.obs['condition'].astype(str)); ctrl=conditions=='ctrl'; genes=np.asarray(a.var['gene_name'].astype(str) if 'gene_name' in a.var else a.var_names.astype(str))
    perts=sorted(set(c for c in conditions if c!='ctrl')); ids={p:i for i,p in enumerate(perts)}
    load_data.condition_names=perts
    rows=[]
    for c in perts:
        rows.extend(np.flatnonzero(conditions==c).tolist())
    control_ids=np.flatnonzero(ctrl)
    if not len(control_ids) or not rows:
        raise ValueError('Training partition must contain ctrl cells and at least one perturbed condition.')
    load_data.control_mean=x[control_ids].mean(axis=0)
    control=x[np.random.choice(control_ids,len(rows),replace=True)]
    target=x[rows]; pert_names=conditions[rows]
    return control,target,np.array([ids[p] for p in pert_names],dtype=np.int64)

def sinkhorn_cost(x, y, epsilon=0.05, iterations=25):
    """Debiased entropic Sinkhorn objective used by the source training family."""
    from geomloss import SamplesLoss
    return SamplesLoss(loss="sinkhorn", p=2, blur=epsilon, debias=True, scaling=0.8)(x, y)

def build_model(config, genes, nperts):
    m=config['model']; fam=m.get('family','transport_potential'); h=m.get('hidden_dim',128); heads=m.get('nhead',4); zdim=int(m.get('noise_dim',max(16,genes//64))); input_dim=genes+zdim
    if m.get('use_graph') or m.get('use_latent') or m.get('use_pcnet'):
        raise ValueError('Standalone trainer does not support graph, latent, or PCNet flags; these remain archived experiments, not supported CLI commands.')
    if fam=='no_potential' or m.get('ablate_potential_network'):
        transport=TransportMap(input_dim,h,heads,output_dim=genes,max_num_perts=nperts); return transport,None
    if fam == 'transport_potential':
        transport=TransportMap(input_dim,h,heads,output_dim=genes,max_num_perts=nperts)
        potential=PotentialNetworkv2(genes,h,heads) if m.get('use_cheaper_potential') else PotentialNetwork(genes,h,heads)
    elif fam=='hypernetwork': transport=TransportMapHyperNet(input_dim,h,heads,output_dim=genes,max_num_perts=nperts); potential=PotentialNetwork(genes,h,heads)
    elif fam=='film': transport=TransportMap(input_dim,h,heads,output_dim=genes,max_num_perts=nperts); potential=FiLMPotentialNetwork(genes,h,heads,n_chunks=min(16,genes))
    elif fam=='aido': transport=TransportMap(input_dim,h,heads,output_dim=genes,max_num_perts=nperts); potential=AIDOCellPotentialNetwork(genes,foundation_dim=m.get('foundation_dim',128),head_hidden_dim=h)
    else: raise ValueError(f'Unsupported standalone family: {fam}')
    return transport,potential

def main(argv=None):
    p=argparse.ArgumentParser(description='Train the standalone neural OT transport/potential models')
    p.add_argument('--config',default=str(DEFAULT_CONFIG)); p.add_argument('--check-config',action='store_true'); p.add_argument('--device',default='cpu'); args=p.parse_args(argv)
    import yaml
    config_path=Path(args.config).expanduser().resolve()
    cfg=yaml.safe_load(config_path.read_text())
    if not isinstance(cfg,dict) or any(not isinstance(cfg.get(k),dict) for k in ('data','model','training')):
        p.error('Config must contain model, data, and training mappings.')
    data=cfg['data']; training=cfg['training']; model_cfg=cfg['model']
    if training.get('run_test',False): p.error('run_test is not implemented in the standalone trainer; use the separate evaluator on an explicit test set.')
    if training.get('use_pseudobulk_mse',False): p.error('use_pseudobulk_mse is not implemented in the standalone trainer.')
    if not training.get('use_sinkhorn',True): p.error('standalone trainer currently requires use_sinkhorn: true.')
    if model_cfg.get('conditional_potential',False): p.error('conditional_potential is not implemented in the standalone package; set it false.')
    if model_cfg.get('external_pert_embeddings_path') or model_cfg.get('pert_embeddings_file'): p.error('external perturbation embeddings are not supported by the standalone package.')
    def resolved(v):
        q=Path(v).expanduser(); return q.resolve() if q.is_absolute() else (config_path.parent/q).resolve()
    data_path=resolved(data['h5ad_path'])
    out=resolved(training.get('output_dir','../outputs/default'))
    if model_cfg.get('family','transport_potential') not in ('transport_potential','no_potential','film','aido','hypernetwork'):
        p.error('Unknown model family.')
    if model_cfg.get('use_graph') or model_cfg.get('use_latent') or model_cfg.get('use_pcnet') or training.get('use_gene_ontology'):
        p.error('Graph, latent, PCNet and GO paths are archival only.')
    for key in ('num_steps','num_epochs','batch_size','t_iter','f_iter'):
        if int(training.get(key,1))<1: p.error(key+' must be positive.')
    if int(model_cfg.get('z_size',4))<1: p.error('z_size must be positive.')
    if int(model_cfg.get('noise_dim',16))<1: p.error('noise_dim must be positive.')
    hidden=int(model_cfg.get('hidden_dim',128)); heads=int(model_cfg.get('nhead',4))
    if heads<1 or hidden<8 or hidden%heads: p.error('hidden_dim must be at least 8 and divisible by nhead.')
    if model_cfg.get('family')=='hypernetwork' and hidden%8: p.error('Historical hypernetwork base attention requires hidden_dim divisible by 8.')
    if args.check_config:
        print(json.dumps({'model':model_cfg.get('family','transport_potential'),'data':str(data_path),'output':str(out)},indent=2)); return 0
    if not data_path.exists(): p.error(f'data file not found: {data_path}')
    torch.manual_seed(int(cfg.get('seed',0))); np.random.seed(int(cfg.get('seed',0)))
    x,y,pert=load_data(data_path); device=torch.device(args.device)
    x=torch.tensor(x,device=device); y=torch.tensor(y,device=device); pert=torch.tensor(pert,device=device)
    if x.ndim!=2 or y.shape!=x.shape or pert.ndim!=1 or len(pert)!=len(x) or not len(x):
        p.error('Data requires nonempty matching 2D control/perturbed arrays and one perturbation ID per row.')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or torch.any(pert<0):
        p.error('Data must have finite expression values and nonnegative perturbation IDs.')
    nperts=int(pert.max().item()+1); tm,pot=build_model(cfg,x.shape[1],nperts); tm.to(device); pot.to(device) if pot is not None else None
    opt_t=torch.optim.AdamW(tm.parameters(),lr=float(training.get('lr_transport',1e-4)),weight_decay=float(training.get('weight_decay',0)))
    opt_f=torch.optim.AdamW(pot.parameters(),lr=float(training.get('lr_potential',1e-4)),weight_decay=float(training.get('weight_decay',0))) if pot is not None else None
    steps=int(training.get('num_steps',200)); batch=int(training.get('batch_size',16)); epochs=int(training.get('num_epochs',1)); groups=torch.unique(pert)
    supplied_mean=getattr(load_data,'control_mean',None)
    global_control_mean=torch.as_tensor(supplied_mean,device=device) if supplied_mean is not None else x.mean(0)
    tm.train(); pot.train() if pot is not None else None
    for epoch in range(epochs):
        losses=[]
        for _ in range(steps):
            # Original OT loop samples a homogeneous perturbation group per batch.
            group=groups[torch.randint(len(groups),(1,),device=device)].item(); pool=torch.nonzero(pert==group).flatten(); idx=pool[torch.randint(len(pool),(min(batch,len(pool)),),device=device)]; xb=x[idx]; yb=y[idx]; qb=pert[idx]
            # T update: source-aligned entropic OT and directional penalty, with critic frozen.
            if pot is not None:
                for param in pot.parameters(): param.requires_grad_(False)
            for param in tm.parameters(): param.requires_grad_(True)
            for _t in range(int(training.get('t_iter',1))):
                opt_t.zero_grad(set_to_none=True); zdim=int(model_cfg.get('noise_dim',max(16,x.shape[1]//64))); draws=int(model_cfg.get('z_size',4)); xrep=xb.repeat_interleave(draws,0); qrep=qb.repeat_interleave(draws); pred=tm(torch.cat([xrep,torch.randn(len(xrep),zdim,device=device)],dim=1),qrep)
                ot=sinkhorn_cost(pred,yb,epsilon=float(training.get('sinkhorn_epsilon',0.05)))
                delta_pred=pred.mean(0)-global_control_mean; delta_true=yb.mean(0)-global_control_mean; direction=1.0-torch.nn.functional.cosine_similarity(delta_pred[None,:],delta_true[None,:],dim=1,eps=1e-8).mean()
                loss_t=ot+float(training.get('lambda_directionality',0.2))*direction-(float(training.get('gamma',0.1))*pot(pred).mean() if pot is not None else 0.0)
                if not torch.isfinite(loss_t): raise ValueError('Non-finite transport loss.')
                loss_t.backward();torch.nn.utils.clip_grad_norm_(tm.parameters(),1.0);opt_t.step()
            # f update: source critic objective, with generated samples detached.
            for param in tm.parameters(): param.requires_grad_(False)
            if pot is not None:
                for param in pot.parameters(): param.requires_grad_(True)
            for _f in range(int(training.get('f_iter',1)) if pot is not None else 0):
                opt_f.zero_grad(set_to_none=True)
                with torch.no_grad(): fake=tm(torch.cat([xb.repeat_interleave(draws,0),torch.randn(len(xb)*draws,zdim,device=device)],dim=1),qb.repeat_interleave(draws))
                real_score=pot(yb);fake_score=pot(fake)
                drift=0.5*(real_score.square().mean()+fake_score.square().mean())
                loss_f=fake_score.mean()-real_score.mean()+float(training.get('critic_drift',0.0))*drift
                loss_f.backward();torch.nn.utils.clip_grad_norm_(pot.parameters(),1.0);opt_f.step()
            losses.append(float(loss_t.detach()))
        print(f'epoch {epoch+1}/{epochs} L_T={np.mean(losses):.6g} L_f={float(loss_f.detach()) if pot is not None else 0.0:.6g}')
    for param in tm.parameters(): param.requires_grad_(True)
    out.mkdir(parents=True,exist_ok=True); torch.save({'transport':tm.state_dict(),'potential':pot.state_dict() if pot is not None else None,'genes':x.shape[1],'nperts':nperts,'config':cfg,'data_path':str(data_path),'condition_names':getattr(load_data,'condition_names',None)},out/'checkpoint.pt')
    return 0

if __name__=='__main__': raise SystemExit(main())
