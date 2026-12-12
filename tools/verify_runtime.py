"""Verify portable model, packaging and CLI behavior on small synthetic CPU data."""
from __future__ import annotations
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--installed-dir', type=Path, help='Test this pip --target installation instead of the source package')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
package_dir = args.installed_dir.resolve() if args.installed_dir else root / 'runnable'
sys.path.insert(0, str(package_dir))
import numpy as np
import torch
import yaml
import anndata as ad
import pandas as pd
from otperturbseq.train import build_model, load_data

torch.set_num_threads(1)
errors = []
checks = []
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(package_dir))

def check_command(arguments, cwd, expect_success=True):
    command = [sys.executable, *arguments]
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if bool(result.returncode == 0) != expect_success:
        raise AssertionError(f'{command}: {result.returncode}\n{result.stdout}\n{result.stderr}')
    return result.stdout

try:
    models_path = package_dir / 'otperturbseq/models.py'
    packaged = {n.name: n for n in ast.parse(models_path.read_text()).body if isinstance(n, ast.ClassDef)}
    original = {n.name: n for n in ast.parse((root/'snapshots/code/src/neural_ot/models.py').read_text()).body if isinstance(n, ast.ClassDef)}
    for name, node in packaged.items():
        assert name in original and ast.dump(node) == ast.dump(original[name]), name
        assert not any(term in name.lower() for term in ('retrieval','entmax','c0ta','tar_model'))
    for p in (package_dir/'otperturbseq').rglob('*.py'):
        assert 'DistributedscNOT' not in p.read_text(), p
        assert 'snapshots/' not in p.read_text(), p
    checks.append({'check':'standalone original model definitions and import isolation','classes':list(packaged)})

    with tempfile.TemporaryDirectory(prefix='otperturbseq-verify-') as temp:
        tmp = Path(temp)
        check_command(['-m','otperturbseq.train','--help'], tmp)
        check_command(['-m','otperturbseq.evaluate','--help'], tmp)
        check_command(['-m','otperturbseq.train','--check-config'], tmp)
        for config_path in sorted((root/'configs').glob('*.yaml')):
            printed = json.loads(check_command(['-m','otperturbseq.train','--check-config','--config',str(config_path)],tmp))
            assert printed['data'] == str(root/'inputs/datasets/adamson.h5ad')
            assert printed['output'] == str(root/'outputs'/config_path.stem)
        checks.append({'check':'installed CLI help, packaged default and all config loading from separate cwd','passed':True})

        rng = np.random.default_rng(23)
        control = rng.normal(size=(8,8)).astype('float32')
        perturbed = control + np.repeat(np.array([.2,-.3], dtype='float32'),4)[:,None]
        ids = np.repeat(np.arange(2),4).astype('int64')
        np.savez(tmp/'tiny.npz', control=control, perturbed=perturbed, pertnum=ids)
        np.save(tmp/'control.npy',control)
        np.save(tmp/'ids.npy',ids)
        for config_path in sorted((root/'configs').glob('*.yaml')):
            name = config_path.stem
            cfg = yaml.safe_load(config_path.read_text())
            cfg['model'].update(hidden_dim=16, nhead=4, z_size=2, noise_dim=3)
            cfg['training'].update(num_steps=1, num_epochs=1, batch_size=2, t_iter=1, f_iter=1, output_dir='runs/'+name)
            cfg['data']['h5ad_path']='tiny.npz'
            path = tmp/(name+'.yaml')
            path.write_text(yaml.safe_dump(cfg))
            output = check_command(['-m','otperturbseq.train','--config',str(path),'--device','cpu'], '/tmp')
            ckpath = tmp/'runs'/name/'checkpoint.pt'
            assert ckpath.is_file(), ckpath
            ck = torch.load(ckpath, map_location='cpu', weights_only=False)
            tm,pot = build_model(ck['config'],ck['genes'],ck['nperts'])
            clone,clone_pot = build_model(ck['config'],ck['genes'],ck['nperts'])
            for m in (tm,clone):
                m.load_state_dict(ck['transport']); m.eval()
            xz=torch.cat([torch.from_numpy(control),torch.randn(8,3)],1)
            q=torch.from_numpy(ids)
            with torch.no_grad():
                random_state=torch.random.get_rng_state()
                pred=tm(xz,q)
                # The historical hypernetwork draws token noise even in eval mode.
                torch.random.set_rng_state(random_state)
                restored=clone(xz,q)
                torch.testing.assert_close(pred,restored,rtol=0,atol=0)
                assert torch.isfinite(pred).all()
                if pot is not None:
                    for m in (pot,clone_pot):
                        m.load_state_dict(ck['potential']); m.eval()
                    torch.testing.assert_close(pot(pred),clone_pot(pred),rtol=0,atol=0)
            # Fresh-process predictions also exercise checkpoint config and noise_dim.
            common=['-m','otperturbseq.evaluate','--checkpoint',str(ckpath),'--control-npy',str(tmp/'control.npy'),'--pertnum-npy',str(tmp/'ids.npy'),'--seed','7']
            for suffix in ('first','second'):
                check_command(common+['--output',str(tmp/(name+'-'+suffix+'.npy'))],'/tmp')
            first=np.load(tmp/(name+'-first.npy')); second=np.load(tmp/(name+'-second.npy'))
            assert first.shape==(8,8) and np.isfinite(first).all()
            np.testing.assert_array_equal(first,second)
            checks.append({'check':'synthetic alternating fit/backward, transport+potential state round trip and deterministic fresh-process inference','family':name,'training_log':output.strip(),'passed':True})

        # Adapter partition selection must exclude validation/test values.
        a=ad.AnnData(np.array([[0.]*8,[1.]*8,[2.]*8,[3.]*8,[9999.]*8,[9999.]*8],dtype='float32'))
        a.obs['condition']=['ctrl','ctrl','A+ctrl','B+ctrl','ctrl','A+ctrl']
        a.obs['split']=['train','train','train','train','test','val']
        a.write_h5ad(tmp/'partitioned.h5ad')
        x,y,q=load_data(tmp/'partitioned.h5ad')
        assert x.shape==y.shape==(2,8) and x.max()<10 and y.max()<10
        assert load_data.condition_names==['A+ctrl','B+ctrl']
        del a.obs['split']; a.write_h5ad(tmp/'unsplit.h5ad')
        try: load_data(tmp/'unsplit.h5ad')
        except ValueError: pass
        else: raise AssertionError('Unsplit H5AD accepted')
        checks.append({'check':'H5AD train partition selection, condition mapping and unsplit-input rejection','passed':True})

        cfg['model']['conditional_potential']=True
        path.write_text(yaml.safe_dump(cfg))
        check_command(['-m','otperturbseq.train','--config',str(path),'--check-config'],tmp,expect_success=False)
        checks.append({'check':'unsupported conditional potential rejected','passed':True})
except Exception as exc:
    errors.append(f'{type(exc).__name__}: {exc}')

report={'passed':not errors,'python':sys.version.split()[0],'torch':torch.__version__,'device':'cpu','package_dir':str(package_dir),'checks':checks,'errors':errors,'scope':'Synthetic data only; no full training, historical metric recomputation or dataset-level reproduction.'}
(root/'provenance/verification_runtime.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
raise SystemExit(int(bool(errors)))
