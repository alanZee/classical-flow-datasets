"""Architecture-free fixed-protocol single-trajectory generator; no qualification reruns.
Run --help. Defaults to metadata-only; generation requires --output.
"""
import argparse,json,sys,ast,math
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('case');p.add_argument('--split',choices=['train','val','test'],default='train');p.add_argument('--index',type=int,default=0);p.add_argument('--output',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--initial-only',action='store_true');a=p.parse_args()
schema=json.loads((ROOT/'schema.json').read_text());c=next(x for x in schema['cases'] if x['id']==a.case);entry=c['splits'][a.split];seed=entry['trajectory_ids'][a.index];times=np.linspace(entry['time_start'],entry['time_end'],entry['arrays']['times']['shape'][0]);protocol=json.loads((ROOT/'metadata'/a.case/'protocol.json').read_text())
print(json.dumps({'case':a.case,'seed':seed,'frames':len(times),'device':a.device,'initial_only':a.initial_only}))
if a.output is None:sys.exit()
if a.output.exists():raise FileExistsError(a.output)
if a.initial_only:times=times[:1]
if a.case.startswith(('tgv_','channel_')):
 meta=json.loads((ROOT/'metadata'/a.case/'expansion_metadata.json').read_text());co=np.array(meta['full32_IC_parameters'][a.split]['coefficients'][a.index]);
 if a.case.startswith('tgv_'):
  A,px,py=co;x=np.arange(32)*2*np.pi/32;y=x.copy();xx=x[None,:];yy=y[:,None];v=np.stack((np.sin(xx+px)*np.cos(yy+py),-np.cos(xx+px)*np.sin(yy+py)));field=(A*np.exp(-.2*times[:,None,None,None])*v[None]).astype(np.float32)
 else:
  y=np.linspace(0,2,33);x=np.arange(33)*2/33;m=np.arange(1,5);waves=np.sin(m[:,None]*np.pi*y[None,:]/2);rates=.001*(m*np.pi/2)**2;ss=.002*y*(2-y)/(.002);u=ss[None]+(np.exp(-times[:,None]*rates)*co[None])@waves;u[:,[0,-1]]=0;field=np.repeat(u[:,None,:,None],33,axis=-1).astype(np.float32)
else:
 if a.case.startswith('cavity_'):raise SystemExit('Cavity requires original parent-subset workflow; see README. No replacement solver is claimed.')
 import torch
 torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
 sys.path.insert(0,str(ROOT/'generation/as_run/src'))
 from reference.pino_reference import reference,independent_observe,spectral_derivative
 from data.periodic_candidates import initial_vorticity,recover_velocity
 def functions(path,names):
  tree=ast.parse(path.read_text());selected=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]);ns=dict(torch=torch,math=math,np=np);exec(compile(selected,str(path),'exec'),ns);return ns
 code=ROOT/'generation/as_run/src'
 strict=functions(code/'data/generate_periodic_families.py',{'strict'})['strict']
 if a.case=='kolmogorov_small_v1':
  f=functions(code/'reference/generate_kolmogorov_small.py',{'velocity','initial'});w,_=f['initial'](seed);nu=.002;force=4
 else:
  family={'decaying_broadband_ref256_v2':'decaying_broadband_v1','periodic_gaussian_pair_t30_v2':'periodic_gaussian_pair_v1'}.get(a.case,a.case);w,_=initial_vorticity(family,seed);nu=.005;force=0
 receipt=json.loads((ROOT/'metadata'/a.case/'dataset_receipt.json').read_text());n=protocol.get('reference_grid',receipt.get('selected_reference_grid',256));dt=protocol.get('reference_internal_dt',receipt.get('reference_internal_dt',.001));init=independent_observe(w,n)[None].to(a.device)
 with torch.no_grad():uv,_=reference(init,times.tolist(),dt,viscosity=nu,forcing_n=force)
 field=strict(uv.cpu())[0].numpy().astype(np.float32);x=np.arange(64)*2*np.pi/64;y=x.copy()
np.savez_compressed(a.output,velocity=field[None],times=times,trajectory_ids=np.array([seed]),x=x,y=y)
print('WROTE',a.output)
