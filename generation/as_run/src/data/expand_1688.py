"""Expanded independent ICs; preserve oldsplit arrays and reuse fixed teacher/math."""
from pathlib import Path
import os,json,time,hashlib,copy,shutil,traceback
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax_cfd import base as cfd
from wall_jax_advection import closed_advect_van_leer,closed_compatible_pressure_solve
START=time.monotonic();CPU=time.process_time();FUNCS={};COST={};STAGE=Path('results/setup/expand1688_v1');STATE={'status':'STARTING','completed':[]};FUNCS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2))
def guard():
 if time.process_time()-CPU>12*3600 or time.monotonic()-START>8*3600:raise TimeoutError('data12coreh/8wallh guard')
 if shutil.disk_usage('.').free<70*1024**3:raise RuntimeError('free disk70GiB guard')

def reference(n,dt,A,B):
 guard();start=time.monotonic();cpu=time.process_time();key=(n,dt)
 if key not in FUNCS:
  grid=cfd.grids.Grid((n,n),domain=((0,1),(0,1)));bcs=(cfd.boundaries.dirichlet_boundary_conditions(2,((0.,0.),(0.,1.))),cfd.boundaries.dirichlet_boundary_conditions(2))
  def convect(v):return tuple(closed_advect_van_leer(c,v,dt) for c in v)
  step=cfd.equations.semi_implicit_navier_stokes(density=1.,viscosity=.01,dt=dt,grid=grid,convect=convect,pressure_solve=closed_compatible_pressure_solve)
  FUNCS[key]=(grid,bcs,jax.jit(cfd.funcutils.repeated(step,steps=round(.01/dt))))
 grid,bcs,advance=FUNCS[key];x=jnp.linspace(0.,1.,n+1);X=x[:,None];Y=x[None,:];psi=jnp.sin(jnp.pi*X)**2*jnp.sin(jnp.pi*Y)**2*(A+B*jnp.cos(jnp.pi*X));psi=psi.at[0,:].set(0).at[-1,:].set(0).at[:,0].set(0).at[:,-1].set(0)
 v=tuple(b.impose_bc(cfd.grids.GridArray(a,o,grid)) for b,a,o in zip(bcs,((psi[1:,1:]-psi[1:,:-1])*n,-(psi[1:,1:]-psi[:-1,1:])*n),grid.cell_faces))
 samples=[];diagnostics=[];f=n//32;initial_div=float(jnp.max(jnp.abs(cfd.finite_differences.divergence(v).data)))
 for frame in range(501):
  guard()
  if frame:v=advance(v);jax.block_until_ready(v)
  if True:
   u,w=[np.asarray(a.data) for a in v];a=np.stack((u[f-1::f,:].reshape(32,32,f).mean(-1),w[:,f-1::f].reshape(32,f,32).mean(1)))
   div=float(jnp.max(jnp.abs(cfd.finite_differences.divergence(v).data)));normal=max(float(np.abs(u[-1]).max()),float(np.abs(w[:,-1]).max()));cfl=dt*n*(float(np.abs(u).max())+float(np.abs(w).max()));cd=32*((a[0]-np.pad(a[0][:-1],((1,0),(0,0))))+(a[1]-np.pad(a[1][:,:-1],((0,0),(1,0)))))
   if not np.isfinite(a).all() or div>1e-9 or normal!=0 or cfl+.04*dt*n*n>1:raise RuntimeError('FINITE_DIV_NORMAL_OR_COMBINED_EXPLICIT_STABILITY_GATE')
   samples.append(a);diagnostics.append([div,normal,cfl,float(np.abs(cd).max())])
 common=np.stack(samples);final=np.stack([np.asarray(a.data) for a in v]);padded=v[0].bc.pad(v[0].array,1,axis=1);lid=.5*(padded.data[:-1,-2]+padded.data[:-1,-1]);liderr=float(jnp.max(jnp.abs(lid-1)))
 if liderr>1e-12 or initial_div>1e-10 or np.array(diagnostics)[:,3].max()>1e-9:raise RuntimeError('LID_OR_OBSERVATION_DIV_GATE')
 resource=dict(n=n,dt=dt,steps=round(5/dt),frames=501,initial_div=initial_div,lid_error=liderr,divmax=float(np.array(diagnostics)[:,0].max()),common_divmax=float(np.array(diagnostics)[:,3].max()),cflmax=float(np.array(diagnostics)[:,2].max()),diffusion_number=.04*dt*n*n,CPU_body_seconds=time.process_time()-cpu,wall_body_seconds=time.monotonic()-start)
 COST[key]=max(COST.get(key,0.),resource['CPU_body_seconds']);return common,final,np.array(diagnostics),resource
parents=['tgv_small_v1','channel_relaxation_v1','cavity_small_v1/window05_v3'];names=['tgv_1688_v1','channel_relaxation_1688_v1','cavity_window05_1688_v1'];plans=[]
try:
 # Freeze all48 newIDs before any label generation; oldsplit membership unchanged.
 for ci,(parent,name) in enumerate(zip(parents,names)):
  old=Path('0DATA/generated')/parent;root=Path('0DATA/generated')/name;
  if root.exists():
   p=json.loads((root/'protocol.json').read_text());r=json.loads((old/'dataset_receipt.json').read_text());new=p['expansion']['new_IDs'];plans.append((ci,old,root,p,r,new));continue
  root.mkdir(exist_ok=False);p=json.loads((old/'protocol.json').read_text());r=json.loads((old/'dataset_receipt.json').read_text());ids=p.get('split_seed_ids',p.get('IC',{}).get('split_seed_ids'));new={s:list(range(202611100000+(ci+1)*1000+offset,202611100000+(ci+1)*1000+offset+n)) for s,offset,n in [('train',0,8),('val',100,4),('test',200,4)]};merged={s:ids[s]+new[s] for s in ids}
  historical=[]
  for f in Path('0DATA/generated').rglob('protocol*.json'):
   d=json.loads(f.read_text());ii=d.get('split_seed_ids',d.get('IC',{}).get('split_seed_ids',{}));historical+=sum(ii.values(),[]) if isinstance(ii,dict) else []
  assert not set(sum(new.values(),[]))&set(historical)
  assert all(not set(merged[a])&set(merged[b]) for a,b in [('train','val'),('train','test'),('val','test')])
  if 'split_seed_ids' in p:p['split_seed_ids']=merged
  else:p['IC']['split_seed_ids']=merged
  p.update(expansion=dict(parent=str(old),original_IDs=ids,new_IDs=new,original_test='historically evaluated4, not newlyblind',new_test='prefrozen4, no selection byprediction',seed_namespace='rootapproved20261110 ICexpansion'),source_sha256=sha(__file__))
  dump(root/'protocol.json',p);plans.append((ci,old,root,p,r,new))
 dump(STAGE/'frozen_ids.json',{root.name:p['expansion'] for _,_,root,p,_,_ in plans})
 for ci,old,root,p,receipt,new in plans:
  
  if (root/'dataset_receipt.json').exists():
   assert json.loads((root/'dataset_receipt.json').read_text())['status']=='DATASET_READY';print('READY_DATASET_REUSED',root,flush=True);continue
  splits={};coeff_all=[];initial_hashes=[];train=None
  for split in ['train','val','test']:
   guard()
   with np.load(old/(split+'.npz')) as z:base={k:z[k].copy() for k in z.files}
   times=base['times'];fields=[];coeff=[]
   for seed in new[split]:
    guard();rng=np.random.default_rng(seed)
    if ci==0:
     A=rng.uniform(.5,1.5);px,py=rng.uniform(0,2*np.pi,size=2);co=[A,px,py];x=np.arange(32)*2*np.pi/32;y=x[:,None];x=x[None,:];v=np.stack((np.sin(x+px)*np.cos(y+py),-np.cos(x+px)*np.sin(y+py)));field=(A*np.exp(-.2*times[:,None,None,None])*v[None]).astype(np.float32)
    elif ci==1:
     co=rng.uniform(-.1,.1,size=4);y=base['y'];m=np.arange(1,5);waves=np.sin(m[:,None]*np.pi*y[None,:]/2);rates=.001*(m*np.pi/2)**2;ss=.002*y*(2-y)/(2*.001);u=ss[None]+(np.exp(-times[:,None]*rates)*co[None])@waves;u[:,[0,-1]]=0;field=np.repeat(u[:,None,:,None],33,axis=-1).astype(np.float32)
    else:
     A=rng.uniform(.035,.065);B=rng.uniform(-.01,.01);co=[A,B];common,_,diag,res=reference(256,5e-5,A,B);field=np.zeros((501,2,33,33));field[:,0,:32,1:]=common[:,0].transpose(0,2,1);field[:,1,1:,:32]=common[:,1].transpose(0,2,1);STATE.setdefault('cavity_resources',{})[str(seed)]=res
    assert np.isfinite(field).all();fields.append(field);coeff.append(co);STATE['completed'].append(dict(case=root.name,split=split,seed=seed));STATE.update(CPU_seconds=time.process_time()-CPU,wall_seconds=time.monotonic()-START);dump(STAGE/'state.json',STATE);print(json.dumps(STATE['completed'][-1]),flush=True)
   merged=np.concatenate((base['velocity'],np.stack(fields)));assert np.array_equal(merged[:len(base['velocity'])],base['velocity']);allco=np.concatenate((np.asarray(receipt['IC_parameters'][split]) if ci==0 else base['coefficients'],np.array(coeff)))
   coeff_all.extend(allco.tolist());initial_hashes.extend(hashlib.sha256(a[0].tobytes()).hexdigest() for a in merged)
   payload=base;payload.update(velocity=merged,trajectory_ids=np.concatenate((base['trajectory_ids'],np.array(new[split],dtype=np.int64))),coefficients=allco);path=root/(split+'.npz');np.savez_compressed(path,**payload)
   with np.load(path) as z:assert np.array_equal(z['velocity'][:len(base['velocity'])],base['velocity'])
   splits[split]=dict(path=str(path),sha256=sha(path),shape=list(merged.shape),ntraj=len(merged),nIC=len(merged),bytes=path.stat().st_size,original_subset_exact=True)
   if split=='train':train=merged
  assert len(np.unique(np.array(coeff_all),axis=0))==32 and len(set(initial_hashes))==32
  if ci==2:
   mask=np.zeros((2,33,33),bool);mask[0,:32,1:32]=1;mask[1,1:32,:32]=1;scale=float(np.sqrt(np.mean(train[:, :,mask]**2)))
  else:scale=float(np.sqrt(np.mean(train.astype(np.float64)**2)))
  norm=dict(scale=scale,mean_shift=0.,source='train only',definition='common physicalvelocity RMS onoriginalphysicaldomain; cavity1984freefaces only',train_count=16);dump(root/'normalizer_train_only.json',norm)
  report=copy.deepcopy(receipt);report.update(status='DATASET_READY',protocol_sha256=sha(root/'protocol.json'),splits=splits,normalizer=norm,expansion=p['expansion'],test_predictions='NOT_RUN_FOR_NEWTRAINING',original_subset_exact=True,unique_parameters_and_initial_fields=32,resource_receipt=str(STAGE/'resource_final.json'));dump(root/'dataset_receipt.json',report);print('DATASET_READY',root,scale,flush=True)
 STATE['status']='ALL_THREE_1688_READY';dump(STAGE/'state.json',STATE)
except Exception:
 STATE.update(status='STOPPED',exception=traceback.format_exc());dump(STAGE/'state.json',STATE);raise
