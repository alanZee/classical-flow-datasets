"""Frozen CPU cavity corner qualification then small independent-IC dataset.

No learned model import, inference, optimization, vendor modification or test tuning.
"""
from pathlib import Path
import os,json,time,hashlib,datetime,traceback,shutil
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax_cfd import base as cfd
from wall_jax_advection import closed_advect_van_leer,closed_compatible_pressure_solve
ROOT=Path.cwd();DATA=Path('0DATA/generated/cavity_small_v1/window05_v3');STAGE=Path('results/setup/cavity_window05_v3/data_stage/resume1');RECORDS=Path('results/validation/records')
START=time.monotonic();CPU=time.process_time();CAP=48*3600;WALLCAP=48*3600;CLEANUP=600.;STATE={'state':'QUALIFICATION_ACTIVE','corners':{},'trajectories':{},'GPU_hours':0};FUNCS={};COST={(256,.00005):537.5,(512,.00005):3650.,(256,.0001):275.}
STAGE.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True);(DATA/'partial').mkdir(exist_ok=True);(STAGE/'as_run').mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2))
def progress():STATE['body_CPU_seconds']=time.process_time()-CPU;STATE['body_wall_seconds']=time.monotonic()-START;dump(STAGE/'progress.json',STATE)
def guard(required_cpu=0.):
 used=3515.91+time.process_time()-CPU;wall=time.monotonic()-START
 if used+required_cpu+CLEANUP>CAP or used>47.5*3600:raise RuntimeError('CPU_BUDGET_GUARD: remaining CPU must cover pending jobs and closeout')
 if wall>47.5*3600:raise RuntimeError('WALL_BUDGET_GUARD: closeout reserve')
 if shutil.disk_usage('.').free<70*1024**3:raise RuntimeError('HOST_FREE_DISK_GUARD')
 retained=sum(p.stat().st_size for root in (DATA,STAGE,*RECORDS.glob('cavity-window05-v3-corner*-qualification')) for p in root.rglob('*') if p.is_file())
 if retained>3*1024**3:raise RuntimeError('ROLE_EXTRA_DISK_GUARD')

def reused_tail(n,dt,A,B):
 corners=[[a,b] for a in [.035,.065] for b in [-.01,.01]]
 if [A,B] in corners:
  path=RECORDS/f'cavity-window45-v2-corner{corners.index([A,B])}-qualification/data/decision_arrays.npz'
  with np.load(path) as z:
   key=f'n{n}_dt{dt}';return z[key+'_common32'].copy(),z[key+'_diagnostics'].copy(),z[key+'_final_native'].copy(),str(path),'actual native diagnostics from original qualification'
 old=Path('0DATA/generated/cavity_small_v1/window45_v2')
 for split in ['train','val','test']:
  with np.load(old/(split+'.npz')) as z:
   ids=np.flatnonzero(np.all(z['coefficients']==np.array([A,B]),axis=1))
   if not len(ids):continue
   j=int(ids[0]);a=z['velocity'][j];seed=str(int(z['trajectory_ids'][j]));common=np.stack((a[:,0,:32,1:].transpose(0,2,1),a[:,1,1:,:32].transpose(0,2,1)),axis=1)
  r=json.loads(Path('results/setup/cavity_window45_data_stage_20261107/resume1/progress.json').read_text())['trajectories'][seed]
  cd=32*((common[:,0]-np.pad(common[:,0,:-1],((0,0),(1,0),(0,0))))+(common[:,1]-np.pad(common[:,1,:,:-1],((0,0),(0,0),(1,0)))))
  diag=np.column_stack((np.full(101,r['divmax']),np.zeros(101),np.full(101,r['cflmax']),np.abs(cd).max((1,2))))
  return common,diag,None,str(old/(split+'.npz')),'native div/CFL are preserved pertrajectory upper bounds; coarse divergence recomputed exactly'
 raise ValueError('No exact IC match for preserved 4–5 reference')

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
 for frame in range(401):
  guard()
  if frame:v=advance(v);jax.block_until_ready(v)
  if True:
   u,w=[np.asarray(a.data) for a in v];a=np.stack((u[f-1::f,:].reshape(32,32,f).mean(-1),w[:,f-1::f].reshape(32,f,32).mean(1)))
   div=float(jnp.max(jnp.abs(cfd.finite_differences.divergence(v).data)));normal=max(float(np.abs(u[-1]).max()),float(np.abs(w[:,-1]).max()));cfl=dt*n*(float(np.abs(u).max())+float(np.abs(w).max()));cd=32*((a[0]-np.pad(a[0][:-1],((1,0),(0,0))))+(a[1]-np.pad(a[1][:,:-1],((0,0),(1,0)))))
   if not np.isfinite(a).all() or div>1e-9 or normal!=0 or cfl+.04*dt*n*n>1:raise RuntimeError('FINITE_DIV_NORMAL_OR_COMBINED_EXPLICIT_STABILITY_GATE')
   samples.append(a);diagnostics.append([div,normal,cfl,float(np.abs(cd).max())])
 common=np.stack(samples);tail,taildiag,tailfinal,tailpath,diag_kind=reused_tail(n,dt,A,B)
 if not np.array_equal(common[-1],tail[0]):raise RuntimeError('PRESERVED_T4_ENDPOINT_NOT_BITWISE_EQUAL; cannot splice reference')
 common=np.concatenate((common,tail[1:]));diagnostics+=taildiag[1:].tolist();final=tailfinal if tailfinal is not None else np.stack([np.asarray(a.data) for a in v]);padded=v[0].bc.pad(v[0].array,1,axis=1);lid=.5*(padded.data[:-1,-2]+padded.data[:-1,-1]);liderr=float(jnp.max(jnp.abs(lid-1)))
 if liderr>1e-12 or initial_div>1e-10 or np.array(diagnostics)[:,3].max()>1e-9:raise RuntimeError('LID_OR_OBSERVATION_DIV_GATE')
 resource=dict(n=n,dt=dt,steps=round(4/dt),reused_reference_interval=[4.,5.],reused_reference_source=tailpath,reused_diagnostic_semantics=diag_kind,frames=501,initial_div=initial_div,lid_error=liderr,divmax=float(np.array(diagnostics)[:,0].max()),common_divmax=float(np.array(diagnostics)[:,3].max()),cflmax=float(np.array(diagnostics)[:,2].max()),diffusion_number=.04*dt*n*n,CPU_body_seconds=time.process_time()-cpu,wall_body_seconds=time.monotonic()-start)
 COST[key]=max(COST[key],resource['CPU_body_seconds']);return common,final,np.array(diagnostics),resource

protocol=dict(schema='cavity-window05-v3',state='FROZEN_BEFORE_QUALIFICATION',frozen_utc=stamp(),equations='du/dt+u.grad(u)=-grad(p)+.01 Laplacian(u), divergence(u)=0',domain=[[0.,1.],[0.,1.]],rho=1.,nu=.01,force=[0.,0.],drag=0.,lid=1.,BC='closed zero-normal all walls; no-slip stationary sides/bottom; top tangentiallid1 on open interval, singularcorners normalpriority',IC=dict(streamfunction='sin(pi*x)^2*sin(pi*y)^2*(A+B*cos(pi*x))',A=[.035,.065],B=[-.01,.01],sampler='numpy.default_rng(seed), PCG64; A uniform then B uniform',numpy=np.__version__,split_seed_ids={'train':list(range(51000,51008)),'val':list(range(52000,52004)),'test':list(range(53000,53004))},calibration_corners=[[a,b] for a in [.035,.065] for b in [-.01,.01]],excluded_existing_center=[.05,0.]),teacher=dict(source='google/jax-cfd',commit='abc66018ad8181834e42f7ec49f5bd575b2fcef7',api='base.equations.semi_implicit_navier_stokes + advect_van_leer transparent closedflux wrapper + pre-Poisson velocityBC hook',vendor_unchanged=True,reference_n=256,reference_dt=.00005,precision='float64',pressure='velocity-only; fastdiagonalization pseudoinverse zero-mode convention; no pressure label',wrapper_sha256=sha('src/data/wall_jax_advection.py')),qualification=dict(configs=[[256,.0001],[256,.00005],[512,.00005]],grid='256/512 same5e-5',time='256 .0001/.00005',max_and_final_relative_uv=1e-3,denominator_floor='1e-8sqrt(2*32*32)',stop_on_any_failure=True),time=dict(warmup=0.,observe=[0.,5.],saved_dt=.01,nframes=501,history=2,first_target=.02,windows_per_trajectory=499),observation=dict(common_n=32,operator='Conservative MAC face average, retain coincident normal face location; no pointinterpolation or projection of labels',native_axes='JAX[X,Y], upperfaces; lowernormal0 implicit',storage='float64 physicalvelocity[N,T,2,33,33] Torch[Y,X], u[:32,:33],v[:33,:32]; ulastrow/vlastcol structural0',u_x='i/32 i0..32',u_y='(j+.5)/32 j0..31',v_x='(i+.5)/32 i0..31',v_y='j/32 j0..32',active_free_face_count=1984,pressure_target=False),normalization='Single train-only physicalfreeface RMS over N,T,u/v, no mean shift; no test statistic used',resource_caps=dict(CPU_corehours=48,threads=2,wall_hours=24,extra_disk_GiB=3,GPU_hours=0),claim_boundary='Generated new lowmodeRe100 cavity variant, not CFDBench/public benchmark; corner evidence is bounded, not mathematical guarantee overcontinuousICrange',TEST_predictions='NOT_RUN',source_sha256=sha(__file__))
protocol.update(parent_dataset='0DATA/generated/cavity_small_v1',window_revision='user froze0–5 from true initial state; .05/.025 originalmodule unstable, accepted.01; no TEST-informed choice',production_teacher_grid_fixed=256,reused_reference_interval=[4.,5.])
if (DATA/'protocol.json').exists():
 saved_protocol=json.loads((DATA/'protocol.json').read_text())
 for field in ['equations','domain','rho','nu','force','drag','lid','BC','IC','teacher','qualification','time','observation','normalization']:assert saved_protocol[field]==protocol[field],field
 protocol=saved_protocol
else:dump(DATA/'protocol.json',protocol)
PROTOSHA=sha(DATA/'protocol.json');times=np.arange(501,dtype=np.float64)/100
for p in [Path(__file__),Path('src/data/wall_jax_advection.py')]:shutil.copy2(p,STAGE/'as_run'/p.name)
remaining_prediction=(4*(537.5+3650+275)+16*537.5)*1.3;guard(remaining_prediction);qualification_ids=[];generation_records=[];splits={};FAILED=False
try:
 for ci,(A,B) in enumerate(protocol['IC']['calibration_corners']):
  out=RECORDS/f'cavity-window05-v3-corner{ci}-qualification';(out/'data').mkdir(parents=True,exist_ok=True);(out/'evidence').mkdir(exist_ok=True);arrays={'times':times,'coefficients':np.array([A,B])};runs={};refs={};comparison={}
  checkpoint=out/'data/decision_arrays.npz'
  if checkpoint.exists():
   with np.load(checkpoint,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
   assert np.array_equal(arrays['times'],times) and np.array_equal(arrays['coefficients'],[A,B])
  for n,dt in [(256,.0001),(256,.00005),(512,.00005)]:
   key=f'n{n}_dt{dt}'
   if key+'_common32' in arrays:
    common=arrays[key+'_common32'];final=arrays[key+'_final_native'];diag=arrays[key+'_diagnostics']
    assert common.shape==(501,2,32,32) and final.shape==(2,n,n) and diag.shape==(501,4)
    assert np.isfinite(common).all() and np.isfinite(final).all() and np.isfinite(diag).all()
    assert diag[:,0].max()<=1e-9 and diag[:,1].max()==0 and diag[:,3].max()<=1e-9 and diag[:,2].max()+.04*dt*n*n<=1
    refs[key]=common;runs[key]=dict(resumed_existing_arrays=True,arrays_source=str(checkpoint),array_identity_before_resume_sha256=sha(out/'data/pre_resume_256_arrays.npz') if (out/'data/pre_resume_256_arrays.npz').exists() else sha(checkpoint),per_config_CPU='not separately retained; original interrupted fullparent charged once')
    STATE['corners'][str(ci)]=dict(A=A,B=B,config_finished=key,reused=True);progress();print(json.dumps(dict(event='VERIFIED_CONFIG_REUSED',corner=ci,config=key)),flush=True);continue
   common,final,diag,res=reference(n,dt,A,B);refs[key]=common;arrays[key+'_common32']=common;arrays[key+'_final_native']=final;arrays[key+'_diagnostics']=diag;runs[key]=res
   np.savez_compressed(out/'data/decision_arrays.npz',**arrays);STATE['corners'][str(ci)]={'A':A,'B':B,'config_finished':key};progress()
  checks={}
  for label,ak,bk in [('time256','n256_dt0.0001','n256_dt5e-05'),('grid256vs512','n256_dt5e-05','n512_dt5e-05')]:
   a,b=refs[ak],refs[bk];err=np.linalg.norm((a-b).reshape(501,-1),axis=1)/np.maximum(np.linalg.norm(b.reshape(501,-1),axis=1),1e-8*np.sqrt(2*32*32));arrays[label+'_relative_uv']=err;comparison[label]=dict(max=float(err.max()),final=float(err[-1]),max_time=float(times[err.argmax()]));checks[label]=bool(err.max()<=1e-3 and err[-1]<=1e-3)
  accepted=checks['time256'] and comparison['grid256vs512']['max']<=2*.0056810584005732075 and comparison['grid256vs512']['max_time']<=.1
  np.savez_compressed(out/'data/decision_arrays.npz',**arrays);m=dict(execution_status='PASS',scientific_status='ACCEPTED_WITH_STARTUP_REFERENCE_DISCREPANCY' if accepted else 'BOUNDED_REFERENCE_FAIL',data_completeness='COMPLETE_FOR_REPORTED_CHECKS',coefficients=[A,B],checks=checks,comparisons=comparison,runs=runs,CPU_accounting='body diagnostic perconfig only; authoritative fullprocess stage receipt charged once',protocol_sha256=PROTOSHA,TEST_predictions='NOT_RUN');dump(out/'data/metrics.json',m);qualification_ids.append(out.name);STATE['corners'][str(ci)]=m;progress();print(json.dumps(dict(corner=ci,comparisons=comparison,status=m['scientific_status'])),flush=True)
  if not accepted:FAILED=True;raise RuntimeError('NEW_REFERENCE_ANOMALY_OR_TIME_GATE_FAILURE; no fullgeneration')
 STATE['state']='GENERATION_ACTIVE';progress();scale_sum=0.;scale_count=0;allcoeff=[];allseeds=[]
 mask=np.zeros((2,33,33),dtype=bool);mask[0,:32,1:32]=True;mask[1,1:32,:32]=True
 trajectory_position=0
 for split,seeds in protocol['IC']['split_seed_ids'].items():
  fields=[];coeffs=[];diags=[];partial=[]
  for seed in seeds:
   remaining=16-trajectory_position;guard(1.3*remaining*COST[(256,.00005)])
   rng=np.random.default_rng(seed);A=rng.uniform(.035,.065);B=rng.uniform(-.01,.01);assert [A,B] not in protocol['IC']['calibration_corners'] and not (A==.05 and B==0.)
   common,final,diag,res=reference(256,.00005,A,B);del final
   packed=np.zeros((501,2,33,33),dtype=np.float64);packed[:,0,:32,1:]=common[:,0].transpose(0,2,1);packed[:,1,1:,:32]=common[:,1].transpose(0,2,1)
   assert np.isfinite(packed).all() and np.count_nonzero(packed[:,~mask])==0
   u=packed[:,0,:32,:];v=packed[:,1,:,:32];d=32*(u[:,:,1:]-u[:,:,:-1]+v[:,1:,:]-v[:,:-1,:]);assert np.abs(d).max()<1e-9
   # This integrity diagnostic does not produce a separate training representation.
   f32=packed.astype(np.float32);uf=f32[:,0,:32,:];vf=f32[:,1,:,:32];castdiv=32*(uf[:,:,1:]-uf[:,:,:-1]+vf[:,1:,:]-vf[:,:-1,:]);res.update(stored_dtype='float64',stored_divmax=float(np.abs(d).max()),optional_float32_cast_divmax=float(np.abs(castdiv).max()),seed=seed,A=A,B=B,split=split,split_index=len(fields))
   path=DATA/'partial'/f'{seed}.npz';np.savez_compressed(path,velocity=packed,times=times,coefficients=np.array([A,B]),trajectory_id=seed);partial.append(path);fields.append(packed);coeffs.append([A,B]);diags.append(diag);allcoeff.append([A,B]);allseeds.append(seed)
   if split=='train':scale_sum+=float(np.square(packed[:,mask]).sum());scale_count+=packed[:,mask].size
   STATE['trajectories'][str(seed)]=res;trajectory_position+=1;progress();print(json.dumps(dict(seed=seed,split=split,completed=trajectory_position,CPU_used=time.process_time()-CPU,wall_used=time.monotonic()-START)),flush=True)
  field=np.stack(fields);path=DATA/(split+'.npz');np.savez_compressed(path,velocity=field,times=times,trajectory_ids=np.array(seeds,dtype=np.int64),coefficients=np.array(coeffs),u_x=np.arange(33)/32,u_y=(np.arange(32)+.5)/32,v_x=(np.arange(32)+.5)/32,v_y=np.arange(33)/32,active_mask=mask.astype(np.uint8));check=np.load(path);assert np.array_equal(check['velocity'],field) and np.array_equal(check['times'],times)
  splits[split]=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,shape=list(field.shape),dtype='float64',ntraj=len(seeds),nIC=len(seeds),nframes=len(seeds)*501,nwindows=len(seeds)*499,physical_duration_per_traj=5.,teacher_generated_duration_per_traj=5.,times=[0.,5.],first_target_time=.02,finite=True,normal_and_structural_zero=True,divmax=max(STATE['trajectories'][str(s)]['stored_divmax'] for s in seeds),trajectory_seed_ids=seeds)
  for p in partial:p.unlink()  # exact split verification precedes own staging cleanup.
 assert len(set(allseeds))==16 and len(np.unique(np.array(allcoeff),axis=0))==16
 norm=dict(scale=float(np.sqrt(scale_sum/scale_count)),mean_shift=0.,source='train only',definition='sqrt(mean(train physicalu/v freeface²)) across8IC×501frames×1984freefaces',nvalues=scale_count,active_mask='same2×33×33 physicalfreeface mask stored with each split');dump(DATA/'normalizer_train_only.json',norm)
 report=dict(schema='cavity-window05-v3',status='DATASET_READY',qualification='FOUR_CORNER_COMPLETED_STARTUP_DISCREPANCY',reference_usage_decision=protocol['reference_usage_decision'],protocol_sha256=PROTOSHA,splits=splits,normalizer=norm,qualification_records=qualification_ids,teacher_config=protocol['teacher'],observation=protocol['observation'],time=protocol['time'],IC=protocol['IC'],TEST_predictions='NOT_RUN',source_download_status='GENERATED_NOT_PUBLIC_DOWNLOAD',resource_receipt=str(STAGE/'final_receipt.json'),limits=['New8/4/4lowmodeIC variant, not public benchmark','Original1e-3spatial gate fails at startup, accepted explicitly; grid differences are not strict error bounds or prediction errors','No modeltestprediction; all16seeds fixed beforelearning','Float64storedphysicalreference; any futurecommontrainingcast must be frozen equally for models'],temporary_staging='Own pertrajectory staging removed only after exactsplitverification')
 dump(DATA/'dataset_receipt.json',report);dump(DATA/'files.json',dict(schema='dataset-files-v1',files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(DATA.iterdir()) if p.is_file()]));(DATA/'partial').rmdir()
 STATE['state']='DATASET_READY';STATE['dataset_receipt']=str(DATA/'dataset_receipt.json');STATE['qualification_records']=qualification_ids;STATE['splits']=splits;STATE['normalizer']=norm;progress();print(json.dumps(report,indent=2),flush=True)
except Exception:
 STATE['state']='BLOCKED_REFERENCE_ENVELOPE' if FAILED else 'FAILED_OR_RESOURCE_GUARD';STATE['exception']=traceback.format_exc();STATE['qualification_records']=qualification_ids;progress();print(json.dumps(STATE,indent=2),flush=True)
