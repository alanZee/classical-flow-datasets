"""Finite three-family qualification+generation. Requires explicit --execute and GPU lease."""
from pathlib import Path
import argparse,json,hashlib,math,time,os,traceback
import numpy as np
import torch
from reference.pino_reference import reference,independent_observe,spectral_derivative
from data.periodic_candidates import initial_vorticity,recover_velocity
from physics.periodic import build_lapon
ROOT=Path(__file__).resolve().parents[2]
STAGE=ROOT/'configs/data_next/pair_t30_v2_stage.json'
S=json.loads(STAGE.read_text())
P=json.loads((ROOT/'configs/data_next/pair_t30_v2_family.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strict(field,n=64):
 h,w=field.shape[-2:];hat=torch.fft.fft2(field,norm='forward')
 ky=torch.fft.fftfreq(h,d=1/h).long();kx=torch.fft.fftfreq(w,d=1/w).long()
 iy=torch.where(ky.abs()<n//2)[0];ix=torch.where(kx.abs()<n//2)[0]
 idx=((ky[iy,None]%n)*n+kx[None,ix]%n).reshape(-1)
 leading=field.shape[:-2];out=torch.zeros((*leading,n*n),dtype=hat.dtype)
 out.index_add_(-1,idx,hat[...,iy[:,None],ix[None,:]].reshape(*leading,-1))
 return torch.fft.ifft2(out.reshape(*leading,n,n),norm='forward').real
def grid(n):
 k=np.fft.fftfreq(n,d=1/n);return k[:,None],k[None,:]
def uv_diagnostics(uv):
 div=spectral_derivative(uv[:,:,0],-1)+spectral_derivative(uv[:,:,1],-2)
 return dict(finite=bool(torch.isfinite(uv).all()),div_RMS_max=div.square().mean((-2,-1)).sqrt().max().item(),mean_abs_max=uv.mean((-2,-1)).abs().max().item(),max_speed=uv.square().sum(2).sqrt().max().item())
def peak_count(z,width=.25):
 # Strong positive maxima, physical nonmaximum suppression. Not contour connectivity alone.
 n=len(z);candidate=np.ones_like(z,dtype=bool)
 for i in [-1,0,1]:
  for j in [-1,0,1]:
   if i or j:candidate &= z>np.roll(z,(i,j),(0,1))
 pts=list(zip(*np.where(candidate&(z>.2*z.max()))));pts.sort(key=lambda p:-z[p])
 kept=[]
 for x,y in pts:
  if all(math.hypot(min(abs(x-a),n-abs(x-a)),min(abs(y-b),n-abs(y-b)))*2*math.pi/n>=width for a,b in kept):kept.append((int(x),int(y)))
 return len(kept)
def feature(f,uv,w):
 a=uv[0].numpy();z=w[0].numpy();n=a.shape[-1];ky,kx=grid(n);k2=kx*kx+ky*ky
 linw=np.fft.ifft2(np.fft.fft2(z[0])*np.exp(-.005*k2*f['T'])).real
 linu=recover_velocity(torch.from_numpy(linw)).numpy()
 diff=float(np.linalg.norm(a[-1]-linu)/max(np.linalg.norm(a[-1]),1e-20))
 energy=.5*np.mean(np.sum(a*a,axis=1),(-2,-1));enst=.5*np.mean(z*z,(-2,-1))
 result=dict(energy_ratio_final=float(energy[-1]/energy[0]),enstrophy_ratio_final=float(enst[-1]/enst[0]),nonlinear_vs_linear_relative_final=diff)
 if f['id'].startswith('double'):
  vke=.5*np.mean(a[:,1]**2,(-2,-1));local=[]
  for sign in [1,-1]:
   zz=sign*z[-1];local.append(float((zz>.5*zz.max()).any(axis=0).mean()))
  result.update(transverse_KE_ratio=float(vke[-1]/vke[0]),positive_negative_excursion_x_coverage=local)
  result['passed']=result['transverse_KE_ratio']>=4 and diff>=.05 and max(local)<.95
 elif f['id'].startswith('periodic'):
  sample=list(range(max(1,int(.8*len(z))),len(z)))
  allcounts=[peak_count(zz) for zz in z]
  counts=[allcounts[j] for j in sample];initial=allcounts[0];linear=peak_count(linw)
  single=[i for i,c in enumerate(allcounts) if c==1]
  sustained=[i for i in single if all(q==1 for q in allcounts[i:])]
  frame_dt=f['T']/(len(z)-1)
  result.update(initial_strong_peaks=initial,late_strong_peak_counts=counts,linear_final_strong_peaks=linear,strong_peak_counts_by_frame=allcounts,first_single_core_time=None if not single else single[0]*frame_dt,persistent_single_core_time=None if not sustained else sustained[0]*frame_dt)
  result['passed']=initial==2 and sum(x==1 for x in counts)/len(counts)>=.8 and diff>=.05
 else:
  spec=np.abs(np.fft.fft2(a))**2;cent=(spec*np.sqrt(k2)).sum((1,2,3))/spec.sum((1,2,3))
  result['energy_centroid_ratio_final']=float(cent[-1]/cent[0])
  result['passed']=result['energy_ratio_final']<.9 and result['energy_centroid_ratio_final']<.9 and diff>=.05
 return result
def compare(a,b):
 d=(a-b).flatten(2).norm(dim=-1);den=b.flatten(2).norm(dim=-1).clamp_min(1e-8*math.sqrt(8192));r=(d/den)[0]
 return dict(max_relative=r.max().item(),final_relative=r[-1].item(),relative_by_frame=r.tolist(),passed=bool(r.max()<=1e-3))
def run(stage_start,family_ids=None,stage_seconds=6700):
 torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
 summary=json.loads((ROOT/'0DATA/generated/next_periodic_stage_receipt.json').read_text()) if (ROOT/'0DATA/generated/next_periodic_stage_receipt.json').exists() else {'stage_input_sha256':sha(STAGE),'families':[]}
 summary['GPU_released']=False
 def guard(need=0):
  elapsed=time.monotonic()-stage_start
  if elapsed+need>stage_seconds:raise TimeoutError('Stage budget would be exceeded')
  if os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize<70*1024**3:raise RuntimeError('Ffree<70GiB')
 for fi,f in enumerate(P['families']):
  if family_ids and f['id'] not in family_ids:continue
  ident=f['id'];out=ROOT/'0DATA/generated'/ident;out.mkdir(exist_ok=True)
  rec=ROOT/'results/validation/records'/f'{ident}-qualification';(rec/'data').mkdir(parents=True,exist_ok=True);(rec/'evidence').mkdir(exist_ok=True)
  log={'calibration':[],'grid_time_comparisons':[],'DS_probes':[],'generation':[]}
  frozen_input={'accepted_stage':S,'family_proposal':f,'stage_sha256':sha(STAGE),'status':'FIXED_BEFORE_REFERENCE_RUN'}
  (out/'qualification_input.json').write_text(json.dumps(frozen_input,indent=2))
  def flush():(rec/'data/metrics.json').write_text(json.dumps(log,indent=2))
  def solve(seed,n,dt,times,values=None):
   guard();w,pars=initial_vorticity(f.get('IC_family_id',ident),seed,parameter_values=values)
   init=independent_observe(w,n)[None].to('cuda');torch.cuda.synchronize();t0=time.monotonic()
   uv,ww=reference(init,times,dt,viscosity=.005,forcing_n=0);torch.cuda.synchronize()
   elapsed=time.monotonic()-t0;uv=uv.cpu();ww=ww.cpu();co=strict(uv)
   dg=uv_diagnostics(uv);cd=uv_diagnostics(co)
   if not dg['finite'] or dg['div_RMS_max']>1e-10 or dg['mean_abs_max']>1e-10 or cd['div_RMS_max']>1e-10:raise RuntimeError('Fine/coarse finite/div/mean gate failed')
   feat=feature(f,uv,ww) if len(times)>2 else None
   del uv,ww,init
   return co,dict(seed=seed,parameters=pars,grid=n,dt=dt,solve_wall_s=elapsed,fine=dg,coarse=cd,feature=feat)
  def qualify(saved,calibration_seed=None,parameter_values=None):
   probe_seed=f['seed_ids']['calibration'] if calibration_seed is None else calibration_seed
   times=(np.arange(round(f['T']/saved)+1)*saved).tolist();vals={};rows={}
   for n in [128,256]:
    for dt in [.001,.0005]:
     co,dg=solve(probe_seed,n,dt,times,parameter_values);vals[n,dt]=co;rows[n,dt]=dg;log['calibration'].append(dict(saved_dt=saved,**dg));flush()
   def pair(lo,hi):
    checks=[dict(label=f'{label}_{lo}_{hi}',saved_dt=saved,**compare(a,b)) for label,a,b in [('grid',vals[lo,.0005],vals[hi,.0005]),('time_low',vals[lo,.001],vals[lo,.0005]),('time_high',vals[hi,.001],vals[hi,.0005])]]
    log['grid_time_comparisons'].extend(checks);flush();return all(x['passed'] for x in checks)
   chosen=128;nextn=256
   if not pair(128,256):
    chosen=256;nextn=512
    for dt in [.001,.0005]:
     co,dg=solve(probe_seed,512,dt,times,parameter_values);vals[512,dt]=co;rows[512,dt]=dg;log['calibration'].append(dict(saved_dt=saved,**dg));flush()
    if not pair(256,512):raise RuntimeError('Full-horizon reference criterion unresolved at512')
   if not rows[chosen,.001]['feature']['passed'] or not rows[nextn,.0005]['feature']['passed']:raise RuntimeError('Intended physical scenario not established on selected/finer calibration')
   np.savez(out/f'calibration_seed{probe_seed}_saved{saved}.npz',times=np.array(times),**{f'uv_N{n}_dt{dt}':v.numpy() for (n,dt),v in vals.items()})
   return chosen,times,vals[chosen,.001],rows[chosen,.001]
  def ds_probe(saved,n,seed,values):
   initial,rd=solve(seed,n,.001,[0.,saved],values)
   hist=initial[:,:2].float();model=build_lapon(history=2,hidden_channels=4,viscosity=.005).float().eval()
   e0=hist[:,-1].square().mean().item();v0=hist[:,-1].square().sum(1).sqrt().max().item();emax=e0;vmax=v0;good=True
   with torch.no_grad():
    for i in range(1,round(f['T']/saved)):
     pred=model(hist,t=i*saved,dt=saved,spacing=(2*math.pi/64,2*math.pi/64),history_dt=hist.new_full((1,1),saved),learned=False)
     if not torch.isfinite(pred).all():good=False;break
     en=pred.square().mean().item();vm=pred.square().sum(1).sqrt().max().item();emax=max(emax,en);vmax=max(vmax,vm)
     if en>1.05*e0 or vm>5*v0:good=False;break
     hist=torch.stack((hist[:,1],pred),dim=1)
   row=dict(seed=seed,corner_parameter_values=values,saved_dt=saved,energy_upper_ratio=emax/e0,maximum_speed=vmax,initial_reference_maximum_speed=rd['fine']['max_speed'],completed_steps=i,passed=good)
   log['DS_probes'].append(row);flush();return good
  try:
   base=S['qualification']['saved_dt_candidates'][ident][0];n,times,cal,calrow=qualify(base);chosen_dt=None
   pre=S['T30_preflight']
   extra=[(pre['failed_existing_train'],None)]+list(zip(pre['late_merge_corner_seeds'],pre['late_merge_corner_values']))
   for ps,pv in extra:
    pn,pt,pc,pr=qualify(base,ps,pv)
    log.setdefault('T30_preflight_results',[]).append(dict(seed=ps,parameter_values=pv,reference_grid=pn,feature=pr['feature']))
    n=max(n,pn)
    calrow['solve_wall_s']=max(calrow['solve_wall_s'],pr['solve_wall_s'])
    flush()
   corners=S['qualification']['DS']['corner_values'][ident]
   for saved in S['qualification']['saved_dt_candidates'][ident]:
    # Independent corners/calibration only; never production/test trajectories.
    probes=[(f['seed_ids']['calibration'],None)]+[(f['seed_ids']['calibration']+100+i,v) for i,v in enumerate(corners)]
    if all([ds_probe(saved,n,seed,v) for seed,v in probes]):chosen_dt=saved;break
   if chosen_dt is None:raise RuntimeError('No approved common saved_dt passed declared DS probes')
   if chosen_dt!=base:n,times,cal,calrow=qualify(chosen_dt)
   # Freeze native time/data/physics contract before any train/val/test generation.
   protocol=dict(schema='periodic-small-v1',variant='new independently generated no-force ensemble, not original paper dataset',source={'commit':S['source_commit'],'code_license':'Apache-2.0','wrapper':'src/reference/pino_reference.py','IC':'src/data/periodic_candidates.py'},physics={'domain':S['domain'],'nu':.005,'rho':1,'forcing_velocity':'(0,0)','forcing_vorticity':'0','drag':0,'velocity_mean':[0,0]},time={'T':f['T'],'saved_dt':chosen_dt,'nframes':len(times),'history':2,'first_target_time':2*chosen_dt,'rollout_initial_time':chosen_dt,'physical_input_spec':'known physical per-sample t and t/T; baseline_time_scale=T, no future labels'},observation=S['observation'],split_seed_ids={k:f['seed_ids'][k] for k in ['train','val','test']},calibration_seed=f['seed_ids']['calibration'],IC_proposal=f,reference_grid=n,reference_internal_dt=.001,normalization='Raw physical velocity; train-only channel mean/std after split freeze. No test performance.',qualification_input_sha256=sha(out/'qualification_input.json'))
   (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
   estimate=32*calrow['solve_wall_s']*2.5+180
   remaining=stage_seconds-(time.monotonic()-stage_start)
   if estimate>.8*remaining:raise TimeoutError('32-trajectories forecast leaves<20%QC margin')
   log['generation_forecast_seconds']=estimate;log['qualification']='BOUNDED_REFERENCE_PASS';flush()
   (out/'qualification.json').write_text(json.dumps({'status':'BOUNDED_REFERENCE_PASS','protocol_sha256':sha(out/'protocol.json'),'reference_grid':n,'saved_dt':chosen_dt,'record':str((rec/'record.json').relative_to(ROOT))},indent=2))
   receipts={};features_ok=True
   for split,seeds in protocol['split_seed_ids'].items():
    data=[]
    for seed in seeds:
     co,dg=solve(seed,n,.001,times);raw=co[0].numpy();cast=raw.astype(np.float32);err=float(np.linalg.norm(cast.astype(np.float64)-raw)/max(np.linalg.norm(raw),1e-20))
     if err>1e-6:raise RuntimeError('Storage cast criterion failed')
     data.append(cast);features_ok &= bool(dg['feature']['passed'])
     log['generation'].append(dict(split=split,cast_relative=err,**dg));flush();print(json.dumps({'family':ident,'split':split,'seed':seed,'feature':dg['feature']['passed']}),flush=True)
    path=out/f'{split}.npz';np.savez(path,velocity=np.stack(data),times=np.array(times),trajectory_ids=np.array(seeds),x=np.arange(64)*2*math.pi/64,y=np.arange(64)*2*math.pi/64)
    with np.load(path) as z:assert z['velocity'].shape==(len(seeds),len(times),2,64,64) and np.isfinite(z['velocity']).all() and np.array_equal(z['trajectory_ids'],seeds)
    receipts[split]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),bytes=path.stat().st_size,shape=[len(seeds),len(times),2,64,64],trajectory_ids=seeds)
    if split=='train':
     v=np.stack(data).astype(np.float64);mean=v.mean((0,1,3,4)).tolist();std=v.std((0,1,3,4)).tolist()
   if not features_ok:raise RuntimeError('At least one generated IC did not establish intended scenario; retain arrays quarantined, no resampling/test tuning')
   receipt=dict(status='DATASET_READY',qualification='BOUNDED_REFERENCE_PASS',protocol_sha256=sha(out/'protocol.json'),splits=receipts,history=2,first_target_index=2,first_target_time=2*chosen_dt,training_pairs_per_trajectory=len(times)-2,rollout_from_index=1,normalization_applied=False,train_only_channel_mean=mean,train_only_channel_std=std,test_handling='Generated physical/integrity QC only, no model performance/predictions or parameter selection.',public_dataset_download='NOT_DOWNLOADED',provenance=dict(generator_sha256=sha(Path(__file__)),wrapper_sha256=sha(ROOT/'src/reference/pino_reference.py'),IC_sha256=sha(ROOT/'src/data/periodic_candidates.py')))
   (out/'dataset_receipt.json').write_text(json.dumps(receipt,indent=2))
   record=dict(execution_status='PASS',scientific_status='BOUNDED_REFERENCE_PASS',data_completeness='COMPLETE_FOR_THIS_GENERATED_VARIANT')
  except Exception as e:
   record=dict(execution_status='COMPLETED_WITH_BLOCKER',scientific_status='BLOCKED_UNMET_CRITERION',data_completeness='PARTIAL_OR_NOT_GENERATED',error=repr(e))
   (rec/'evidence/exception.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
  record.update(schema_version='scientific-validation-v1',validation_id=rec.name,component=ident,metrics='data/metrics.json',qualification_input=str((out/'qualification_input.json').relative_to(ROOT)),stage_input_sha256=sha(STAGE),scope='Generated variant qualification. No trained model/test performance; per-IC physical QC not32 separate reference convergence proofs.')
  (rec/'record.json').write_text(json.dumps(record,indent=2));flush()
  files=[p for p in rec.rglob('*') if p.is_file() and p.name!='files.json']+[p for p in out.glob('*') if p.is_file()]+[Path(__file__),ROOT/'src/data/periodic_candidates.py',ROOT/'src/reference/pino_reference.py']
  (rec/'files.json').write_text(json.dumps({'files':[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in files]},indent=2))
  summary['families'].append(dict(id=ident,**record));(ROOT/'0DATA/generated/next_periodic_stage_receipt.json').write_text(json.dumps(summary,indent=2))
 torch.cuda.synchronize();torch.cuda.empty_cache();summary.update(GPU_released=True,body_wall_s=time.monotonic()-stage_start)
 (ROOT/'0DATA/generated/next_periodic_stage_receipt.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--families',nargs='+');ap.add_argument('--seconds',type=float,default=6700);args=ap.parse_args()
 if not args.execute:raise SystemExit('Prepared only; --execute requires explicit root GPU release.')
 run(time.monotonic(),args.families,args.seconds)

