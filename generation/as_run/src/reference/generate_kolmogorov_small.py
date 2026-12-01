"""Small generated PINO-compatible case. Config precedes calibration; no training."""
from pathlib import Path
import json,math,hashlib,time,os,resource,traceback
import numpy as np
import torch
from reference.pino_reference import reference,independent_observe,spectral_derivative
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'0DATA/generated/kolmogorov_small_v1'
REC=ROOT/'results/validation/records/kolmogorov-small-v1-reference'
CONFIG=OUT/'protocol.json';C=json.loads(CONFIG.read_text())
for d in (REC/'evidence',REC/'data'):d.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(C['budget']['threads']);torch.set_default_dtype(torch.float64)
start=time.monotonic();cstart=time.process_time()
metrics={'calibration':[],'comparisons':[],'generation':[]}
record={'schema_version':'scientific-validation-v1','validation_id':REC.name,'component':'Generated Kolmogorov small v1 reference and split assets','execution_status':'RUNNING','scientific_status':'NOT_EVALUATED','data_completeness':'IN_PROGRESS'}
(REC/'record.json').write_text(json.dumps(record,indent=2))
times=np.arange(101,dtype=np.float64)*.02
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def budget():
 if time.monotonic()-start>2300:raise TimeoutError('S2 bound before next solve')
 if os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize < C['budget']['min_free_F_bytes']:raise RuntimeError('free disk guard')
def strict_observe(field,n=64):
 h,w=field.shape[-2:];hat=torch.fft.fft2(field,norm='forward')
 ky=torch.fft.fftfreq(h,d=1/h).to(torch.long);kx=torch.fft.fftfreq(w,d=1/w).to(torch.long)
 iy=torch.where(ky.abs()<n//2)[0];ix=torch.where(kx.abs()<n//2)[0]
 selected=hat[...,iy[:,None],ix[None,:]]
 idx=((ky[iy,None]%n)*n+(kx[None,ix]%n)).reshape(-1)
 leading=field.shape[:-2];out=torch.zeros((*leading,n*n),dtype=hat.dtype)
 out.index_add_(-1,idx,selected.reshape(*leading,-1))
 return torch.fft.ifft2(out.reshape(*leading,n,n),norm='forward').real
def velocity(omega):
 n=omega.shape[-1];k=torch.fft.fftfreq(n,d=1/n);ky=k[:,None];kx=k[None,:]
 k2=kx*kx+ky*ky;safe=k2.clone();safe[0,0]=1
 psi=torch.fft.fft2(omega)/safe;psi[...,0,0]=0
 return torch.stack((torch.fft.ifft2(1j*ky*psi).real,torch.fft.ifft2(-1j*kx*psi).real),dim=-3)
def initial(seed):
 gen=torch.Generator().manual_seed(seed);rms=.25+.25*torch.rand((),generator=gen).item()
 n=128;k=torch.fft.fftfreq(n,d=1/n);r2=k[:,None]**2+k[None,:]**2
 pieces=[]
 for lo,hi in [(1,24),(25,40)]:
  noise=torch.randn(n,n,generator=gen)
  coeff=torch.fft.fft2(noise,norm='forward')*(1+r2).pow(-.75)*((r2>=lo*lo)&(r2<=hi*hi))
  w=torch.fft.ifft2(coeff,norm='forward').real
  u=velocity(w);vrms=u.square().sum(-3).mean().sqrt()
  pieces.append(w/vrms)
 w=rms*(math.sqrt(.975)*pieces[0]+math.sqrt(.025)*pieces[1]);w-=w.mean()
 actual=velocity(w).square().sum(-3).mean().sqrt().item()
 return w,{'seed':seed,'initial_velocity_RMS':actual,'sampled_velocity_RMS':rms,'tail_energy_fraction':.025}
def diagnostics(uv):
 div=spectral_derivative(uv[:,:,0],-1)+spectral_derivative(uv[:,:,1],-2)
 return {'finite':bool(torch.isfinite(uv).all()),'div_RMS_max':div.square().mean((-2,-1)).sqrt().max().item(),'velocity_mean_abs_max':uv.mean((-2,-1)).abs().max().item(),'velocity_RMS_by_frame':uv.square().sum(2).mean((-2,-1)).sqrt().tolist()}
def compare(a,b):
 diff=(a-b).flatten(2).norm(dim=-1);den=b.flatten(2).norm(dim=-1).clamp_min(1e-8*math.sqrt(8192))
 rel=(diff/den)[0]
 return {'trajectory_max_relative':rel.max().item(),'final_relative':rel[-1].item(),'relative_per_frame':rel.tolist(),'passed':bool(rel.max()<=.001)}
def solve(seed,n,dt,keep_fine=False):
 budget();w,info=initial(seed)
 wn=independent_observe(w,n)[None].to('cuda')
 torch.cuda.synchronize();t=time.monotonic()
 uv,_=reference(wn,times.tolist(),dt,forcing_n=4)
 torch.cuda.synchronize();elapsed=time.monotonic()-t
 uv=uv.cpu()
 coarse=strict_observe(uv,64)
 dg=diagnostics(uv);cd=diagnostics(coarse)
 fine_last=uv[:,-1].numpy()
 del uv,wn
 return coarse,info,{'grid':n,'dt':dt,'solve_wall_s':elapsed,'fine':dg,'coarse':cd},fine_last
def flush(): (REC/'data/metrics.json').write_text(json.dumps(metrics,indent=2))
try:
 # Independent strict map check before looking at nonlinear calibration.
 yy,xx=torch.meshgrid(torch.arange(128)*2*math.pi/128,torch.arange(128)*2*math.pi/128,indexing='ij')
 test=.2+torch.sin(3*xx)*torch.cos(2*yy)+.3*torch.cos(32*xx)+.1*torch.cos(32*yy)
 cy,cx=torch.meshgrid(torch.arange(64)*2*math.pi/64,torch.arange(64)*2*math.pi/64,indexing='ij')
 expected=.2+torch.sin(3*cx)*torch.cos(2*cy)
 err=(strict_observe(test)-expected).abs().max().item()
 metrics['strict_observation_analytic_max_abs']=err
 if err>1e-10:raise RuntimeError('strict observation analytic gate failed')
 budget();torch.cuda.init();torch.cuda.set_device(0)
 if torch.cuda.mem_get_info()[0] < 2*1024**3:raise RuntimeError('GPU available memory <2GiB')
 results={};fine_arrays={}
 for n in [128,256]:
  for dt in [.001,.0005]:
   co,info,diag,last=solve(C['calibration_seed'],n,dt)
   results[n,dt]=co;fine_arrays[f'fine_last_N{n}_dt{dt}']=last
   metrics['calibration'].append(dict(diag,IC=info));flush()
   print(json.dumps({'calibration':n,'dt':dt,'wall':diag['solve_wall_s'],'fine_div':diag['fine']['div_RMS_max'],'coarse_div':diag['coarse']['div_RMS_max']}),flush=True)
 def gates(lo,hi):
  comparisons=[]
  for name,a,b in [('grid',results[lo,.0005],results[hi,.0005]),('time_low',results[lo,.001],results[lo,.0005]),('time_high',results[hi,.001],results[hi,.0005])]:
   comparisons.append(dict(name=f'{name}_{lo}_{hi}',**compare(a,b)))
  metrics['comparisons'].extend(comparisons);flush()
  return all(x['passed'] for x in comparisons)
 selected=128
 if not gates(128,256):
  selected=256
  for dt in [.001,.0005]:
   co,info,diag,last=solve(C['calibration_seed'],512,dt)
   results[512,dt]=co;fine_arrays[f'fine_last_N512_dt{dt}']=last;metrics['calibration'].append(dict(diag,IC=info));flush()
  if not gates(256,512):raise RuntimeError('Reference convergence failed at maximum bounded grid')
 for d in metrics['calibration']:
  f=d['fine']
  if not f['finite'] or f['div_RMS_max']>1e-10 or f['velocity_mean_abs_max']>1e-10:raise RuntimeError('Fine reference finite/div/mean criterion failed')
  if not d['coarse']['finite'] or d['coarse']['velocity_mean_abs_max']>1e-10 or d['coarse']['div_RMS_max']>1e-10:raise RuntimeError('Coarse finite/mean criterion failed')
 np.savez(OUT/'calibration_arrays.npz',times=times,**{f'uv64_N{n}_dt{dt}':v.numpy() for (n,dt),v in results.items()},**fine_arrays)
 chosen=results[selected,.001]
 # Tail energy audit is fixed independently of test; compare initial coarse/full total energy.
 w,_=initial(C['calibration_seed']);ufine=velocity(w);uc=strict_observe(ufine,64)
 metrics['calibration_initial_coarse_energy_ratio']=float(uc.square().sum(0).mean()/ufine.square().sum(0).mean())
 rate=next(x['solve_wall_s'] for x in metrics['calibration'] if x['grid']==selected and x['dt']==.001)
 metrics['estimated_generation_wall_s']=32*rate*2.5+120
 if time.monotonic()-start+metrics['estimated_generation_wall_s']>2300:raise RuntimeError('Measured full generation+verification does not fit remaining bounded allocation')
 metrics['qualification']='BOUNDED_REFERENCE_PASS';metrics['selected_reference_grid']=selected
 flush()
 (OUT/'qualification.json').write_text(json.dumps({'status':'BOUNDED_REFERENCE_PASS','protocol_sha256':sha(CONFIG),'selected_grid':selected,'internal_dt':.001,'calibration_seed':C['calibration_seed'],'record':'results/validation/records/kolmogorov-small-v1-reference/record.json','budget_estimate_s':metrics['estimated_generation_wall_s']},indent=2))
 print(json.dumps({'qualification':'PASS','selected_grid':selected,'generation_estimate_s':metrics['estimated_generation_wall_s']}),flush=True)
 # Qualification complete. Generate fresh IC for each predeclared disjoint seed.
 receipts={}
 for split,seeds in C['split_seed_ids'].items():
  stored=[]
  for seed in seeds:
   co,info,diag,_=solve(seed,selected,.001)
   if not diag['fine']['finite'] or diag['fine']['div_RMS_max']>1e-10 or diag['fine']['velocity_mean_abs_max']>1e-10 or diag['coarse']['div_RMS_max']>1e-10:raise RuntimeError('Generated finite/div/mean gate failed')
   value=co[0].numpy();cast=value.astype(np.float32)
   castrel=float(np.linalg.norm(cast.astype(np.float64)-value)/np.linalg.norm(value))
   if castrel>1e-6:raise RuntimeError('storage cast error exceeds bound')
   stored.append(cast);metrics['generation'].append(dict(split=split,IC=info,storage_cast_relative=castrel,**diag));flush()
   print(json.dumps({'generated':split,'seed':seed,'solve_wall_s':diag['solve_wall_s']}),flush=True)
  path=OUT/f'{split}.npz'
  np.savez(path,velocity=np.stack(stored),times=times,trajectory_ids=np.array(seeds,dtype=np.int64),x=np.arange(64)*2*np.pi/64,y=np.arange(64)*2*np.pi/64)
  # Reload file integrity. This is data QC, never model performance on test.
  with np.load(path) as f:
   assert f['velocity'].shape==(len(seeds),101,2,64,64)
   assert np.isfinite(f['velocity']).all() and np.array_equal(f['trajectory_ids'],seeds)
   assert np.array_equal(f['times'],times)
  receipts[split]={'path':str(path.relative_to(ROOT)),'shape':[len(seeds),101,2,64,64],'dtype':'float32','sha256':sha(path),'bytes':path.stat().st_size,'trajectory_ids':seeds}
  if split=='train':
   train=np.stack(stored).astype(np.float64)
   metrics['train_only_channel_mean']=train.mean((0,1,3,4)).tolist()
   metrics['train_only_channel_std']=train.std((0,1,3,4)).tolist()
  flush()
 allseeds=[x for z in C['split_seed_ids'].values() for x in z]
 assert len(set(allseeds))==32 and C['calibration_seed'] not in allseeds
 receipt={'status':'DATASET_READY','qualification':'BOUNDED_REFERENCE_PASS','protocol_sha256':sha(CONFIG),'source_commit':C['source']['commit'],'selected_reference_grid':selected,'reference_internal_dt':.001,'splits':receipts,'history':2,'first_target_index':2,'first_target_time':.04,'training_pairs_per_trajectory':99,'rollout_from_index':1,'normalization_applied':False,'train_only_channel_mean':metrics['train_only_channel_mean'],'train_only_channel_std':metrics['train_only_channel_std'],'test_handling':'Generated and integrity-checked only; no model predictions or performance evaluated.','public_dataset_download':'NOT_DOWNLOADED','generator':'src/reference/generate_kolmogorov_small.py'}
 (OUT/'dataset_receipt.json').write_text(json.dumps(receipt,indent=2))
 record.update(execution_status='PASS',scientific_status='BOUNDED_REFERENCE_PASS',data_completeness='COMPLETE_FOR_THIS_GENERATED_VARIANT')
except Exception as e:
 record.update(execution_status='FAIL',scientific_status='BOUNDED_REFERENCE_FAIL',data_completeness='PARTIAL_FAILED_RUN',error=repr(e))
 (REC/'evidence/exception.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 if torch.cuda.is_initialized():torch.cuda.synchronize();torch.cuda.empty_cache()
 elapsed=time.monotonic()-start
 record.update(protocol_sha256=sha(CONFIG),metrics='data/metrics.json',resources={'body_wall_s':elapsed,'body_CPU_s':time.process_time()-cstart,'GPU_charged_body_wall_h':elapsed/3600,'GPU_process_wall':'external /usr/bin/time includes imports/init/shutdown; use external elapsed as conservative charged value'},scope='One generated single-parameter periodic Kolmogorov initial-transient ensemble; no original PINO split/public data claim, no training or model ranking. Calibration one held-separate IC; each dataset seed has finite/div/mean integrity checks, not per-seed grid convergence.')
 metrics['body_wall_s']=elapsed;metrics['body_CPU_s']=time.process_time()-cstart;flush()
 (REC/'record.json').write_text(json.dumps(record,indent=2))
 files=[p for p in REC.rglob('*') if p.is_file() and p.name!='files.json']+[CONFIG,Path(__file__),ROOT/'src/reference/pino_reference.py']+list(OUT.glob('*.npz'))+list(OUT.glob('*receipt.json'))+list(OUT.glob('qualification.json'))
 (REC/'files.json').write_text(json.dumps({'files':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]},indent=2))
 print(json.dumps(record),flush=True)

