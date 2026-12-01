"""Exact analytic scalar-u channel relaxation labels; not DS or general2DNS."""
from pathlib import Path
import datetime,json,hashlib,time
import numpy as np
from physics.wall_channel import steady_profile,laplacian_rows

ROOT=Path.cwd();out=ROOT/'0DATA/generated/channel_relaxation_v1';out.mkdir(parents=True,exist_ok=False)
evidence=ROOT/'results/validation/records/channel-relaxation-v1-generation-20261106';(evidence/'data').mkdir(parents=True,exist_ok=True);(evidence/'evidence').mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic();cpu=time.process_time();H=2.;nu=.001;force=.002;dt=1.25;T=1000.;ny=33;nx=33;modes=np.arange(1,5,dtype=float);times=np.arange(801)*dt;y=np.linspace(0,H,ny);x=np.arange(nx)*(2/nx);ss=steady_profile(y);U=force*H**2/(8*nu);waves=np.sin(modes[:,None]*np.pi*y[None,:]/H);rates=nu*(modes*np.pi/H)**2;exp=np.exp(-times[:,None]*rates[None,:]);cal=731043
seeds={'train':list(range(41000,41008)),'val':list(range(42000,42004)),'test':list(range(43000,43004))}
assert len(set(sum(seeds.values(),[])))==16 and all(cal not in v for v in seeds.values())
protocol={'schema':'channel-relaxation-v1','case':'unidirectional channel relaxation toward Poiseuille','status':'FROZEN_BEFORE_GENERATION','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'PDE':'u_t=nu*u_yy+f;v=0;p constant','H':H,'domain':[2.,2.],'rho':1.,'nu':nu,'force':force,'drag':0,'representation':'physical scalaru[N,T,1,Hnodes=33,Wreplicas=33], x redundant, never x-averaged model outputs','observation':'exact point values on nodaly linspace0..2 with32intervals; identical u(y) repeated at33periodic x locations, not33 independent samples','BC':'u(y0)=u(yH)=0; same explicit endpoint output parameterization for all models','grid_shape':[ny,nx],'time':{'T':T,'dt':dt,'saved_dt':dt,'nframes':801,'history':2,'first_target_time':2.5,'windows_per_trajectory':799,'neural_substeps_per_prediction':1},'IC':{'law':'a1..a4 independent Uniform[-.1Usmax,.1Usmax] about same parabolicsteady; Usmax=fH²/(8nu)=1','modes':[1,2,3,4],'sampler':'numpy.default_rng(seed), PCG64, uniform(-.1U,.1U,size4)','numpy_version':np.__version__,'canonical_from_rest':'verification only, excluded from all split trajectories'},'split_seed_ids':seeds,'calibration_seed_excluded':cal,'labels':'exact finite-sine solution, not numericalDS','normalization':'common scale sqrt(mean(train physicalu²)), no shift, trainonly','source_sha256':sha(Path(__file__)),'prototype_evidence':['wall-channel-native-step-20261106','wall-channel-corners-and-native-contract-20261106','wall-channel-square-native-contract-20261106'],'claim_boundary':'simple1D-in-2D analytic family, not general2Dwall/cavity capability','TEST_predictions':'NOT_RUN'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));protocolsha=sha(out/'protocol.json')
# Independent reserved calibration: direct D4-Heun vs exact physical-u over full horizon.
a_cal=np.random.default_rng(cal).uniform(-.1*U,.1*U,size=4);exact_cal=ss[None,:]+(exp*a_cal[None,:])@waves;exact_cal[:,[0,-1]]=0.;q=exact_cal[0,1:-1]-ss[1:-1];L=laplacian_rows(32,order=4)[:,1:-1];pred=[exact_cal[0].copy()]
for _ in range(800):
 k1=nu*(L@q);p=q+dt*k1;q=q+.5*dt*(k1+nu*(L@p));full=np.zeros(ny);full[1:-1]=ss[1:-1]+q;pred.append(full)
pred=np.stack(pred);calerr=np.linalg.norm(pred-exact_cal,axis=1)/np.maximum(np.linalg.norm(exact_cal,axis=1),1e-8*np.sqrt(ny));assert calerr.max()<1e-3
np.savez_compressed(evidence/'data/calibration_arrays.npz',seed=cal,coefficients=a_cal,times=times,y=y,exact=exact_cal,numerical=pred,relative_error=calerr)
# One-mode closed-form check of physical time units, separately from dataset coefficient batching.
check_time=H**2/(nu*np.pi**2);one_mode=.1*U*np.exp(-rates[0]*check_time)*np.sin(np.pi*y/H);assert abs(one_mode[16]-.1*U/np.e)<1e-14
splits={};normalizer_sum=0.;normalizer_n=0;decay_limit=float(np.exp(-rates[0]*T));all_coeff=[]
for split,ids in seeds.items():
 coeff=np.stack([np.random.default_rng(s).uniform(-.1*U,.1*U,size=4) for s in ids]);all_coeff.append(coeff)
 transient=np.einsum('cm,tm,my->cty',coeff,exp,waves);u=ss[None,None,:]+transient;u[:,:,[0,-1]]=0.
 # Continuous derivative identity, not approximateDS labels.
 ut=np.einsum('cm,tm,my->cty',coeff,exp*(-rates[None,:]),waves);uyy=(-force/nu)+np.einsum('cm,tm,my->cty',coeff,exp*(-(modes[None,:]*np.pi/H)**2),waves)
 residual=float(np.abs(ut-(nu*uyy+force)).max());assert residual<1e-12
 ratio=np.linalg.norm(transient[:,-1],axis=1)/np.linalg.norm(transient[:,0],axis=1);assert ratio.max()<=decay_limit+1e-12
 assert np.isfinite(u).all() and np.max(np.abs(u[:,:,[0,-1]]))==0.
 field=np.repeat(u[:,:,None,:,None],nx,axis=-1).astype(np.float32)
 if split=='train':normalizer_sum=float(np.square(field.astype(np.float64)).sum());normalizer_n=field.size
 path=out/(split+'.npz');np.savez_compressed(path,velocity=field,times=times,trajectory_ids=np.array(ids,dtype=np.int64),coefficients=coeff,x=x,y=y)
 splits[split]={'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size,'shape':list(field.shape),'ntraj':len(ids),'nIC':len(ids),'nframes':len(ids)*801,'physical_duration_per_traj':T,'total_trajectory_duration':len(ids)*T,'nwindows':len(ids)*799,'PDE_residual_float64_max':residual,'endpoint_max':0.,'transient_final_to_initial_norm_max':float(ratio.max()),'slowest_mode_decay_upper_bound':decay_limit,'finite':True,'label_storage':'float32','labels_source':'exact analytic finite modes'}
flat=np.concatenate(all_coeff);assert len(np.unique(flat,axis=0))==16
normalizer={'scale':float(np.sqrt(normalizer_sum/normalizer_n)),'mean_shift':0.,'source':'train only','definition':'sqrt(mean(train physicalu²)) overN,T,channel,y,x; no centering','nvalues':normalizer_n}
report={'status':'DATASET_READY','qualification':'BOUNDED_ANALYTIC_FAMILY_PASS','schema':'channel-relaxation-v1','protocol_sha256':protocolsha,'splits':splits,'normalizer':normalizer,'calibration':{'seed':cal,'max_relative_u_error':float(calerr.max()),'candidate_gate':1e-3,'not_in_splits':True},'one_mode_e_decay_time_check':True,'body_wall_seconds':time.monotonic()-start,'body_process_cpu_seconds':time.process_time()-cpu,'GPU_hours':0,'TEST_predictions':'NOT_RUN','limits':['Exact simple1D-in-2D scalar family, no general2Dwall/cavity claim','Only label integrity checked ontest, no model/statistical decisions fromtest','Canonicalstartuprest excluded, its earlynumerical error remainsseparate']}
(out/'dataset_receipt.json').write_text(json.dumps(report,indent=2));(out/'normalizer_train_only.json').write_text(json.dumps(normalizer,indent=2));(evidence/'data/generation_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

(out/'files.json').write_text(json.dumps({'schema':'dataset-files-v1','files':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()]},indent=2))
