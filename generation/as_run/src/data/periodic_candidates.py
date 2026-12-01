"""Proposed no-force periodic ICs only; not an approved production dataset."""
import math
import torch
from reference.pino_reference import independent_observe

def recover_velocity(omega):
 n=omega.shape[-1];k=torch.fft.fftfreq(n,d=1/n,dtype=omega.dtype)
 ky=k[:,None];kx=k[None,:];k2=kx*kx+ky*ky;safe=k2.clone();safe[0,0]=1
 psi=torch.fft.fft2(omega)/safe;psi[0,0]=0
 return torch.stack((torch.fft.ifft2(1j*ky*psi).real,torch.fft.ifft2(-1j*kx*psi).real))

def initial_vorticity(family,seed,n=128,parameter_values=None):
 g=torch.Generator().manual_seed(seed)
 supplied=iter(parameter_values) if parameter_values is not None else None
 def uniform(a,b):return float(next(supplied)) if supplied is not None else a+(b-a)*torch.rand((),generator=g,dtype=torch.float64).item()
 q=torch.arange(n,dtype=torch.float64)*2*math.pi/n
 y,x=torch.meshgrid(q,q,indexing='ij')
 if family=='double_shear_smooth_viscous_v1':
  rho=uniform(20,40);delta=uniform(.025,.075);a2=uniform(0,.25);p1=uniform(0,2*math.pi);p2=uniform(0,2*math.pi)
  c=rho/(2*math.pi)
  w=delta*(torch.cos(x+p1)+2*a2*torch.cos(2*x+p2))-c*torch.sin(y)/torch.cosh(c*torch.cos(y)).square()
  pars=dict(rho_s=rho,delta=delta,a2=a2,phi1=p1,phi2=p2)
 elif family=='periodic_gaussian_pair_v1':
  A=uniform(.9,1.1);a=uniform(.5,.65);d=uniform(1.4,1.7);ratio=uniform(.9,1.1);theta=uniform(-.15,.15);cx=math.pi+uniform(-.2,.2);cy=math.pi+uniform(-.2,.2)
  centers=[(cx-d/2*math.cos(theta),cy-d/2*math.sin(theta)),(cx+d/2*math.cos(theta),cy+d/2*math.sin(theta))]
  k=torch.fft.fftfreq(n,d=1/n,dtype=torch.float64);ky=k[:,None];kx=k[None,:]
  phase=torch.exp(-1j*(kx*centers[0][0]+ky*centers[0][1]))+ratio*torch.exp(-1j*(kx*centers[1][0]+ky*centers[1][1]))
  coeff=A*math.pi*a*a/(2*math.pi)**2*torch.exp(-a*a*(kx*kx+ky*ky)/4)*phase
  coeff[0,0]=0;w=torch.fft.ifft2(coeff,norm='forward').real
  pars=dict(amplitude=A,width_a=a,separation_d=d,circulation_ratio=ratio,angle_theta=theta,centers=centers)
 elif family=='decaying_broadband_v1':
  kp=uniform(6,10);rms=uniform(.5,1)
  k=torch.fft.fftfreq(n,d=1/n,dtype=torch.float64);r2=k[:,None]**2+k[None,:]**2;r=r2.sqrt()
  coeff=torch.fft.fft2(torch.randn(n,n,generator=g,dtype=torch.float64),norm='forward')*r.pow(2.5)*torch.exp(-r2/(kp*kp))*((r>=1)&(r<=40))
  coeff[0,0]=0;w=torch.fft.ifft2(coeff,norm='forward').real
  vel=recover_velocity(w);w*=rms/vel.square().sum(0).mean().sqrt()
  pars=dict(peak_kp=kp,velocity_RMS=rms)
 else:raise ValueError(family)
 return w-w.mean(),dict(seed=seed,**pars)

def planning32(omega):
 w=independent_observe(omega,32)
 k=torch.fft.fftfreq(32,d=1/32,dtype=w.dtype);mask=k[:,None]**2+k[None,:]**2<=10**2
 return torch.fft.ifft2(torch.fft.fft2(w)*mask).real

