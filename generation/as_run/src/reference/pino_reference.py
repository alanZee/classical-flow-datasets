"""Unchanged pinned PINO reference, collocated output [B,2,H(y),W(x)]."""
from pathlib import Path
import importlib.util
import math
import torch
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'third_party/physics_informed/solver/kolmogorov_flow.py'
_spec = importlib.util.spec_from_file_location('pinned_pino_kolmogorov', SOURCE)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
NativeSolver = _mod.KolmogorovFlow2d

def reference(omega_yx, times, dt, viscosity=.002, forcing_n=4, float64_buffers=True):
    """Fresh solver per independent IC. Native x,y axes are explicitly transposed."""
    solver = NativeSolver(omega_yx.transpose(-2,-1).contiguous(), 1/viscosity, forcing_n)
    # Native constructor forces float32 buffers. Rebuild only numeric buffers in
    # requested state dtype; native stepping/velocity/forcing methods unchanged.
    if float64_buffers:
        solver.k_x = solver.k_x.to(dtype=omega_yx.dtype)
        solver.k_y = solver.k_y.to(dtype=omega_yx.dtype)
        k2 = solver.k_x.square() + solver.k_y.square()
        safe = k2.clone()
        safe[0,0] = 1
        solver.inv_lap = safe.reciprocal()
        solver.G = viscosity*k2
        solver.dealias = (k2 <= (solver.s/3.)**2).to(dtype=omega_yx.dtype)
        solver.dealias[0,0] = 0.
    velocities, vortices = [], []
    current = 0.
    for target in times:
        if target < current: raise ValueError('times must increase')
        if target > current: solver.advance(target-current, delta_t=dt)
        u, v = solver.velocity_field()
        velocities.append(torch.stack((u.transpose(-2,-1),v.transpose(-2,-1)), dim=-3))
        vortices.append(solver.vorticity().transpose(-2,-1))
        current = target
    return torch.stack(velocities,dim=1), torch.stack(vortices,dim=1)

def independent_observe(field, n=64):
    """Evaluate low Fourier modes on coarse points, merging both Nyquist signs."""
    h,w=field.shape[-2:]
    hat=torch.fft.fft2(field,norm='forward')
    ky=torch.fft.fftfreq(h,d=1/h).to(torch.long)
    kx=torch.fft.fftfreq(w,d=1/w).to(torch.long)
    iy=torch.where(ky.abs()<=n//2)[0]; ix=torch.where(kx.abs()<=n//2)[0]
    selected=hat[...,iy[:,None],ix[None,:]]
    indices=((ky[iy,None]%n)*n+(kx[None,ix]%n)).reshape(-1)
    leading=field.shape[:-2]
    out=torch.zeros((*leading,n*n),dtype=hat.dtype)
    out.index_add_(-1,indices,selected.reshape(*leading,-1))
    return torch.fft.ifft2(out.reshape(*leading,n,n),norm='forward').real

def coordinates(n):
    a=torch.arange(n,dtype=torch.float64)*2*math.pi/n
    return torch.meshgrid(a,a,indexing='ij') # y,x

def spectral_derivative(field,axis):
    n=field.shape[axis]
    k=torch.fft.fftfreq(n,d=1/n,dtype=field.dtype)
    if n%2==0:k[n//2]=0
    shape=[1]*field.ndim;shape[axis]=n
    return torch.fft.ifft(1j*k.reshape(shape)*torch.fft.fft(field,dim=axis),dim=axis).real

def relative(a,b):
    return (torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b).clamp_min(1e-30)).item()

