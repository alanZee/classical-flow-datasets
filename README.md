# Classical flow datasets v1.0.0

Seven independently generated dimensionless flow families; 16 TRAIN, 8 VAL and 8 TEST trajectories per family. Download the 21 NPZ files from [v1.0.0 Release](https://github.com/alanZee/classical-flow-datasets/releases/tag/v1.0.0). assets.json gives exact sizes, SHA-256 and stable IDs. Names use CASE__SPLIT.npz to avoid basename collisions. No model weights or upstream supplied datasets are included.

## Read and verify

Install NumPy, place the Release downloads in `assets/` and run `python read_example.py assets/kolmogorov_small_v1__train.npz` from the repository root. Verify the downloads with `(cd assets && sha256sum -c ../SHA256SUMS)`. `schema.json` records actual fields, shapes, dtypes, times and all split IDs. IDs are disjoint within each case; IDs are not globally unique across unrelated physical families. Case IDs remain unchanged.

## Physical interpretation

`velocity` axes are trajectory,time,component,y,x; values are unnormalized dimensionless physical velocities. Times and coordinates are physical nondimensional coordinates, not frame indices. First four families use 64x64 doubly periodic point samples after strict Fourier restriction (coarse Nyquist modes dropped), two channels u,v. TGV uses analytic 32x32 periodic samples. Channel relaxation is a 1D analytic u(y,t) solution repeated over 33 periodic x positions, one channel, no-slip y endpoints; v is identically zero and not stored. Cavity uses conservative MAC face averages stored in a padded [2,33,33] array: u occupies [:32,:33], v [:33,:32]; use u_x/u_y and v_x/v_y and active_mask. Padding is structural, not a measured extra face. Pressure is not a label. Read each metadata/CASE/protocol.json for viscosity, forcing, domain, IC law, observation and qualification scope. Per-IC integrity checks are not separate convergence proofs for every IC.

## Grids and time

Lengths, times, and kinematic viscosities are nondimensional. Grid sizes are ordered x × y, while velocity arrays store the spatial axes as y, x. Each trajectory includes both endpoints of [0, T].

| Case | Domain (x × y) | Saved grid | Saved Δx, Δy | Reference grid | Reference Δx, Δy | Saved Δt | Reference solver Δt | T |
|---|---|---|---|---|---|---:|---:|---:|
| Kolmogorov flow (initial transient) | [0, 2π) × [0, 2π) | 64 × 64 | π/32, π/32 | 256 × 256 | π/128, π/128 | 0.02 | 0.001 | 2 |
| Double shear layer | [0, 2π) × [0, 2π) | 64 × 64 | π/32, π/32 | 128 × 128 | π/64, π/64 | 0.04 | 0.001 | 8 |
| Decaying turbulence | [0, 2π) × [0, 2π) | 64 × 64 | π/32, π/32 | 256 × 256 | π/128, π/128 | 0.02 | 0.001 | 5 |
| Vortex merger | [0, 2π) × [0, 2π) | 64 × 64 | π/32, π/32 | 128 × 128 | π/64, π/64 | 0.1 | 0.001 | 30 |
| Taylor–Green vortex | [0, 2π) × [0, 2π) | 32 × 32 | π/16, π/16 | Analytical | — | 0.025 | — | 5 |
| Unsteady plane Poiseuille flow | [0, 2) × [0, 2] | 33 × 33 | 2/33, 2/32 | Analytical | — | 1.25 | — | 1000 |
| Lid-driven cavity | [0, 1] × [0, 1] | 32 × 32 MAC cells | 1/32, 1/32 | 256 × 256 MAC cells | 1/256, 1/256 | 0.01 | 0.00005 | 5 |

The first four references use a PINO spectral solver with Fourier restriction to the saved grid. The cavity uses conservative face averages of the JAX-CFD reference. Its face grids have 33 × 32 points for u and 32 × 33 points for v and are packed into a 2 × 33 × 33 array. The analytic Poiseuille profile repeats at 33 periodic x positions, and its wall-normal grid includes both walls.

## Flow conditions and Reynolds numbers

Body acceleration is given in x, y component order. Linear drag is zero in every case.

| Case | Flow condition | Boundary conditions | Kinematic viscosity ν | Re | Body acceleration |
|---|---|---|---:|---:|---|
| [Kolmogorov flow (initial transient)](metadata/kolmogorov_small_v1/protocol.json) | Forced evolution from a random initial field | Doubly periodic | 0.002 | 500 | (sin(4y), 0) |
| [Double shear layer](metadata/double_shear_smooth_viscous_v1/protocol.json) | Roll-up of perturbed viscous shear layers | Doubly periodic | 0.005 | 200 | (0, 0) |
| [Decaying turbulence](metadata/decaying_broadband_ref256_v2/protocol.json) | Decay from a broadband random initial field | Doubly periodic | 0.005 | Initial Re₀,p 10–33.3 (design range), solver Re 200 | (0, 0) |
| [Vortex merger](metadata/periodic_gaussian_pair_t30_v2/protocol.json) | Interaction of co-rotating Gaussian vortices | Doubly periodic | 0.005 | 200 | (0, 0) |
| [Taylor–Green vortex](metadata/tgv_1688_v1/protocol.json) | Analytical viscous decay of a periodic vortex pattern | Doubly periodic | 0.1 | Initial Re₀ 5.58–14.54 (released trajectories) | (0, 0) |
| [Unsteady plane Poiseuille flow](metadata/channel_relaxation_1688_v1/protocol.json) | Unidirectional flow approaching a parabolic profile | Periodic in x, stationary no-slip y walls | 0.001 | 1000 | (0.002, 0) (constant pressure) |
| [Lid-driven cavity](metadata/cavity_window05_1688_v1/protocol.json) | Transient flow driven by a lid moving in +x at unit speed | Impermeable walls, stationary no-slip sides and bottom, moving no-slip lid with impermeable corners | 0.01 | 100 | (0, 0) |

The four numerically generated periodic cases use the solver parameter Re = 1/ν. In the two decay cases, Re₀ is based on the flow at t = 0. For decaying turbulence, Re₀,p = U₀/(ν kₚ), where U₀ is the initial RMS speed and kₚ is the initial spectral-envelope wavenumber parameter. The design range follows from U₀ in [0.5, 1] and kₚ in [6, 10]. For Taylor–Green, Re₀ = A₀/(ν k₀), where A₀ is the initial velocity amplitude and the fundamental wavenumber k₀ = 1. The nominal sampling range is 5–15. The Poiseuille number uses the steady centerline speed Uc = 1 and channel half-height H/2 = 1. The cavity uses the unit lid speed and unit side length.

## Provenance and code

The Kolmogorov (initial transient) case covers the evolution from random initial velocity fields. The first four families are independently generated ensembles using a pinned PINO solver, not original PINO downloads. TGV and channel are analytic; cavity is a newly generated Re100 variant using JAX-CFD, not CFDBench. The three expanded families retain historical subset trajectories and add independent frozen seeds; expansion_metadata.json and actual schema IDs supersede historical subset fields in receipts. Original receipts retain historical private/unassigned data-license text; LICENSE-DATA.md records the author's subsequent release authorization.

Original generation entry points/configuration are retained in generation/as_run for scientific provenance. They are historical orchestration scripts, not a standalone one-command generator: they include qualification/model checks and parent-subset reuse, and require original project physics validation helpers and historical subset assets. No such checks were rerun for publication. Do not execute them to read the dataset. The included read example is standalone and tested. A model-free single-trajectory generator now supports the first six cases; cavity retains its explicitly traced historical workflow. See generation/README.md for dependencies and sources.

## License and citation

Only the 21 data assets are CC BY 4.0; see LICENSE-DATA.md. Original code is not newly licensed. Cite the dataset title, repository contributors, release v1.0.0 and its fixed Release URL. No DOI has been assigned. The repository maintainer should use the published repository identity in the dataset citation; no author identities are invented here.
