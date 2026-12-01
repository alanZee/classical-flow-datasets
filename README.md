# Classical flow datasets v1.0.0

Seven independently generated dimensionless flow families; 16 TRAIN, 8 VAL and 8 TEST trajectories per family. Download the 21 NPZ files from [v1.0.0 Release](https://github.com/alanZee/classical-flow-datasets/releases/tag/v1.0.0). assets.json gives exact sizes, SHA-256 and stable IDs. Names use CASE__SPLIT.npz to avoid basename collisions. No model weights or upstream supplied datasets are included.

## Read and verify

Install NumPy, place the Release downloads in `assets/` and run `python read_example.py assets/kolmogorov_small_v1__train.npz` from the repository root. Verify the downloads with `(cd assets && sha256sum -c ../SHA256SUMS)`. `schema.json` records actual fields, shapes, dtypes, times and all split IDs. IDs are disjoint within each case; IDs are not globally unique across unrelated physical families. Case IDs remain unchanged.

## Physical interpretation

`velocity` axes are trajectory,time,component,y,x; values are unnormalized dimensionless physical velocities. Times and coordinates are physical nondimensional coordinates, not frame indices. First four families use 64x64 doubly periodic point samples after strict Fourier restriction (coarse Nyquist modes dropped), two channels u,v. TGV uses analytic 32x32 periodic samples. Channel relaxation is a 1D analytic u(y,t) solution repeated over 33 periodic x positions, one channel, no-slip y endpoints; v is identically zero and not stored. Cavity uses conservative MAC face averages stored in a padded [2,33,33] array: u occupies [:32,:33], v [:33,:32]; use u_x/u_y and v_x/v_y and active_mask. Padding is structural, not a measured extra face. Pressure is not a label. Read each metadata/CASE/protocol.json for viscosity, forcing, domain, IC law, observation and qualification scope. Per-IC integrity checks are not separate convergence proofs for every IC.

## Provenance and code

The Kolmogorov (initial transient) case covers the evolution from random initial velocity fields. The first four families are independently generated ensembles using a pinned PINO solver, not original PINO downloads. TGV and channel are analytic; cavity is a newly generated Re100 variant using JAX-CFD, not CFDBench. The three expanded families retain historical subset trajectories and add independent frozen seeds; expansion_metadata.json and actual schema IDs supersede historical subset fields in receipts. Original receipts retain historical private/unassigned data-license text; LICENSE-DATA.md records the author's subsequent release authorization.

Original generation entry points/configuration are retained in generation/as_run for scientific provenance. They are historical orchestration scripts, not a standalone one-command generator: they include qualification/model checks and parent-subset reuse, and require original project physics validation helpers and historical subset assets. No such checks were rerun for publication. Do not execute them to read the dataset. The included read example is standalone and tested. A model-free single-trajectory generator now supports the first six cases; cavity retains its explicitly traced historical workflow. See generation/README.md for dependencies and sources.

## License and citation

Only the 21 data assets are CC BY 4.0; see LICENSE-DATA.md. Original code is not newly licensed. Cite the dataset title, repository contributors, release v1.0.0 and its fixed Release URL. No DOI has been assigned. The repository maintainer should use the published repository identity in the dataset citation; no author identities are invented here.
