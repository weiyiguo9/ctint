[![build](https://github.com/TRIQS/ctint/workflows/build/badge.svg)](https://github.com/TRIQS/ctint/actions?query=workflow%3Abuild)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.15598402-blue.svg)](https://doi.org/10.5281/zenodo.15598402)

triqs_ctint
===========

A TRIQS-based continous time interaction-expansion (CTINT) solver

Copyright 2025: The Simons Foundation

### Documentation

For documentation and installation instructions see [triqs.github.io/ctint](https://triqs.github.io/ctint).

### Sparse four-point measurement (DLR2D_SIMD)

Build the companion TRIQS DLR2D branch with the local `cppdlr2d` tree
containing `cppdlr2d/dlr3d.hpp` in its `deps/cppdlr2d` directory. The CTINT
solver uses the same library as TRIQS. For example, on a configured C++ solver:

```cpp
p.measure_M3ph_iw = p.measure_M3pp_iw = true;
p.dlr2d_compress_grid = true;
p.dlr2d_eps = 1e-6;  // unset: use the constructor's dlr_eps
p.measure_M_iw = true;
p.measure_M_tau = false;
p.measure_M4_dlr = true;
p.dlr3d_eps = 1e-4;
p.dlr3d_symmetrize = true;   // also measure (-m,-n-1,-p-1)
p.dlr3d_diagonal_niv = 80;   // n,p in [-80,80); zero disables both diagonals
p.dlr3d_diagonal_niw = 0;    // |m| <= 0; set e.g. 2 for m=-2,...,2
p.dlr_grid_dir = "grids/100K";  // optional; empty disables disk caching
p.post_process = true;
s.solve(p);
```

On `wg_dev_production`, each MPI rank runs its own chain on `MPI_COMM_SELF`.
Fixed warm-up and measurement runs stop at the requested cycle counts, not
at `max_time`. Use a distinct seed and output file per chain, and pool the
sign-weighted sums across chains before subtracting disconnected terms.

Each rank builds or loads its own grids. Precompute shared cache files before
launching multiple ranks, or use separate directories to avoid concurrent
writes. The cache uses `M3ph.h5`, `M3pp.h5` and `M4.h5` as needed, without
hashing the solve parameters.
A larger cutoff or a tighter tolerance is reusable. For M3 the TRIQS mesh
also fixes beta, channel and compression mode; for M4 the cutoff is beta
times `dlr_wmax`. Choose a new directory for incompatible grids or when
benchmarking a coarser grid: existing grids are not silently replaced.
M4.h5 stores only the independent pivots. Reflections and the two direct
lines `p=n` (crossed PH) and `p=-m-n-1` (zero PP transfer) are added without
duplicates after loading. Both options are off by default. They do not
change the basis size, so the same cache works for different measurement
boxes. Use cppdlr 1.4 or newer with a single real-frequency pole at zero.

For each row `t` of `M4_dlr_nodes` with integer
indices `(m,n,p)`, `M4_dlr[block1][block2](t,i,j,k,l)` corresponds to PH
`(m,n,p)` or PP `(m+n+p+1,n,p)` with the same orbital order. Each configuration
uses the union of the direct and exchange scattering pairs, not a dense 3D FFT.
The dense measurements remain separately selectable.

With `post_process` and either `measure_M_iw` or `measure_M_tau`, the solver
also returns `G2_conn_dlr`, `G2_dlr` and `F_dlr` in the same layout as the raw
`M4_dlr`. These are respectively the connected four-point Green function, the
full correlator including the direct and exchange Wick terms, and the vertex
amputated with the interacting propagators. The PH legs are
`(n, n+m, p+m, p)`. Only the one-particle tables are extended to cover them.
For both dense and sparse post-processing, M is interpolated as its decaying
part plus a separate, frequency-independent Hartree matrix.

The archive saves the actual nodes, poles, independent prefix length and
reflection mode. Use `s.m4_dlr_grid()`, **not** just the nodes and poles:
extra observations must never be treated as independent pivots. For a
connected block, pack the real and imaginary parts as separate columns.
For example, for one orbital in each of two spin blocks:

```cpp
#include <triqs_ctint/dlr3d_shared.hpp>

auto const &g = s.G2_conn_dlr.value()[0][1];
nda::matrix<double> y(g.shape(0), 2);
for (long i = 0; i < g.shape(0); ++i) {
  auto z = g(i, 0, 0, 0, 0);
  y(i, 0) = z.real();
  y(i, 1) = z.imag();
}
triqs_ctint::dlr3d_shared shared{s.m4_dlr_grid(), mpi::communicator{}};
auto fit = shared.fit(y);
auto values = fit.evaluate(targets);  // rank-local rows (m,n,p), two real columns
```

Construct `shared` collectively on ranks with the same pivot grid. Each node
stores one read-only LU; samples and output tiles stay private to each rank.
Destroy it collectively before MPI finalization. Use
`cppdlr2d::dlr3d_fit fit{s.m4_dlr_grid(), y};` instead for serial work.
With reflection enabled, unmeasured points average the two predictions
from the original and reflected samples, without imposing conjugation
or orbital symmetry. Measured points use their own values. Amputate
**after** evaluating connected G2, not before. Neither grid tolerance
specifies the Monte Carlo error.
Run `mpiexec -n 2 ./test/c++/m4_dlr` in a test build for a same-chain comparison.

### License

This application is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version (see http://www.gnu.org/licenses/).

It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

## Support

<picture>
  <source media="(prefers-color-scheme: dark)" width="20%" srcset="doc/_static/CCQ-dark.png">
  <img alt="Flatiron Center for Computational Quantum Physics logo." width="20%" src="doc/_static/CCQ.png">
</picture>

TRIQS/ctint is supported by the Flatiron Institute, a division of the Simons Foundation.

