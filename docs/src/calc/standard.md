# [Standard Run](@id standard-run)

```@docs
Hamster.run_calculation(::Val{:standard}, ::Any, ::Config)
```

## Dense diagonalization

With `sp_diag = false` (default), all eigenvalues are computed with LAPACK. The solver is chosen automatically:
Hamiltonians that are real (at Γ and the other time-reversal invariant k-points without SOC) are diagonalized in real
arithmetic, which is several times faster; for large complex Hamiltonians, the MRRR solver is used with OpenBLAS. Small Hamiltonians
are diagonalized in parallel over the k-points, large ones one after the other with all threads in BLAS (see
[Parallelization](@ref parallelization)). For large supercells on Intel CPUs, install Hamster with `--mkl` (see the
[command-line interface](@ref man-cli)) to use Intel MKL instead of OpenBLAS.

## Sparse diagonalization

For large supercells, only a few eigenvalues are usually needed, e.g. the band edges. With `sp_diag = true`, the
k-space Hamiltonians stay sparse and a sparse eigensolver computes the `neig` eigenvalues closest to `eig_target`
(returned in ascending order). Place `eig_target` in the band gap to obtain the states at the band edges. The solver is
chosen with `eigsolver` (formerly `diag_method`, which is still accepted):

- `shift-invert` (default): Krylov-Schur on (H - σ)⁻¹, with a sparse LU factorization (UMFPACK via Arpack on the CPU,
  cuDSS on the GPU). Robust and fast for small and medium systems; the memory of the factorization grows faster than
  linearly with the system size.
- `chebyshev`: Chebyshev-filtered subspace iteration on (H - σ)². Only products of H with blocks of vectors are needed,
  so the memory grows linearly with the system size and the solver is threaded on the CPU and runs on GPUs
  (`device = gpu`). Recommended for large supercells, in particular for few eigenvalues.
- `krylov-schur`: Krylov-Schur on H itself (KrylovKit). Converges slowly for eigenvalues inside the spectrum and can
  miss some of them; mainly useful for eigenvalues at the edges of the spectrum.

The Chebyshev solver is implemented in [`Hamster.chebyshev_eigen`](@ref).

## Band-edge localization

With `localization = true`, a standard run additionally analyzes the localization of the eigenstates near the band edges
of every structure and k-point: for the `neig` states closest to the target (sparse diagonalization) or the `neig` states
around `eig_target` (dense diagonalization; for large dense cells use `sp_diag = true` instead), it computes

- the **participation ratio over atoms** `PR = 1 / Σ_a w_a²`, where `w_a = Σ_{o ∈ a} |U_o|²` is the weight of the state
  (eigenvector `U`) on atom `a`, summed over the orbitals of the atom (with SOC, over both spinor orbitals of every
  spatial orbital) and normalized over the atoms. `PR = 1` for a state on a single atom, `PR = N` for a state spread
  evenly over `N` atoms;
- the **localization length** `L = (PR · V / N)^(1/3)` in Angstrom: the edge of the cube that holds `PR` atoms, with the
  cell volume `V` and the number of atoms `N`;
- the **weight per element** `W_p = Σ_{a ∈ p} w_a` (e.g. the Br/Pb character of a state) and the **participation ratio
  within an element** `PR_p = 1 / Σ_{a ∈ p} (w_a / W_p)²` (the PR of the state restricted to the atoms of element `p` and
  renormalized there);
- the **gap, VBM and CBM** of the k-point, when the computed states straddle the target: VBM is the highest state below
  the target, CBM the lowest above.

The results are written to `localization.h5` after every structure (one group per structure, with the k-points, species,
atom counts per species and units as attributes; see [`Hamster.write_localization`](@ref)), so an interrupted run keeps
the completed structures; a rerun of the same structures resumes from the file (delete `localization.h5` to start over;
with `save_vecs = true` it is recomputed instead, since the eigenvectors are not stored). A summary (mean gap, mean PR
of the VBM and CBM) is appended to `hamster.out`. The per-state PR can be normalized per sublattice with the stored
`species_counts`, e.g. PR / N_Br of the VBM. The eigenvectors are only used transiently: each state is reduced to its
atom weights right after the diagonalization, so the memory stays linear in the number of atoms, also for large MD
frames with SOC. Eigenvectors are written to `vs.dat` only with `save_vecs = true`, as usual. The PR of a degenerate
state is basis-dependent within the degenerate subspace (with SOC, Kramers pairs have the same atom weights).

With `midgap_tracking = true` (requires `localization = true`), the target follows the mid-gap from structure to
structure: the target of a structure is the mid-gap `(VBM + CBM)/2` of the previous structure of the same MPI rank, and
the first structure uses `eig_target`. If all computed states of a k-point lie on one side of the target, the
diagonalization is retried with 2x, 4x, ... `neig` states (error at 16x `neig`; each retry repeats the shift-invert
factorization). Under MPI over structures, every rank tracks its own sequence of structures. The gap, VBM and CBM do
not depend on this sequence or on the number of ranks; the stored `neig` states are the ones closest to the target (or
mid-gap), so if the target sits right at a band edge, which states fall inside this window can depend on the target —
choose `neig` with some margin around the gap.

For large cells (thousands of atoms), use the sparse diagonalization (`sp_diag = true`) with the `shift-invert` or
`chebyshev` eigensolver and place `eig_target` in the gap: only the `neig` states around the target are computed and
analyzed, and the shift-invert factorization (CPU) or cuDSS factorization (GPU) keeps the cost close to linear in the
number of atoms.

Note that the fundamental gap of a disordered finite cell is an extreme-value quantity: the VBM and CBM of a single
snapshot are the extremes of the band-edge distributions and are not converged with the cell size (they approach the
infinite-system band edges only as the cell grows). Use series over cell sizes or temperatures for size- or
temperature-dependent statements.
