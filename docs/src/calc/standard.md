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

- `shift-invert` (default): Krylov-Schur on (H - σ)⁻¹ (KrylovKit), with a sparse LU factorization (UMFPACK on the CPU,
  cuDSS on the GPU). Robust and fast for small and medium systems; the memory of the factorization grows faster than
  linearly with the system size. The eigenvectors are orthonormal, also within degenerate subspaces.
- `shift-invert-arpack`: ARPACK on (H - σ)⁻¹, the CPU default of earlier versions (on the GPU the same as
  `shift-invert`). Same eigenvalues, but the eigenvectors of degenerate states are not orthogonal, which matters for
  quantities built from eigenvectors (e.g. the spectral weights of the [band unfolding](@ref unfold-post-processing)).
- `chebyshev`: Chebyshev-filtered subspace iteration on (H - σ)². Only products of H with blocks of vectors are needed,
  so the memory grows linearly with the system size and the solver is threaded on the CPU and runs on GPUs
  (`device = gpu`). Recommended for large supercells, in particular for few eigenvalues.
- `krylov-schur`: Krylov-Schur on H itself (KrylovKit). Converges slowly for eigenvalues inside the spectrum and can
  miss some of them; mainly useful for eigenvalues at the edges of the spectrum.

The Chebyshev solver is implemented in [`Hamster.chebyshev_eigen`](@ref).

## Exporting and reloading a model

Set the following Options tags in a calculation or fitting configuration.

```text
begin Options
    save_model = true
    model_file = model.h5
end
```

A fit exports its final fitted weights. The HDF5 file contains TB parameters, active
SOC and Ewald parameters, ML weights and support points, atom and model settings,
and radial interpolation tables. Geometry tensors and ML similarity matrices are
rebuilt for the structures requested by the receiving calculation.

For evaluation in another directory, copy `model.h5` and provide the target geometry.

```text
begin Options
    load_model = true
    model_file = model.h5
    poscar = POSCAR
end
```

Stored atom and model settings take precedence over the corresponding input tags. The settings that only control the
evaluation of the ML kernel (`sim_mat`, `sim_tol` and `key_dims`, see the kernel page) are not stored: the values of the
config file apply, also for older model files that contain them.
The receiving configuration supplies calculation inputs such as geometry, k-points,
and output settings. The model file supplies the fitted parameters and radial tables.
Every requested TB, SOC and Ewald parameter label must be present in the file.

The Julia API uses the same workflow.

```julia
save_model(ham, strcs, bases, conf, comm; filename="model.h5", rank=rank)
load_model!(conf, comm; filename="model.h5", rank=rank)
strc = Structure(conf)
basis = Basis(strc, conf)
ham = EffectiveHamiltonian([strc], [basis], comm, conf; rank=rank, nranks=nranks)
```

All ranks of `comm` participate in export and loading. Rank zero writes a temporary
file and replaces the destination after a successful write. Loading a missing,
incomplete or unsupported-version file raises an error. The format version is stored
in the `version` dataset.

### Model file API

```@docs
Hamster.save_model
Hamster.load_model!
Hamster.ML_RUN_SETTINGS
```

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

The results are written to `localization.h5` after every structure (one group per structure; see
[`Hamster.write_localization`](@ref)), and a summary (mean gap, mean PR of the VBM and CBM) is appended to
`hamster.out`. The stored `species_counts` normalize the PR per sublattice, e.g. PR / N_Br of the VBM. Each state is
reduced to its atom weights right after the diagonalization, so the memory stays linear in the number of atoms;
eigenvectors are written to `vs.h5` only with `save_vecs = true`. The PR of a degenerate state depends on the basis
chosen within the degenerate subspace (with SOC, Kramers pairs have the same atom weights).

For large cells (thousands of atoms), use the sparse diagonalization (`sp_diag = true`) with the `shift-invert` or
`chebyshev` eigensolver and a target in the gap: only the `neig` states around the target are computed and analyzed,
and the shift-invert factorization (CPU) or cuDSS factorization (GPU) keeps the cost close to linear in the number of
atoms.

## Automatic target in the band gap

With `eig_target = auto`, every structure gets its own target in the middle of its band gap, e.g. for MD snapshots
whose band edges move from frame to frame. With `sp_diag = true`, the gap is found before the diagonalization, from a
KPM DOS for more than 4000 orbitals (512 moments, 4 random vectors; linear in the number of atoms) and from all
eigenvalues for smaller cells; with dense diagonalization, from the eigenvalues. Both need the number of electrons, the sum of `nelec` of the atom blocks over the atoms. By default, `nelec`
is guessed from the electron configuration and the orbitals of the basis: the valence s and p electrons (and the d
electrons of transition metals) of the shells that are in the basis; shells outside the basis are taken as full or
empty (Br with p orbitals: 5, Pb with s and p: 4, Cs with s: 1). Set `nelec` in the atom block if the guess does not fit
the model, e.g. for charged defects. A warning is printed if the target does not lie in a gap.

Note that the fundamental gap of a disordered finite cell is an extreme-value quantity: the VBM and CBM of a single
snapshot are the extremes of the band-edge distributions and are not converged with the cell size (they approach the
infinite-system band edges only as the cell grows). Use series over cell sizes or temperatures for size- or
temperature-dependent statements.
