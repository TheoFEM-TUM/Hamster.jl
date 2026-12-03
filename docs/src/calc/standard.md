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
