# [8. Applications](@id tutorial-applications)

**Goal:** apply the GaAs model (TB and ML corrections) to a large cell: band edges with a sparse eigensolver, and the
DOS, PDOS and COHP with the kernel polynomial method.
**Folder:** [`tutorials/08_applications`](https://github.com/TheoFEM-TUM/Hamster.jl/tree/main/tutorials/08_applications)
(example)

## A large cell

`make_cell.jl` builds a cell of 4 × 4 × 4 cubic cells of GaAs (512 atoms) with random displacements of the atoms, a
simple stand-in for a snapshot of a large MD run:

```bash
julia make_cell.jl          # writes POSCAR_large; julia make_cell.jl 8 for 4096 atoms
```

The model uses the TB parameters and the ML corrections of tutorial 6 (`data/gaas/ml_params.dat`; use your own
`ml_params.dat` instead if you like). In a standard run, the `ML` block only needs the parameter file; the settings of
the kernel are read from its header.

## Band edges

For large cells, only a few eigenvalues near the band gap are usually needed. With `sp_diag = true`, Hamster uses a
sparse Hamiltonian and a sparse eigensolver for the `neig` eigenvalues closest to `eig_target`:

```bash
begin Options
    ...
    sp_diag = true
    neig = 16
    eig_target = 3.2          # an energy in the band gap
end
```

The eigensolver is set with `eigsolver` (see [Sparse diagonalization](@ref)). The default, `shift-invert`, factorizes
the Hamiltonian; it is robust, but the memory of the factorization grows faster than linearly with the size of the
cell. `eigsolver = chebyshev` needs only products of the Hamiltonian with vectors, so its memory grows linearly, and it
runs on GPUs as well: use it for cells of many thousand atoms.

## DOS, PDOS and COHP

The [DOS post-processing](@ref dos-post-processing) computes the DOS, the PDOS and the COHP of every structure. For
large cells, the kernel polynomial method (`method = kpm`) needs only sparse matrix-vector products:

```bash
begin Options
    ...
    skip_diag = true          # no eigenvalues
    dos = all                 # DOS, PDOS and COHP
end

begin DOS
    method = kpm
    kpm_moments = 512         # energy resolution
    kpm_vectors = 16          # random vectors (stochastic error)
    nelec = 2048              # electrons: Fermi energy, integrated DOS and COHP
end
```

`nelec` counts the electrons of the model: every sp3 hybrid basis holds 8 electrons per atom (4 orbitals, 2 spins), and
GaAs has 4 valence electrons per atom.

With the exact method (`method = exact`, dense diagonalization, for smaller cells), `dos = jdos` also gives the joint
density of states of the transitions between occupied and empty states, and `jdos_velocity = xyz` the JDOS weighted
with the velocity matrix elements, a simple estimate of the optical absorption without local-field and excitonic
effects (see [DOS, PDOS, COHP and JDOS](@ref dos-post-processing)).

## Running

```bash
./run.sh -t 4
```

runs both calculations (the DOS first: a run with `skip_diag = true` removes an old `Es.dat`) and `plot.jl`, which
prints the band edges and plots the DOS, PDOS and -COHP (positive: bonding):

![DOS, PDOS and COHP of a large GaAs cell](../assets/tutorials/08_dos.png)

The PDOS and COHP show the character of the states *in the model*. A model fitted to eigenvalues only reproduces the
energies, not necessarily the orbital character, in particular with a hybrid basis; compare with a DFT PDOS before you
interpret the PDOS of a model.

## Things to try

- Remove the `ML` block: how do the band edges change without the ML corrections?
- Build a larger cell (`julia make_cell.jl 8`, 4096 atoms) or larger displacements (`julia make_cell.jl 4 0.2`).
- Compute the band edges with `eigsolver = chebyshev` and compare the time and memory with the default.
- With a GPU, add `device = gpu` (see [GPU support](@ref gpu-support)).

## Performance

- **Threads and MPI.** Threads (`-t`) work within one structure; with many structures (e.g. all snapshots of an MD
  run), MPI ranks over the structures (`mpiexecjl -n 4 hamster -t 2`) are more efficient. For dense
  diagonalization, `threads_per_kpoint` sets how the threads are shared between k-points (see
  [Parallelization](@ref parallelization)).
- **Dense diagonalization** of large cells (all eigenvalues) is faster with Intel MKL on Intel CPUs
  (`hamster --install --mkl`), and Hamiltonians at Γ without SOC are diagonalized in real arithmetic.
