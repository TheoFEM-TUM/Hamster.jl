# ====================
# Input/Output
# ====================
@configtag verbosity Int64 1 "Controls output verbosity (0=minimal, 1=normal, 2=verbose, 3=debug)." category="input/output"
@configtag h5_deflate Int64 0 "Deflate compression level used for HDF5 datasets. Valid values are 0-9, where 0 disables compression, 1 gives the fastest compression, and 9 gives the highest compression effort." category="input/output"
@configtag write_current Bool false "Whether to write current operator." category="input/output" see_also=["current_file", "current_components", "write_hr"]
@configtag current_file  String "ham.h5" "File where current operator is stored." category="input/output" see_also=["write_current"]
@configtag current_components String "xyz" "Which Cartesian components of the current operator to compute and write, any combination of 'x', 'y', 'z' (e.g. \"x\" or \"xz\"). Defaults to all three." category="input/output" see_also=["write_current"]
@configtag write_hk      Bool false "Whether to write k-space Hamiltonians." category="input/output" see_also=["ham_file"]
@configtag ham_file      String "ham.h5" "File where Hamiltonians are stored." category="input/output"
@configtag write_hr      Bool get_write_current(conf) "Whether to write real-space Hamiltonians. Defaults to true if write_current=true." category="input/output" default_doc="true if write_current = true, else false" see_also=["ham_file"]
@configtag kpoints String "gamma" "file/method for defining k-points: gamma, EIGENVAL, a VASP KPOINTS file (any file name containing KPOINTS: explicit list, line mode or Gamma/Monkhorst-Pack grid; with several systems, all systems use these k-points) or filename.h5 (dataset kpoints, <system>/kpoints with several systems)." category="diagonalization"
@configtag save_vecs Bool false "Whether eigenvectors are stored." category="input/output"
@configtag model_file String "model.h5" "Path to HDF5 file for saving/loading complete model state (parameters + hyperparameters)." category="input/output"
@configtag load_model Bool false "Load model from model_file at startup, overwriting config tags with stored values." category="input/output" see_also=["model_file", "save_model"]
@configtag save_model Bool false "Export model parameters, settings and radial tables to model_file after initialization or, in a fit, after the final optimization step." category="input/output" see_also=["model_file", "load_model"]


# ====================
# Model setup
# ====================
@configtag system String "unknown" "name of the system" category="structure"
@configtag systems Vector{String} String[] "systems (groups of the HDF5 structure file in universal mode) that are used, e.g. `systems = CsPbBr3 CsPbI3`; default: all systems of the file." getter=:custom value=(conf -> get_systems_conf(conf)) default_doc="all systems of the structure file" category="structure" see_also=["system"]
@configtag init_params String "ones" "TB parameter initialization (file, ones, zeros, rand)." category="model"


# ====================
# Diagonalization
# ====================
@configtag skip_diag Bool false "if true, no eigenvalues are computed." category="diagonalization"
@configtag eigsolver String "shift-invert" "sparse eigensolver when `sp_diag=true`: shift-invert (factorization, Arpack/cuDSS), krylov-schur (KrylovKit) or chebyshev (Chebyshev-filtered subspace iteration, only matrix-vector products, threaded and on GPUs). Formerly `diag_method`." category="diagonalization" see_also=["sp_diag", "neig", "eig_target"] values=["shift-invert", "krylov-schur", "chebyshev"]
@configtag neig Int64 6 "number of eigenvalues when using sparse eigensolver." category="diagonalization" see_also=["sp_diag", "eig_target"]
@configtag eig_target String "0.0" "target energy (eV) of the sparse eigensolver and of the localization analysis, or auto: the middle of the band gap of every structure (standard runs; electrons from nelec of the atom blocks)." getter=:custom default_doc="0.0" category="diagonalization" see_also=["sp_diag", "neig", "nelec"]
@configtag localization Bool false "per-state localization analysis of a standard run: for every structure and k-point, the gap, VBM, CBM (when the computed states straddle the target) and, for the `neig` states closest to the target (sparse) or around `eig_target` (dense), the participation ratio over atoms, the weight per element and the localization length. Results are written to `localization.h5`." category="diagonalization" see_also=["sp_diag", "neig", "eig_target", "save_vecs"]


"""
**threads_per_kpoint**=auto

The `threads_per_kpoint` tag sets how the threads of every loop over k-points (H(k), diagonalization, fit gradient,
exact DOS) are used: `n` threads per k-point, with `nthreads ÷ n` k-points at a time. `1` diagonalizes all k-points in
parallel with one thread each, the number of Julia threads one k-point after the other with all threads. `auto`
(returned as 0) uses all threads per k-point for dense Hamiltonians with at least `DENSE_LARGE` orbitals and otherwise
gives the threads that are left over when there are fewer k-points than threads to the k-points.
"""
function get_threads_per_kpoint(conf::Config)::Int64
    n = conf("threads_per_kpoint")
    (n == "default" || lowercase(string(n)) == "auto") && return 0
    n isa Integer && n ≥ 1 || throw(ArgumentError("threads_per_kpoint must be auto or a positive integer, not $n."))
    return n
end

"""
**eig_target**=0.0

Target energy (eV) of the sparse eigensolver: the `neig` eigenvalues closest to it are computed. `auto` (returned as
NaN) places the target in the middle of the band gap of every structure of a standard run, at the number of electrons
given by `nelec` of the atom blocks (see [`get_nelec`](@ref)).
"""
function get_eig_target(conf::Config)::Float64
    x = conf("eig_target")
    x == "default" && return 0.0
    lowercase(string(x)) == "auto" && return NaN
    x isa Real && return x
    v = tryparse(Float64, string(x))
    isnothing(v) && throw(ArgumentError("eig_target must be a number or auto, not $x."))
    return v
end

"""
    nhamster=1

The `nhamster` tag sets the number of `Hamster` processes to be spawned for parallel tasks.
"""
get_nhamster(conf::Config)::Int64 = conf("nhamster") == "default" ? 1 : conf("nhamster")

@configtag only_sample Bool false "only sample the data points (kernel vectors) of the ML model and stop; ideally run on a single rank." category="model"

"""
    get_systems_conf(conf) -> Vector{String}

The systems of the `systems` tag (empty: all systems of the structure file).
"""
get_systems_conf(conf::Config)::Vector{String} = get(conf, "systems", String[])

"""
    seed=none

The `seed` tag can be used to set a custom base seed for the RNG. Without it, a random base seed is drawn on rank 0
and broadcast to all ranks. Rank `r` seeds with `base + r`; the function returns the base seed, which is written to
`hamster.out` (a run is reproduced with `seed = <base seed>`).
"""
function set_seed!(conf::Config; rank=0, comm=nothing)
    base = conf("seed") == "default" ? (rank == 0 ? rand(1:typemax(Int32)) : 0) : conf("seed")
    isnothing(comm) || (base = MPI.bcast(base, 0, comm))
    Random.seed!(base + rank)
    return base
end

# ====================
# Device
# ====================
@configtag device String "cpu" "Compute device for building, diagonalizing and differentiating Hamiltonians (cpu, gpu). `gpu` requires `using CUDA` (and `using CUDSS` for the shift-invert eigensolver); each MPI rank binds to one GPU of its node." category="device and parallelization" values=["cpu", "gpu"]

# ====================
# Post-processing
# ====================
@configtag dos Vector{String} String[] "post-processing of a standard run: any combination of dos (total DOS), pdos (projected DOS), cohp (crystal orbital Hamilton populations) and jdos (joint DOS, needs nelec), or all (dos, pdos and cohp), e.g. `dos = pdos cohp`. Results are written to dos.h5; further settings in the DOS block." category="post-processing"

@configtag threads_per_kpoint String "auto" "threads per k-point in all loops over k-points (H(k), diagonalization, fit gradient, exact DOS): n threads per k-point and nthreads ÷ n k-points at a time, or auto (all threads per k-point for dense Hamiltonians with at least 1000 orbitals, otherwise the k-points in parallel)." getter=:custom value=(conf -> (n = get_threads_per_kpoint(conf); n == 0 ? "auto" : string(n))) category="device and parallelization"
@configtag nhamster Int64 1 "number of Hamster processes for parallel tasks." getter=:custom category="device and parallelization"
@configtag seed Int64 0 "base seed of the random number generator (rank r uses seed + r); without it, a random base seed is drawn on rank 0 and written to `hamster.out`, so the run can be reproduced with that seed." getter=:custom value=(conf -> conf("seed") == "default" ? "none" : conf("seed")) default_doc="none" category="model"
