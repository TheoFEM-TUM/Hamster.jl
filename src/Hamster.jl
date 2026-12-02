module Hamster

using LinearAlgebra, SparseArrays, StaticArrays, KrylovKit, Dates, PeriodicTable, UnPack, MPI, Clustering, BlockDiagonals, DataStructures,
    CubicSplines, HCubature, Statistics, ChunkSplitters, FiniteDiff, StatsBase, HDF5, Printf, OhMyThreads, TreeParzen, Arpack, Random,
    FFTW, SpecialFunctions, KernelAbstractions, Distances, Logging, ParallelKMeans

include("parse/utils.jl"); include("parse/poscar.jl"); include("parse/eigenval.jl"); include("parse/kpoints.jl"); include("parse/xdatcar.jl"); include("parse/wannier90.jl")
include("parse/commandline.jl")

include("conf/config.jl"); include("conf/read_config.jl")
include("conf/defaults.jl"); include("conf/strc_defaults.jl"); include("conf/atom_defaults.jl"); include("conf/basis_defaults.jl")
include("conf/model_defaults.jl"); include("conf/optim_defaults.jl"); include("conf/supercell_defaults.jl")
include("conf/ml_defaults.jl"); include("conf/soc_defaults.jl"); include("conf/hyperopt_defaults.jl"); include("conf/ewald_defaults.jl"); include("conf/dos_defaults.jl"); include("conf/unfold_defaults.jl"); include("conf/tag_help.jl")

include("out/output.jl")

include("strc/vec.jl"); include("strc/grid.jl"); include("strc/lattice.jl"); include("strc/ion.jl"); include("strc/sk_transform.jl")
include("strc/structure.jl"); include("strc/methods.jl"); include("strc/supercell.jl")

include("basis/index.jl"); include("basis/sper_harm.jl"); include("basis/sh_transforms.jl"); include("basis/orbconfig.jl")
include("basis/adaptive_intp.jl")
include("basis/label.jl"); include("basis/orbital.jl"); include("basis/overlap.jl"); include("basis/param.jl"); include("basis/rllm.jl")
include("basis/basis.jl")

include("device/threads.jl"); include("model/ham.jl"); include("model/chebyshev.jl"); include("model/ham_grad.jl"); include("model/ham_write.jl"); include("model/model.jl")
include("ewald/ewald_helper.jl"); include("ewald/ewald.jl"); include("ewald/ewald_dipoles.jl"); include("ewald/ewald_slab.jl"); include("ewald/ewald_onsite.jl"); include("model/eff_ham.jl")

include("soc/soc_utils.jl"); include("soc/soc_matrix.jl"); include("soc/soc_model.jl")

include("optim/adam.jl"); include("optim/data.jl"); include("optim/loss.jl"); include("optim/gd_optimizer.jl"); include("optim/profiler.jl")
include("optim/optimize.jl")

include("mlham/simmat.jl"); include("mlham/descriptor.jl"); include("mlham/kernel.jl"); include("mlham/kernel_precalced.jl")

include("device/device.jl"); include("device/kernels.jl"); include("device/linear_map.jl"); include("device/device_ham.jl")
include("out/model_summary.jl")
include("out/dos.jl"); include("out/unfold.jl")

include("conf/model_io.jl")
include("calc/setup.jl"); include("calc/optimization.jl"); include("calc/standard.jl"); include("calc/hyperopt.jl")

include("auto_bandmin/hamster_subshells.jl"); include("auto_bandmin/POTCAR_subshells.jl"); include("auto_bandmin/get_bandmin.jl")

include("main.jl")

export write_to_file, read_from_file, clear_hamster_output

export Config, get_config, get_empty_config, set_value!

export findR0, Ion, Structure, get_nearest_neighbors, get_structures

export ParameterLabel, read_params, write_params, Basis, get_geometry_tensor, nparams

export TBModel, EffectiveHamiltonian, get_params, set_params!, copy_params!
export get_hamiltonian, diagonalize, get_hr, init_params!
export write_hr, read_hr, write_ham, read_ham, write_current, read_current
export save_model, load_model!, get_model_file, get_load_model, get_save_model

export SOCModel

export Loss, Regularization, update!, DataLoader, GDOptimizer, optimize_model!, HamsterProfiler
export Kernelpoints, SimMat, get_empty_simmat, write_simmat, read_simmat, read_simmat_index
export HamiltonianKernel, load_simmats!, unload_simmats!

export HamiltonianKernel, EwaldOnsites

export run_calculation

export CPUDevice, ArrayDevice
export compute_dos, orbital_labels

# Precompililation
include("Hamster_precompile.jl")

end # module Hamster
