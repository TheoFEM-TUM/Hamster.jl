using Hamster, Test, LinearAlgebra, SparseArrays, StaticArrays, HCubature, Statistics, Ewalder,
FiniteDiff, HDF5, TensorOperations, Suppressor, MPI, Logging, BlockDiagonals, DataStructures

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)

# Dimension of the ML descriptor (tests of the ML part)
const ND = Hamster.ML_DESCRIPTOR_DIM

# Only errors of the code are printed (warnings and infos of the tested runs are noise); @test_logs still sees all
# messages. Set HAMSTER_TEST_LOGS=1 to print them.
get(ENV, "HAMSTER_TEST_LOGS", "0") == "1" || global_logger(ConsoleLogger(stderr, Logging.Error))

args = Hamster.parse_commandline(ARGS)
test_all = !haskey(args, "testset")
test_only = test_all ? "all" : args["testset"]

if test_all || test_only == "Parse"
    @testset "Parse" begin
        include("parse/test_utils.jl")
        include("parse/test_poscar.jl")
        include("parse/test_xdatcar_eigenval.jl")
        include("parse/test_kpoints.jl")
        include("parse/test_wannier90.jl")
        include("parse/test_commandline.jl")
        include("parse/test_executable.jl")
    end
end

if test_all || test_only == "Config"
    @testset "Config" begin
        include("conf/test_config.jl")
        include("conf/test_read_config.jl")
        include("conf/test_defaults.jl")
        include("conf/test_model_io.jl")
    end
end

if test_all || test_only == "Structure"
    @testset "Structure" begin
        include("strc/test_vec.jl")
        include("strc/test_grid.jl")
        include("strc/test_lattice.jl")
        include("strc/test_ion.jl")
        include("strc/test_sk_transform.jl")
        include("strc//test_structure.jl")
        include("strc/test_methods.jl")
        include("strc/test_nn_cutoffs.jl")
        include("strc/test_supercell.jl")
        include("strc/test_universal_formats.jl")
        include("strc/test_rcut_pair_selection.jl")
        include("strc/test_pair_rcut.jl")
    end
end

if test_all || test_only == "Basis"
    @testset "Basis" begin
        include("basis/test_spher_harm.jl")
        include("basis/test_orbconfig.jl")
        include("basis/test_adaptive_intp.jl")
        include("basis/test_orbital.jl")
        include("basis/test_sh_transforms.jl")
        include("basis/test_label.jl")
        include("basis/test_index.jl")
        include("basis/test_overlap.jl")
        include("basis/test_param.jl")
        include("basis/test_rllm.jl")
        include("basis/test_basis.jl")
        include("basis/test_sk_overlaps.jl")
    end
end

if test_all || test_only == "Model"
    @testset "Model" begin
        include("model/test_ham.jl")
        include("model/test_chebyshev.jl")
        include("model/test_ham_grad.jl")
        include("model/test_model.jl")
        include("model/test_eff_ham.jl")
        include("model/test_ham_write.jl")
        include("model/test_linear_scaling.jl")
    end
end

if test_all || test_only == "Ewald"
    @testset "Ewald" begin
        include("ewald/test_ewald.jl")
    end
end

if test_all || test_only == "Optim"
    @testset "Optim" begin
        include("optim/test_loss.jl")
        include("optim/test_data.jl")
        include("optim/test_profiler.jl")
        include("optim/test_optimize.jl")
    end
end

if test_all || test_only == "ML"
    @testset "ML" begin
        include("mlham/test_descriptor.jl")
        include("mlham/test_kernel.jl")
        include("mlham/test_simmat.jl")
        include("mlham/test_kernel_precalced.jl")
    end
end

if test_all || test_only == "SOC"
    @testset "SOC" begin
        include("soc/test_soc_utils.jl")
        include("soc/test_soc_matrices.jl")
        include("soc/test_soc_model.jl")
    end
end

if test_all || test_only == "Device"
    @testset "Device" begin
        include("device/test_device.jl")
    end
end

if test_all || test_only == "out"
    @testset "out" begin
        include("out/test_model_summary.jl")
        include("out/test_unfold.jl")
        include("out/test_output.jl")
        include("out/test_localization.jl")
    end
end

if test_all || test_only == "DOS"
    @testset "DOS" begin
        include("out/test_dos.jl")
    end
end

if test_all || test_only == "calc"
    @testset "calc" begin
        include("calc/test_optimization.jl")
        include("calc/test_standard.jl")
        include("calc/test_localization.jl")
        include("calc/test_hyperopt.jl")
        include("calc/test_universal.jl")
        include("calc/test_fit_options.jl")
        include("calc/test_mpi.jl")
    end
end

MPI.Finalize()