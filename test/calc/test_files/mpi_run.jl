# Runs of test/calc/test_mpi.jl with two MPI ranks: julia mpi_run.jl <case> <folder>
using Hamster, MPI, HDF5
include(joinpath(@__DIR__, "..", "universal_helpers.jl"))
include(joinpath(@__DIR__, "..", "fit_helpers.jl"))

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)
case, dir = ARGS
path = @__DIR__

if case == "abort"
    Hamster.abort_on_error(comm) do
        rank == 1 && error("test error on rank 1")
        MPI.Barrier(comm)
    end
elseif case == "valsplit"
    cd(dir) do
        conf = validated_md_fit_config(path)
        Hamster.abort_on_error(comm) do
            Hamster.main(comm, conf, rank=rank, nranks=nranks)
        end
    end
elseif case in ("envsk", "envsk_init")
    cd(dir) do
        conf = envsk_fit_config(path, init=case == "envsk_init" ? joinpath(dir, "init.h5") : "zeros")
        Hamster.abort_on_error(comm) do
            Hamster.main(comm, conf, rank=rank, nranks=nranks)
        end
    end
elseif case == "nbatch"
    cd(dir) do
        conf = get_config(filename = joinpath(path, "hconf_md"))
        set_value!(conf, "poscar", joinpath(path, "POSCAR_md"))
        set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
        set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
        set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
        set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenval.h5"))
        set_value!(conf, "init_params", joinpath(path, "params.dat"))
        set_value!(conf, "Nconf", "Supercell", 3)
        set_value!(conf, "nbatch", "Supercell", 2)
        set_value!(conf, "niter", "Optimizer", 2)
        Hamster.abort_on_error(comm) do
            Hamster.main(comm, conf, rank=rank, nranks=nranks)
        end
    end
elseif case == "loc"
    cd(dir) do
        conf = get_config(filename = joinpath(path, "hconf_std_md"))
        set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
        set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
        set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
        set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
        set_value!(conf, "kpoints", "gamma")
        set_value!(conf, "config_inds", "Supercell", "1 2 3")
        set_value!(conf, "init_params", joinpath(path, "params.dat"))
        set_value!(conf, "sp_diag", true)
        set_value!(conf, "neig", 10)
        set_value!(conf, "eig_target", "auto")
        set_value!(conf, "localization", true)
        Hamster.main(comm, conf, rank=rank, nranks=nranks)
    end
elseif case == "runs"
    cd(joinpath(dir, "md")) do
        conf = get_config(filename = joinpath(path, "hconf_std_md"))
        set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
        set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
        set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
        set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
        set_value!(conf, "kpoints", joinpath(path, "eigenval.h5"))
        set_value!(conf, "init_params", joinpath(path, "params.dat"))
        set_value!(conf, "write_hk", true)
        set_value!(conf, "write_hr", true)
        Hamster.main(comm, conf, rank=rank, nranks=nranks)
    end
    cd(joinpath(dir, "universal")) do
        strc_file = joinpath(dir, "universal", "strc_file.h5")
        rank == 0 && write_universal_strc_file(strc_file)
        MPI.Barrier(comm)
        conf = universal_standard_config(strc_file)
        Hamster.TEMP_DIR[] = "run_tmp"
        rank == 0 && mkdir("run_tmp")
        MPI.Barrier(comm)
        Hamster.run_calculation(Val{:standard}(), comm, conf, rank=rank, nranks=nranks, write_output=false)
        rank == 0 && Hamster.collapse_eigenvalue_files(conf)
    end
end
MPI.Finalize()
