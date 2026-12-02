@isdefined(classic_loss!) || include("loss_helpers.jl")

@testset "Optimization workflow for TB" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "sp_mode", false)

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.15
    @test prof.L_val[end] < 0.15
    # The linear algebra library is listed at the top of hamster.out
    @test any(line -> occursin("Linear algebra (BLAS/LAPACK): OpenBLAS", line), readlines("hamster.out")[1:30])
    rm("hamster.out"); rm("params.dat")
end

@testset "Optimization workflow for TB+SOC" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_soc"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_soc"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "sp_mode", false)

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.20
    @test mean(prof.L_train[:, end]) < mean(prof.L_train[:, 1])
    rm("hamster.out"); rm("params.dat")
end

@testset "Optimization workflow for ML+TB" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_ml"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "sp_mode", false)

    prof = Hamster.main(comm, conf, rank=rank)
    println("Errors", prof.L_train[1, :])
    println("Errors", prof.L_val[:])
    @test mean(prof.L_train[:, end]) < 0.1
    @test prof.L_val[end] < 0.3 # includes all bands
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "Optimization workflow for ML+TB (sparse)" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_ml"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))

    prof = Hamster.main(comm, conf, rank=rank)
    println("Errors", prof.L_train[1, :])
    println("Errors", prof.L_val[:])
    @test mean(prof.L_train[:, end]) < 0.1
    @test prof.L_val[end] < 0.3 # includes all bands
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "Optimization workflow for ML+TB+SOC (sparse)" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_cspbbr3_soc"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))

    # The ML data points are selected randomly (kmeans, sampling within clusters): seed, so that the loss does not
    # depend on the tests that ran before
    Hamster.Random.seed!(1234)
    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.20
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "Optimization workflow for ML+TB (sparse) using sim_mat" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_ml"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "sim_mat", "ML", true)

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.1
    @test prof.L_val[end] < 0.5 # includes all bands
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "No update for ML+TB (sparse) using sim_mat" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_ml"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "sim_mat", "ML", true)
    set_value!(conf, "update", "ML", false)
    set_value!(conf, "update_tb", "Optimizer", false)
    set_value!(conf, "niter", "Optimizer", 2)

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 1
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "Optimization workflow for ML+TB+SOC (sparse) using sim_mat" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_cspbbr3_soc"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))
    set_value!(conf, "sim_mat", "ML", true)
    set_value!(conf, "key_dims", "ML", "1 2")
    # ml_params_cspbbr3.dat has the 8-dimensional data points of an older descriptor
    set_value!(conf, "init_params", "ML", "zeros")
    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.20
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "Optimization for MD data (sparse)" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_md"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_md"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenval.h5"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.15
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

@testset "TB optimization with several batches" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_md"))
    classic_loss!(conf)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_md"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenval.h5"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "Nconf", "Supercell", 4)
    set_value!(conf, "nbatch", "Supercell", 2)
    set_value!(conf, "niter", "Optimizer", 2)

    prof = Hamster.main(comm, conf, rank=rank)
    @test size(prof.L_train) == (2, 2)
    @test all(isfinite, prof.L_train)
    rm("hamster.out"); rm("params.dat"); rm("ml_params.dat")
end

rm("hamster_out.h5")
@testset "Sparse diagonalization is rejected in fits" begin
    conf = get_empty_config()
    set_value!(conf, "lr", "Optimizer", 0.1)
    set_value!(conf, "sp_diag", true)
    @test_throws ErrorException Hamster.run_calculation(Val{:optimization}(), comm, conf, write_output=false)
end

@testset "Optimization with the default per-structure loss" begin
    # Energy offsets and relative error weights (offset, ls_weight, system_ls_weight) on, data with N_VBM: band edges
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "sp_mode", false)
    set_value!(conf, "offset", "Optimizer", true)
    ks, Es, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
    mktempdir() do dir
        cd(dir) do
            h5open("eigenval_gaas.h5", "w") do f
                f["kpoints"] = ks; f["eigenvalues"] = reshape(Es, size(Es)..., 1); f["N_VBM"] = 4
            end
            set_value!(conf, "train_data", "Optimizer", "eigenval_gaas.h5")
            prof = Hamster.main(comm, conf, rank=rank)
            @test all(isfinite, prof.L_train) && all(isfinite, prof.L_train_MAE) && all(isfinite, prof.L_train_BG)
            @test mean(prof.L_train_MAE[:, end]) < mean(prof.L_train_MAE[:, 1])
            @test isfile("params.dat")
        end
    end
end
