"""
    run_with_two_ranks(case, dir; timeout=1800) -> (finished, exitcode, output)

Run `test_files/mpi_run.jl <case> <dir>` with two MPI ranks. A run that does not finish within `timeout` seconds is
killed (`finished = false`).
"""
function run_with_two_ranks(case, dir; timeout=1800)
    script = joinpath(@__DIR__, "test_files", "mpi_run.jl")
    logfile = joinpath(dir, "mpi_$case.log")
    exitcode, finished = open(logfile, "w") do io
        cmd = `$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=$(Base.active_project()) -t 1 $script $case $dir`
        process = run(pipeline(addenv(cmd, "OMP_NUM_THREADS" => "1"), stdout=io, stderr=io), wait=false)
        finished = timedwait(() -> process_exited(process), timeout, pollint=1.0) == :ok
        finished || kill(process)
        wait(process)
        (process.exitcode, finished)
    end
    return finished, exitcode, read(logfile, String)
end

@testset "MPI: an error on one rank stops all ranks" begin
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("abort", dir, timeout=600)
        @test finished
        @test exitcode ≠ 0
        @test occursin("ERROR on MPI rank 1", output)
        @test occursin("test error on rank 1", output)
    end
end

include("fit_helpers.jl")
@testset "MPI: validated fit with fewer validation structures than ranks" begin
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("valsplit", dir, timeout=900)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        if finished && exitcode == 0
            @test !occursin("idle", read(joinpath(dir, "hamster.out"), String))
            mktempdir() do serial_dir
                cd(serial_dir) do
                    Hamster.main(comm, validated_md_fit_config(joinpath(@__DIR__, "test_files")), rank=rank)
                end
                for dataset in ("L_train", "L_val")
                    @test h5read(joinpath(dir, "hamster_out.h5"), dataset) ≈ h5read(joinpath(serial_dir, "hamster_out.h5"), dataset) rtol=1e-8
                end
            end
        end
    end
end

@testset "MPI: batches of a fit with an uneven split of the structures" begin
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("nbatch", dir, timeout=900)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        if finished && exitcode == 0
            L_train = h5read(joinpath(dir, "hamster_out.h5"), "L_train")
            @test size(L_train) == (2, 2)
            @test all(>(0), L_train)
        end
    end
end

@testset "MPI: standard runs with two ranks" begin
    mktempdir() do dir
        mkdir(joinpath(dir, "md")); mkdir(joinpath(dir, "universal"))
        finished, exitcode, output = run_with_two_ranks("runs", dir)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)

        cd(joinpath(dir, "md")) do
            inds = h5read("hamster_out.h5", "config_inds")
            @test length(inds) == 2
            @test size(read_from_file("Es.dat"), 3) == 2
            h5open("ham.h5") do file
                @test all(haskey(file, "H$(space)__$ind") for space in ("k", "r"), ind in inds)
                @test haskey(file, "basis")
            end
            @test !any(startswith("hamster_tmp_"), readdir())
        end

        cd(joinpath(dir, "universal")) do
            @test size(read_from_file("Es_cspbbr3.dat"), 1) == 14
            @test size(read_from_file("Es_gaas.dat"), 1) == 8
            h5open("ham.h5") do file
                @test haskey(file, "basis_cspbbr3") && haskey(file, "basis_gaas")
                @test haskey(file, "Hr_cspbbr3_1") && haskey(file, "Hr_gaas_1")
            end
        end
    end
end

@testset "MPI: localization analysis with eig_target = auto over two ranks" begin
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("loc", dir, timeout=900)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        if finished && exitcode == 0
            mktempdir() do serial_dir
                cd(serial_dir) do
                    conf = get_config(filename = joinpath(@__DIR__, "test_files", "hconf_std_md"))
                    set_value!(conf, "poscar", joinpath(@__DIR__, "test_files", "POSCAR_gaas"))
                    set_value!(conf, "poscar", "Supercell", joinpath(@__DIR__, "test_files", "POSCAR_md"))
                    set_value!(conf, "xdatcar", "Supercell", joinpath(@__DIR__, "test_files", "XDATCAR"))
                    set_value!(conf, "rllm_file", joinpath(@__DIR__, "test_files", "rllm.dat"))
                    set_value!(conf, "kpoints", "gamma")
                    set_value!(conf, "config_inds", "Supercell", "1 2 3")
                    set_value!(conf, "init_params", joinpath(@__DIR__, "test_files", "params.dat"))
                    set_value!(conf, "sp_diag", true)
                    set_value!(conf, "neig", 10)
                    set_value!(conf, "eig_target", "auto")
                    set_value!(conf, "localization", true)
                    Hamster.main(comm, conf, rank=rank)
                end
                inds = h5read(joinpath(dir, "hamster_out.h5"), "config_inds")
                @test sort(inds) == [1, 2, 3]
                @test size(read_from_file(joinpath(dir, "Es.dat")), 3) == 3
                @test occursin("Localization analysis", read(joinpath(dir, "hamster.out"), String))
                h5open(joinpath(dir, "localization.h5")) do h2
                    h5open(joinpath(serial_dir, "localization.h5")) do h1
                        @test all(haskey(h2, "$ind") for ind in inds)
                        for ind in inds
                            @test read(h2["$ind"]["gap"]) ≈ read(h1["$ind"]["gap"]) atol = 1e-8
                            @test read(h2["$ind"]["vbm"]) ≈ read(h1["$ind"]["vbm"]) atol = 1e-8
                            @test read(h2["$ind"]["cbm"]) ≈ read(h1["$ind"]["cbm"]) atol = 1e-8
                            @test read(h2["$ind"]["pr_vbm"]) ≈ read(h1["$ind"]["pr_vbm"]) rtol = 0.25
                            @test read(h2["$ind"]["pr_cbm"]) ≈ read(h1["$ind"]["pr_cbm"]) rtol = 0.25
                        end
                    end
                end
            end
        end
    end
end

@testset "MPI: EnvSK fit" begin
    # The kernel points are chosen on every rank first: a fit with two ranks is compared to the serial fit from the same
    # parameter file (kernel points and masks of a short serial fit)
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            conf = envsk_fit_config(path)
            set_value!(conf, "niter", "Optimizer", 1)
            Hamster.main(comm, conf, rank=rank)
            mv("ml_params.h5", "init.h5")
        end
        finished, exitcode, output = run_with_two_ranks("envsk_init", dir, timeout=900)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        if finished && exitcode == 0
            mktempdir() do serial_dir
                cd(serial_dir) do
                    Hamster.main(comm, envsk_fit_config(path, init=joinpath(dir, "init.h5")), rank=rank)
                end
                for dataset in ("L_train", "L_val")
                    @test h5read(joinpath(dir, "hamster_out.h5"), dataset) ≈ h5read(joinpath(serial_dir, "hamster_out.h5"), dataset) rtol=1e-8
                end
                @test h5read(joinpath(dir, "ml_params.h5"), "u") ≈ h5read(joinpath(serial_dir, "ml_params.h5"), "u") rtol=1e-8
            end
        end
    end
    # A fit from zero: kernel points from the training structures of both ranks
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("envsk", dir, timeout=900)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        if finished && exitcode == 0
            @test size(h5read(joinpath(dir, "ml_params.h5"), "kernel_points"), 2) == 3 * 4
        end
    end
end
