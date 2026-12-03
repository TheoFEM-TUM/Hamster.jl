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

@isdefined(validated_md_fit_config) || include("fit_helpers.jl")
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

@testset "MPI: universal fit with two ranks" begin
    @isdefined(universal_fit_config) || include("universal_helpers.jl")
    mktempdir() do dir
        finished, exitcode, output = run_with_two_ranks("fit", dir)
        @test finished && exitcode == 0
        exitcode == 0 || println(output)
        @test !occursin("will be idle", read(joinpath(dir, "fit1", "hamster.out"), String))

        # The same fit on one rank: the structures are distributed over the ranks, the losses are the same
        mkdir(joinpath(dir, "single"))
        L_single = cd(joinpath(dir, "single")) do
            write_universal_strc_file_configs("strc.h5", nconf=2)
            write_universal_eig_file("eig.h5", nconf=2, band_edges=true)
            Hamster.main(comm, universal_fit_config("strc.h5", "eig.h5"), rank=rank).L_train
        end
        L_two = h5read(joinpath(dir, "fit1", "hamster_out.h5"), "L_train")
        @test L_two ≈ L_single rtol=1e-6

        # Shuffled mini-batches (two batches per rank): all batches of all iterations have a loss
        L_batches = h5read(joinpath(dir, "fit2", "hamster_out.h5"), "L_train")
        @test size(L_batches) == (2, 3) && all(isfinite, L_batches) && all(>(0), L_batches)
    end
end
