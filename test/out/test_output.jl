@testset "Warnings in hamster.out" begin
    mktempdir() do dir
        file = joinpath(dir, "hamster.out")
        logger = Hamster.OutputLogger(Logging.NullLogger(), filename=file)
        Logging.with_logger(logger) do
            @info "not in the output"
            @warn "before the header"
        end
        @test !isfile(file)

        write(file, "header\n")
        Hamster.start_output_log!(logger)
        Logging.with_logger(logger) do
            @warn "first line\nsecond line" n=3
            @warn "first line\nsecond line" n=3
            @warn "already in the output" _group=:hamster_out
            @error "failed"
        end
        Hamster.finish_output_log(logger)
        lines = readlines(file)
        @test lines[1:2] == ["header", "Warning: before the header"]
        @test lines[3:5] == ["Warning: first line", "  second line", "  n = 3"]
        @test lines[6] == "Error: failed"
        @test lines[end] == "The run gave 3 warnings, see the lines starting with \"Warning:\" above."
        @test count(line -> occursin("first line", line), lines) == 1
        @test !any(line -> occursin("already in the output", line) || occursin("not in the output", line), lines)
    end

    @test Hamster.output_logger(1) === Logging.current_logger()
    @test Hamster.output_logger(0) isa Hamster.OutputLogger
    logger = Hamster.OutputLogger(Logging.NullLogger())
    Logging.with_logger(() -> @warn("kept"), logger)
    Logging.with_logger(logger) do
        @test Hamster.output_logger(0) === logger
    end
    @test logger.pending == ["Warning: kept"] && logger.nwarnings == 1

    @test_logs (:warn, "passed on") Logging.with_logger(() -> @warn("passed on"),
                                                       Hamster.OutputLogger(Logging.current_logger(), filename=tempname()))

    mktempdir() do dir
        cd(dir) do
            @test_throws ErrorException Hamster.abort_on_error(() -> error("wrong input"), comm)
            @test occursin("ERROR: wrong input", read("hamster.out", String))
        end
    end
end

@testset "Duration formatting" begin
    @test Hamster.format_duration(0.0) == "0.0 s"
    @test Hamster.format_duration(0.5) == "0.5 s"
    @test Hamster.format_duration(6.0) == "6.0 s"
    @test Hamster.format_duration(495.0) == "8 m 15 s"
    @test Hamster.format_duration(3725.0) == "1 h 02 m"
    @test Hamster.format_duration(90061.0) == "1 d 01 h"
    @test Hamster.format_duration(-5.0) == "0.0 s"
    # values just below a unit boundary round up into the next unit
    @test Hamster.format_duration(59.97) == "1 m 00 s"
    @test Hamster.format_duration(119.6) == "2 m 00 s"
    @test Hamster.format_duration(7199.0) == "2 h 00 m"
    @test Hamster.format_duration(86399.0) == "1 d 00 h"
    # non-finite values do not throw
    @test Hamster.format_duration(NaN) == "-"
    @test Hamster.format_duration(Inf) == "-"
    @test Hamster.format_eta(NaN) == "-"
    # no wall-clock time for estimates below a minute
    @test Hamster.format_eta(1.0) == "1.0 s"
    @test Hamster.format_eta(0.0) == "0.0 s"
    @test occursin(r"^8 m 15 s \(~\d{2}:\d{2}\)$", Hamster.format_eta(495.0))
end

@testset "Status lines in hamster.out" begin
    mktempdir() do dir
        cd(dir) do
            write("hamster.out", "header\n")
            prof = HamsterProfiler(3)
            prof.L_train[1, 1] = 0.3
            prof.timings[1, 1, :] .= [1, 2, 3]
            @capture_out Hamster.print_train_status(prof, 1, 1, write_output=true)
            @capture_out Hamster.print_val_status(prof, 1, write_output=true)
            @capture_out Hamster.print_final_status(prof, verbosity=1, write_output=true)
            lines = readlines("hamster.out")
            @test lines[1] == "header"
            @test lines[2] == "Iteration: 1 / 1 | Loss: 0.3000 | MAE: 0.0000 | BG: 0.0000 | Time: 6.0 s | ETA: 0.0 s"
            @test lines[3] == "   Iteration: 1 / 1 | Val Loss: 0.0000 | Val MAE: 0.0000 | Val BG: 0.0000 | Val Time: 0.0 s"
            @test "Run Finished!" in lines
            @test any(l -> occursin("Final Train Loss: 0.300000", l), lines)
            @test any(l -> occursin("Total Time: 6.0 s", l), lines)

            # without write_output, nothing is appended
            n = length(lines)
            @capture_out Hamster.print_train_status(prof, 1, 1)
            @test length(readlines("hamster.out")) == n
        end
    end

    # no hamster.out present: no file is created
    mktempdir() do dir
        cd(dir) do
            prof = HamsterProfiler(3)
            @capture_out Hamster.print_train_status(prof, 1, 1, write_output=true)
            @capture_out Hamster.print_final_status(prof, verbosity=1, write_output=true)
            @test !isfile("hamster.out")
        end
    end
end

@testset "Header of hamster.out" begin
    mktempdir() do dir
        cd(dir) do
            Hamster.generate_output(Hamster.get_empty_config(), hostnames=["localhost"], seed=42)
            content = read("hamster.out", String)
            @test occursin("Starting Hamster run on", content)
            @test occursin("host(s): \"localhost\"", content)
            @test occursin(r"Hamster version: \S+", content)
            @test occursin("Julia version: $(VERSION)", content)
            @test occursin("RNG seed: 42", content)
        end
    end
    mktempdir() do dir
        cd(dir) do
            Hamster.generate_output(Hamster.get_empty_config(), hostnames=["localhost"])
            @test !occursin("RNG seed", read("hamster.out", String))
        end
    end
end

@testset "set_seed! returns the base seed" begin
    conf = Hamster.get_empty_config()
    # without the seed tag: a random base seed that fits into the Int64 seed tag, broadcast over comm
    seed = Hamster.set_seed!(conf, comm=comm, rank=rank)
    @test seed isa Integer && 1 <= seed <= typemax(Int32)
    # with the seed tag: the base seed is the tag value on every rank
    conf2 = Hamster.get_empty_config()
    Hamster.set_value!(conf2, "seed", 7)
    @test Hamster.set_seed!(conf2, rank=3) == 7
    @test Hamster.set_seed!(conf2, comm=comm, rank=rank) == 7
end
