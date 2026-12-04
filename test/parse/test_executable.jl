@testset "hamster executable" begin
    hamster = joinpath(pkgdir(Hamster), "hamster")
    if Sys.isunix() && isfile(hamster)
        version_output = read(`$hamster --version`, String)
        @test occursin("Hamster.jl $(pkgversion(Hamster))", version_output)
        @test occursin("path:  $(pkgdir(Hamster))", version_output)

        help_output = read(`$hamster --help`, String)
        @test occursin("Usage:", help_output)
        @test all(occursin(command, help_output) for command in ("--install", "--update", "--version", "--help"))
        @test read(`$hamster -h`, String) == help_output

        @test occursin("--no-pull", read(`$hamster --update --help`, String))
        @test occursin("--add_test_exec", read(`$hamster --install --help`, String))
        @test occursin("Hamster.jl", read(`$hamster -t 2 --version`, String))
        @test !success(pipeline(`$hamster --update --precompile`, stderr=devnull))
        @test !success(pipeline(`$hamster --precompile --no-pull`, stderr=devnull))
    end
end

@testset "Memory limit of the cgroup and heap size hint" begin
    mktempdir() do dir
        # cgroup v2 of the process /job/step: the smallest memory.max of it and its parents ("max": no limit)
        cgroup_file, root = joinpath(dir, "cgroup"), joinpath(dir, "fs")
        write(cgroup_file, "1:cpu:/other\n0::/job/step\n")
        mkpath(joinpath(root, "job", "step"))
        write(joinpath(root, "job", "step", "memory.max"), "max\n")
        write(joinpath(root, "job", "memory.max"), "4294967296\n")
        write(joinpath(root, "memory.max"), "8589934592\n")
        @test Hamster.cgroup_memory_limit(cgroup_file=cgroup_file, root=root) == 4294967296
        rm(joinpath(root, "job", "memory.max"))
        @test Hamster.cgroup_memory_limit(cgroup_file=cgroup_file, root=root) == 8589934592
        # Unreadable limits and processes without cgroup: no limit
        write(joinpath(root, "memory.max"), "unknown\n")
        @test isnothing(Hamster.cgroup_memory_limit(cgroup_file=cgroup_file, root=root))
        @test isnothing(Hamster.cgroup_memory_limit(cgroup_file=joinpath(dir, "missing"), root=root))
    end

    # The memory of the Slurm job (below the memory of the node) sets the heap size hint of the garbage collector
    if Base.JLOptions().heap_size_hint == 0 && isempty(get(ENV, "JULIA_HEAP_SIZE_HINT", ""))
        max_memory = ccall(:jl_gc_get_max_memory, UInt64, ())
        mem_mb = floor(Int64, Sys.total_memory() / 2^20) - 1
        cgroup_limit = Hamster.cgroup_memory_limit()
        memory = min(Float64(Sys.total_memory()), mem_mb * 2.0^20, isnothing(cgroup_limit) ? Inf : Float64(cgroup_limit))
        try
            withenv("SLURM_MEM_PER_NODE" => string(mem_mb)) do
                @test_logs (:info, r"Heap size hint of the garbage collector: .* GiB per rank \(1 ranks share") Hamster.set_heap_size_hint!(comm, rank=0, verbosity=1)
            end
            @test ccall(:jl_gc_get_max_memory, UInt64, ()) ≈ max(0.8 * memory - 2^30, 0.5 * memory) rtol=1e-6
        finally
            ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), max_memory)
        end
    end
end
