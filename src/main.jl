"""
    main(comm, conf; rank=0, nranks=1, num_nodes=1, verbosity=get_verbosity(conf))

Run the calculation of the config `conf` (standard run, optimization or hyperparameter optimization, see
[`decide_which_task_to_perform`](@ref Hamster.decide_which_task_to_perform)) on all ranks of `comm` and return its
profiler. The temporary files go to a new folder `hamster_tmp_<random>` in the run folder (see
[`TEMP_DIR`](@ref Hamster.TEMP_DIR)), which is removed at the end; with one rank also if the run fails. On rank 0, the
warnings and errors of the run are also written to `hamster.out` (see [`OutputLogger`](@ref Hamster.OutputLogger)), as are
the printed status lines of the calculation and its final summary on rank 0.
"""
function main(comm, conf; rank=0, nranks=1, num_nodes=1, verbosity=get_verbosity(conf))
    # Clear output files from previous Hamster runs
    clear_hamster_output()

    temp_dir = rank == 0 ? basename(mktempdir(pwd(), prefix="hamster_tmp_", cleanup=false)) : ""
    temp_dir = MPI.bcast(temp_dir, 0, comm)
    TEMP_DIR[] = temp_dir
    logger = output_logger(rank)
    out = try
        Logging.with_logger(logger) do
            run_main(comm, conf, rank=rank, nranks=nranks, num_nodes=num_nodes, verbosity=verbosity)
        end
    catch
        start_output_log!(logger)
        # No barrier: other ranks may be stuck in another collective call
        MPI.Comm_size(comm) == 1 && rm(temp_dir, recursive=true, force=true)
        TEMP_DIR[] = "tmp"
        rethrow()
    end
    MPI.Barrier(comm)
    rank == 0 && rm(temp_dir, recursive=true, force=true)
    TEMP_DIR[] = "tmp"
    finish_output_log(logger)
    return out
end

"""
    abort_on_error(f, comm)

Run `f()`. If it throws an error, add the error to `hamster.out`. With several ranks in `comm`, print the error and
stack trace of this rank and stop all ranks with `MPI.Abort` (exit code 1). Otherwise the other ranks would wait in
their next collective call until the job's time limit. With one rank the error is rethrown. Used by the `hamster`
command; `main` itself throws errors normally.
"""
function abort_on_error(f, comm)
    try
        return f()
    catch err
        nranks = MPI.Comm_size(comm)
        rank = MPI.Comm_rank(comm)
        try
            open(file -> println(file, "\nERROR", nranks > 1 ? " on MPI rank $rank" : "", ": ",
                                 first(split(sprint(showerror, err), '\n'))), "hamster.out", "a")
        catch
        end
        nranks == 1 && rethrow()
        message = sprint(showerror, err, catch_backtrace())
        println(stderr, "\nERROR on MPI rank $rank (aborting all ranks):\n", message)
        flush(stderr)
        MPI.Abort(comm, 1)
    end
end

"""
    run_main(comm, conf; rank=0, nranks=1, num_nodes=1, verbosity=get_verbosity(conf))

The part of [`main`](@ref Hamster.main) that runs in the temporary folder of the run: output header, the calculation
and the combination of the per-structure eigenvalue files.
"""
function run_main(comm, conf; rank=0, nranks=1, num_nodes=1, verbosity=get_verbosity(conf))
    seed = set_seed!(conf, comm=comm, rank=rank)
    set_heap_size_hint!(comm, rank=rank, verbosity=verbosity)
    # Before the settings are written, so that hamster.out lists the settings of the loaded model
    get_load_model(conf) && load_model!(conf, comm, rank=rank)
    hostname = readchomp(`hostname`)
    hostnames = MPI.gather(hostname, comm, root=0)
    num_gpus = get_num_gpus(conf, comm, hostname)
    # On every rank (Julia's default is half of the threads); the loops over k-points set their own
    BLAS.set_num_threads(1)
    set_threads_per_kpoint!(get_threads_per_kpoint(conf))
    if rank == 0
        generate_output(conf, hostnames=hostnames, seed=seed)
        start_output_log!()
        julia_num_threads = Threads.nthreads()

        Nconf = get_Nconf(conf)
        write_block_summary("Parallelization", num_nodes=num_nodes, num_gpus=num_gpus, nhamster=nranks, 
            nstrc_per_hamster=round(Int64, Nconf/nranks), nstrc_per_node=round(Int64, Nconf/num_nodes), 
            julia_num_threads=julia_num_threads,
            threads_per_kpoint=(n = get_threads_per_kpoint(conf); n == 0 ? "auto" : n))
    
        blocks_to_write = string.(vcat(["Options"], keys(conf.blocks)...))
        filter!(block -> block ∈ unique([tag.block for tag in CONFIG_TAGS]), blocks_to_write)
        write_config_tags(conf; blocks=blocks_to_write, show_desc=true)
    end

    task = decide_which_task_to_perform(conf)
    out = run_calculation(task, comm, conf, rank=rank, nranks=nranks)
    save(out, rank, filename="hamster_out.h5")
    if rank == 0
        collapse_time = @elapsed collapse_eigenvalue_files(conf)
        # COV_EXCL_START
        if verbosity > 1
            println(" Final write time: $collapse_time s")
        end
        # COV_EXCL_STOP
    end
    return out
end

"""
    collapse_eigenvalue_files(conf)

Combine the eigenvalue (and eigenvector, if `save_vecs`) files of the single structures in the temporary folder into
`Es.dat` (`vs.dat`). With several systems (`train_mode = universal`), every system gets its own file `Es_<system>.dat`
(`vs_<system>.dat`), because the systems have different numbers of bands.
"""
function collapse_eigenvalue_files(conf)
    systems = get_systems(conf)
    files = get_save_vecs(conf) ? ["Es", "vs"] : ["Es"]
    for str in files, system in systems
        outname = length(systems) > 1 ? "$(str)_$system" : str
        collapse_files_with(str, location=temp_path(system), outname=outname)
    end
end

"""
    decide_which_task_to_perform(conf::Config)

Given a `Config` instance, decides which type of calculation is to be performed based on certain tags in the input file.

# Details
- An `Optimizer` without a `HyperOpt` block tells Hamster to run a parameter optimization.
- An `Optimizer` with a `HyperOpt` block tells Hamster to run a hyperparameter optimization.
- Otherwise, a standard calculation is performed.
"""
function decide_which_task_to_perform(conf::Config)
    if haskey(conf, "Optimizer") && !haskey(conf, "HyperOpt")
        return Val{:optimization}()
    elseif haskey(conf, "Optimizer") && haskey(conf, "HyperOpt")
        return Val{:hyper_optimization}()
    else
        return Val{:standard}()
    end
    error("Your given configuration does not specify which calculation to perform. Check your input!")
end

"""
    cgroup_memory_limit(; cgroup_file="/proc/self/cgroup", root="/sys/fs/cgroup") -> Union{UInt64, Nothing}

Returns the smallest memory limit (`memory.max`, cgroup v2) of the cgroup of this process and all its parent cgroups, or
`nothing` if there is none (or it cannot be read). Slurm sets the memory limit of a job (`--mem`) on the cgroup of the job,
a parent of the cgroup of the job step, which Julia itself does not take into account. `cgroup_file` (the cgroup of the
process) and `root` (the mount point of the cgroup file system) are only changed in the tests.
"""
function cgroup_memory_limit(; cgroup_file="/proc/self/cgroup", root="/sys/fs/cgroup")
    limit = nothing
    try
        isfile(cgroup_file) || return nothing
        for line in eachline(cgroup_file)
            startswith(line, "0::") || continue
            path = String(line[4:end])
            while true
                file = joinpath(root, lstrip(path, '/'), "memory.max")
                if isfile(file)
                    value = strip(read(file, String))
                    if value != "max"
                        bytes = parse(UInt64, value)
                        limit = limit === nothing ? bytes : min(limit, bytes)
                    end
                end
                (path == "/" || isempty(path)) && break
                path = dirname(path)
            end
        end
    catch
        return limit
    end
    return limit
end

"""
    set_heap_size_hint!(comm; rank=0, verbosity=1)

Sets the heap size hint of the garbage collector (as `julia --heap-size-hint`) to the share of this rank of the memory
of its node when several ranks share a node or the memory is limited (e.g. by the `--mem` of a Slurm job).
Without it, every rank assumes that it can use the whole memory of the node and only collects its garbage late,
such that the ranks of a node together run out of memory although their live data would fit.

The memory of the node is the smallest of the physical memory, the cgroup limit (see `cgroup_memory_limit`) and
`SLURM_MEM_PER_NODE`. Every rank gets `0.8 × memory / nranks_on_node - 1 GiB` (but at least half of its share), where
1 GiB accounts for the memory outside of the heap (Julia runtime, compiled code, MPI buffers).
Nothing is changed if the hint was given at startup (`julia --heap-size-hint` or the environment variable
`JULIA_HEAP_SIZE_HINT`).

Setting the limit at runtime (`jl_gc_set_max_memory`) makes the garbage collector collect earlier, but it is weaker than
setting it at startup: Julia also adapts its collection heuristics to a hint given at startup. Prefer a hint at startup for
large runs, e.g. in the Slurm job script (with a margin, since a hint below the live data makes every allocation trigger
a collection, which slows the run down drastically):
```bash
export JULIA_HEAP_SIZE_HINT=\$(( SLURM_MEM_PER_NODE * 7 / 10 / SLURM_NTASKS_PER_NODE ))M
```
"""
function set_heap_size_hint!(comm; rank=0, verbosity=1)
    (Base.JLOptions().heap_size_hint > 0 || !isempty(get(ENV, "JULIA_HEAP_SIZE_HINT", ""))) && return nothing
    node_comm = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(comm))
    nranks_node = MPI.Comm_size(node_comm)
    MPI.free(node_comm)

    physical = UInt64(Sys.total_physical_memory())
    memory = min(physical, UInt64(Sys.total_memory()))
    cgroup_limit = cgroup_memory_limit()
    cgroup_limit !== nothing && (memory = min(memory, cgroup_limit))
    slurm_mem = tryparse(Int64, get(ENV, "SLURM_MEM_PER_NODE", ""))
    slurm_mem !== nothing && slurm_mem > 0 && (memory = min(memory, UInt64(slurm_mem) * 2^20))
    # A single unconstrained process keeps the default of Julia
    (nranks_node == 1 && memory == physical) && return nothing

    share = memory / nranks_node
    hint = max(0.8 * share - 2^30, 0.5 * share)
    ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), floor(UInt64, hint))
    if rank == 0 && verbosity > 0
        @info @sprintf("Heap size hint of the garbage collector: %.2f GiB per rank (%d ranks share %.1f GiB on node of rank 0)",
                       hint / 2^30, nranks_node, memory / 2^30)
    end
    return nothing
end
