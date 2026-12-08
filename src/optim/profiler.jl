"""
    HamsterProfiler

A data structure for tracking and managing profiling information during an iterative process, including loss, timing, and verbosity settings.

# Fields
- `L_train::Matrix{Float64}`: A 2D array where each row corresponds to training loss values for a specific batch across iterations.
- `L_val::Vector{Float64}`: A 1D array containing validation loss values across iterations.
- `printeachbatch::Bool`: Indicates whether to print detailed status updates for each batch during training.
- `printeachiter::Int64`: Specifies the frequency (in number of iterations) at which status updates are printed.
- `timings::Array{Float64, 3}`: A 3D array storing timing information:
  - First dimension: batches.
  - Second dimension: iterations.
  - Third dimension: additional timing steps or phases within each iteration.
- `val_times::Vector{Float64}`: A 1D array containing validation timing information for each iteration.
- `param_values::Vector{Float64}`: A 2D array where each column stores the parameter values for a given iteration.

# Usage
The `HamsterProfiler` struct is used in training workflows to:
- Record and track training and validation loss values.
- Measure and store timing data for profiling purposes.
- Control the verbosity and frequency of printed status updates.
"""
struct HamsterProfiler
    L_train :: Matrix{Float64}
    L_train_system :: Dict{String, Matrix{Float64}}
    L_val :: Vector{Float64}
    L_val_system :: Dict{String, Vector{Float64}}
    L_train_MAE :: Matrix{Float64}
    L_train_system_MAE :: Dict{String, Matrix{Float64}}
    L_val_MAE :: Vector{Float64}
    L_val_system_MAE :: Dict{String, Vector{Float64}}
    L_train_BG :: Matrix{Float64}
    L_train_system_BG :: Dict{String, Matrix{Float64}}
    L_val_BG :: Vector{Float64}
    L_val_system_BG :: Dict{String, Vector{Float64}}
    printeachbatch :: Bool
    printeachiter :: Int64
    timings :: Array{Float64, 3}
    val_times :: Vector{Float64}
    param_values :: Matrix{Float64}
end

"""
    HamsterProfiler(Ntimes, conf=get_empty_config(); Nbatch=get_nbatch(conf), Niter=get_niter(conf), printeachbatch=get_printeachbatch(conf), printeachiter=get_printeachiter(conf))

A constructor function for initializing a `HamsterProfiler` instance.

# Arguments
- `Ntimes::Int`: The number of timing measurements to store for each batch and iteration.
- `conf::Dict`: A configuration dictionary (optional). Default is the result of `get_empty_config()`.
- `Nbatch::Int`: The number of batches (optional). Default is determined by the value of `get_nbatch(conf)`.
- `Niter::Int`: The number of iterations (optional). Default is determined by the value of `get_niter(conf)`.
- `printeachbatch::Bool`: A flag to determine whether to print detailed status for each batch (optional). Default is determined by the value of `get_printeachbatch(conf)`.
- `printeachiter::Int`: Specifies the frequency of printing status updates (optional). Default is determined by the value of `get_printeachiter(conf)`.
- `Nparams::Int`: The number of parameters that are optimized.

# Returns
- An instance of the `HamsterProfiler` struct.
"""
function HamsterProfiler(Ntimes, conf=get_empty_config(); Nbatch=get_nbatch(conf), Niter=get_niter(conf), 
    printeachbatch=get_printeachbatch(conf), printeachiter=get_printeachiter(conf), Nparams=1)
    
    return HamsterProfiler( zeros(Nbatch, Niter),
                            Dict{String, Matrix{Float64}}(),
                            zeros(Niter),
                            Dict{String, Vector{Float64}}(),
                            zeros(Nbatch, Niter),
                            Dict{String, Matrix{Float64}}(),
                            zeros(Niter),
                            Dict{String, Vector{Float64}}(),
                            zeros(Nbatch, Niter),
                            Dict{String, Matrix{Float64}}(),
                            zeros(Niter),
                            Dict{String, Vector{Float64}}(),
                            printeachbatch,
                            printeachiter,
                            zeros(Nbatch, Niter, Ntimes),
                            zeros(Niter),
                            zeros(Nparams, Niter))
end

"""
    print_train_status(prof, iter, batch_id; verbosity=1)

Prints the training status during an iterative training process, including loss, timing, and iteration progress.

# Arguments
- `prof`: A profiling object containing training data, configuration, and timing information. Expected fields include:
  - `L_train`: A 2D array where each row corresponds to batch loss values across iterations.
  - `timings`: A 3D array of timing data, where the first dimension corresponds to batch timing, the second to iteration, and the third to another dimension (e.g., steps or phases).
  - `printeachbatch`: A boolean indicating whether to print details for every batch.
  - `printeachiter`: A boolean indicating whether to print details for iterations only.
- `iter::Int`: The current iteration number.
- `batch_id::Int`: The current batch identifier (use `0` if not using batches).
- `verbosity::Int` (optional): Controls the level of detail in the output. Default is `1`.
- `write_output::Bool` (optional): Also append the printed line to `hamster.out`. Default is `false`.
"""
function print_train_status(prof, iter, batch_id; verbosity=1, write_output=false)
    Nbatch, Niter = size(prof.L_train)

    printit = decide_printit(batch_id, Nbatch, iter, prof.printeachbatch, prof.printeachiter; verbosity=verbosity)

    time_iter = sum(prof.timings[batch_id, iter, :])

    time_so_far = sum(prof.timings[:, 1:iter-1, :]) + sum(prof.timings[1:batch_id, iter, :])
    batches_so_far = (iter - 1) * Nbatch + batch_id
    batches_left = (Niter - iter) * Nbatch + Nbatch - batch_id
    time_left = time_so_far / batches_so_far * batches_left
    if iter > 1     # account for validation time (only for iter > 1 since validation is performed after training print)
        time_left += sum(prof.val_times[1:iter-1]) / (iter - 1) * (Niter - iter + 1)
    end

    if printit && prof.printeachbatch
        print_iteration_status(iter, Niter, batch_id, Nbatch, prof.L_train[batch_id, iter], prof.L_train_MAE[batch_id, iter], prof.L_train_BG[batch_id, iter], time_iter, time_left; write_output=write_output)
    elseif printit && !prof.printeachbatch
        print_iteration_status(iter, Niter, 0, 0, mean(prof.L_train[:, iter]), mean(prof.L_train_MAE[:, iter]), mean(prof.L_train_BG[:, iter]), time_iter, time_left; write_output=write_output)
    end
end

"""
    print_val_start(; verbosity=1)

Prints a message indicating the start of the model validation process.

# Arguments
- `verbosity`: (optional) An integer controlling the level of output. If `verbosity > 0`, the message "Validating model..." will be printed. Default is `1`.
- `write_output` (optional): Also append the printed line to `hamster.out`. Default is `false`.
"""
function print_val_start(prof, iter; verbosity=1, write_output=false)
    printit = decide_printit(1, 1, iter, prof.printeachbatch, prof.printeachiter; verbosity=verbosity)
    if printit
        line = "   Validating model..."
        println(line)
        write_output && log_to_hamster_out(line)
    end
end

"""
    print_val_status(prof, iter; verbosity=1)

Prints the validation loss and the time taken for validation at a specific iteration during the training process.

# Arguments
- `prof`: A `HamsterProfiler` object that contains profiling information, including the validation loss (`L_val`) and validation times (`val_times`).
- `iter`: The current iteration number in the training process.
- `verbosity`: (optional) An integer controlling the level of output. If `verbosity > 0`, the validation status will be printed. Default is `1`.
- `write_output` (optional): Also append the printed line to `hamster.out`. Default is `false`.
"""
function print_val_status(prof, iter; verbosity=1, write_output=false)
    _, Niter = size(prof.L_train)
    printit = decide_printit(1, 1, iter, prof.printeachbatch, prof.printeachiter; verbosity=verbosity)
    if printit
        line = @sprintf("   Iteration: %d / %d | Val Loss: %.4f | Val MAE: %.4f | Val BG: %.4f | Val Time: %s", iter, Niter, prof.L_val[iter], prof.L_val_MAE[iter], prof.L_val_BG[iter], format_duration(prof.val_times[iter]))
        println(line)
        flush(stdout)       # stdout redirected to a file (jobs) is buffered otherwise
        write_output && log_to_hamster_out(line)
    end
end

"""
    print_iteration_status(iter, Niter, batch_id, Nbatch, L_train, L_train_MAE, L_train_BG, time_iter, time_left; write_output=false)

Prints the current status of an iterative process, including iteration number, batch details, loss, and timing information.

# Arguments
- `iter::Int`: The current iteration number.
- `Niter::Int`: The total number of iterations.
- `batch_id::Int`: The current batch identifier (use `0` if not using batches).
- `Nbatch::Int`: The total number of batches (use `0` if not using batches).
- `L_train::Union{Float64, Int}`: The current training loss value. Use `0` if loss is not being reported.
- `L_train_MAE`, `L_train_BG`: The mean absolute error and the band gap error of the current iteration or batch.
- `time_iter::Float64`: Time elapsed for the current iteration, in seconds.
- `time_left::Float64`: Estimated time remaining to complete the process, in seconds.
- `write_output::Bool` (optional): Also append the printed line to `hamster.out`. Default is `false`.

# Behavior
The function adapts its printed output based on the values of `batch_id` and `L_train`:
1. **No batches and loss reported**:
   - Prints iteration number, total iterations, loss, iteration time, and estimated time left.
2. **No batches, no loss reported**:
   - Prints iteration number, total iterations, iteration time, and estimated time left.
3. **With batches and loss reported**:
   - Prints batch number, total batches, iteration number, total iterations, loss, iteration time, and estimated time left.
4. **With batches, no loss reported**:
   - Prints batch number, total batches, iteration number, total iterations, iteration time, and estimated time left.
"""
function print_iteration_status(iter, Niter, batch_id, Nbatch, L_train, L_train_MAE, L_train_BG, time_iter, time_left; write_output=false)
    line = if L_train ≠ 0 && batch_id == 0
        @sprintf("Iteration: %d / %d | Loss: %.4f | MAE: %.4f | BG: %.4f | Time: %s | ETA: %s", iter, Niter, L_train, L_train_MAE, L_train_BG, format_duration(time_iter), format_eta(time_left))
    elseif batch_id == 0 && L_train == 0
        @sprintf("Iteration: %d / %d | Time: %s | ETA: %s", iter, Niter, format_duration(time_iter), format_eta(time_left))
    elseif L_train ≠ 0 && batch_id ≠ 0
        @sprintf("Batch %d / %d | Iteration: %d / %d | Loss: %.4f | MAE: %.4f | BG: %.4f | Time: %s | ETA: %s", batch_id, Nbatch, iter, Niter, L_train, L_train_MAE, L_train_BG, format_duration(time_iter), format_eta(time_left))
    else
        @sprintf("Batch %d / %d | Iteration: %d / %d | Time: %s | ETA: %s", batch_id, Nbatch, iter, Niter, format_duration(time_iter), format_eta(time_left))
    end
    println(line)
    flush(stdout)           # stdout redirected to a file (jobs) is buffered otherwise
    write_output && log_to_hamster_out(line)
    return nothing
end

"""
    print_start_message(prof)

Prints a message indicating the start of a run, along with the total number of iterations.

# Arguments
- `prof`: A HamsterProfiler instance.
- `verbosity` (optional): If `verbosity > 0`, the message is printed. Default is `1`.
- `write_output` (optional): Also append the printed block to `hamster.out`. Default is `false`.
"""
function print_start_message(prof::HamsterProfiler; verbosity=1, write_output=false)
    Nbatch, Niter = size(prof.L_train)
    if verbosity > 0
        lines = ["========================================",
                 "Run Starting!",
                 "Initializing HamsterProfiler...",
                 @sprintf("Total Iterations: %d", Niter),
                 @sprintf("Total Batches per Iteration: %d", Nbatch),
                 "========================================"]
        foreach(println, lines)
        flush(stdout)
        write_output && foreach(log_to_hamster_out, lines)
    end
end

"""
    print_final_status(prof)

Prints the final loss, the total time elapsed, and a message indicating that the run has finished.

# Arguments
- `prof`: A HamsterProfiler instance used to compute `final_loss` and `total_time`.
- `verbosity` (optional): If `verbosity > 0`, the summary is printed. Default is `1`.
- `write_output` (optional): Also append the printed block to `hamster.out`. Default is `false`.
"""
function print_final_status(prof; verbosity=1, iter=size(prof.L_train, 2), write_output=false)
    total_time = sum(prof.timings) + sum(prof.val_times)
    forward_time = sum(prof.timings[:, :, 1])
    backward_time = sum(prof.timings[:, :, 2])
    update_time = sum(prof.timings[:, :, 3])
    val_time = sum(prof.val_times)

    # Losses of iteration `iter` (the last one, or the restored one with early stopping)
    final_train_loss = mean(prof.L_train[:, iter])
    final_val_loss = prof.L_val[iter]
    final_train_loss_MAE = mean(prof.L_train_MAE[:, iter])
    final_val_loss_MAE = prof.L_val_MAE[iter]
    final_train_loss_BG = mean(prof.L_train_BG[:, iter])
    final_val_loss_BG = prof.L_val_BG[iter]
    if verbosity > 0
        lines = String["", "========================================", "Run Finished!",
                       @sprintf("Final Train Loss: %.6f", final_train_loss),
                       @sprintf("Final Train MAE: %.6f", final_train_loss_MAE),
                       @sprintf("Final Train BG: %.6f", final_train_loss_BG)]
        if final_val_loss ≠ 0
            push!(lines, @sprintf("Final Val Loss: %.6f", final_val_loss), @sprintf("Final Val MAE: %.6f", final_val_loss_MAE),
                  @sprintf("Final Val BG: %.6f", final_val_loss_BG))
        end
        push!(lines, "Total Time: " * format_duration(total_time))
        if verbosity > 1
            push!(lines, "Forward Time: " * format_duration(forward_time))
            push!(lines, "Backward Time: " * format_duration(backward_time))
            push!(lines, "Update Time: " * format_duration(update_time))
            push!(lines, "Validation Time: " * format_duration(val_time))
        end
        push!(lines, "========================================")
        foreach(println, lines)
        flush(stdout)
        write_output && foreach(log_to_hamster_out, lines)
    end
end

"""
    decide_printit(batch_id, Nbatch, iter, printeachbatch, printeachiter; verbosity=verbosity)

Determines whether to print status updates based on the current iteration, batch, and verbosity settings.

# Arguments
- `batch_id::Int`: The current batch identifier.
- `Nbatch::Int`: The total number of batches.
- `iter::Int`: The current iteration number.
- `printeachbatch::Bool`: Whether to print at the end of each batch.
- `printeachiter::Int`: Interval for printing during iterations if `printeachbatch` is false.
- `verbosity::Int`: (Keyword argument) The verbosity level. Printing is disabled if `verbosity` is less than 1.

# Returns
- `Bool`: `true` if a status update should be printed, `false` otherwise.

# Behavior
1. If `verbosity < 1`, printing is disabled and the function returns `false`.
2. If `printeachbatch` is `true`, the function always returns `true`.
3. Otherwise, printing occurs only if:
   - The current batch is the last batch (`batch_id == Nbatch`), and
   - The current iteration number (`iter`) is a multiple of `printeachiter`.
"""
function decide_printit(batch_id, Nbatch, iter, printeachbatch, printeachiter; verbosity=1)
    if verbosity < 1
        return false
    else
        if printeachbatch
            return true
        else
            return batch_id == Nbatch && mod(iter, printeachiter) == 0
        end
    end
end

"""
    write_prof(prof::HamsterProfiler; filename="hamster_out.h5")

Write the contents of a `HamsterProfiler` object to an HDF5 file (only if `rank==0`).

# Arguments
- `prof::HamsterProfiler`: The profiler instance.
- `filename::String="hamster_out.h5"`: Path to the HDF5 file to write.
"""
function save(prof::HamsterProfiler, rank=0; filename="hamster_out.h5")
    if rank == 0
        h5open(filename, "cw") do file
            replace_dataset!(file, "L_train", prof.L_train)
            replace_dataset!(file, "L_val", prof.L_val)
            replace_dataset!(file, "L_train_MAE", prof.L_train_MAE)
            replace_dataset!(file, "L_val_MAE", prof.L_val_MAE)
            replace_dataset!(file, "L_train_BG", prof.L_train_BG)
            replace_dataset!(file, "L_val_BG", prof.L_val_BG)
            replace_dataset!(file, "timings", prof.timings)
            replace_dataset!(file, "val_times", prof.val_times)
            replace_dataset!(file, "param_values", prof.param_values)

            if length(prof.L_train_system) > 1
                # Losses per system, in the group of the system
                per_system = (("L_train", prof.L_train_system), ("L_val", prof.L_val_system),
                              ("L_train_MAE", prof.L_train_system_MAE), ("L_val_MAE", prof.L_val_system_MAE),
                              ("L_train_BG", prof.L_train_system_BG), ("L_val_BG", prof.L_val_system_BG))
                for (name, losses) in per_system, (system, L_system) in losses
                    g = haskey(file, system) ? file[system] : create_group(file, system)
                    replace_dataset!(g, name, L_system)
                end
            end

            # write scalars as attributes
            replace_attribute!(file, "printeachbatch", prof.printeachbatch)
            replace_attribute!(file, "printeachiter", prof.printeachiter)
        end
    end
end
"""
    replace_dataset!(parent, name, value)

Write `value` as the dataset `name` of the HDF5 file or group `parent`, replacing an existing dataset of that name.
"""
function replace_dataset!(parent, name, value)
    haskey(parent, name) && delete_object(parent, name)
    parent[name] = value
end

"""
    replace_attribute!(object, name, value)

Write `value` as the attribute `name` of the HDF5 file, group or dataset `object`, replacing an existing attribute of
that name.
"""
function replace_attribute!(object, name, value)
    haskey(attributes(object), name) && delete_attribute(object, name)
    attributes(object)[name] = value
end
