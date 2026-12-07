"""
    optimize_model!(ham_train, ham_val, optim, dl, prof, conf=get_empty_config(); verbosity=get_verbosity(conf), Nbatch=get_nbatch(conf), validate=get_validate(conf), rank=0, nranks=1)

Optimizes the model by performing training and optional validation steps.

# Arguments
- `ham_train`: The Hamiltonian model used for training.
- `ham_val`: The Hamiltonian model used for validation (optional).
- `optim`: An optimization configuration, including the optimizer and its settings.
- `dl`: A data loader object containing the training data.
- `prof`: A profiler object used to store training and validation information.
- `comm`: The MPI communicator.
- `conf`: A `Config` instance.
- `verbosity`: The level of verbosity for logging.
- `Nbatch`: The number of batches per training iteration, the same on all ranks (see
  [`get_number_of_batches`](@ref Hamster.get_number_of_batches)).
- `validate`: A flag indicating whether to perform validation during training.
- `write_output`: If `true`, rank 0 also appends the printed status lines and the final summary to `hamster.out`.

# Workflow
1. Print the start message.
2. For each training iteration, split the training data into batches (see
   [`get_local_batches`](@ref Hamster.get_local_batches)) and perform training steps.
3. Optionally validate the model after each training iteration.
4. Print the final status once training is complete.

# Returns
- Updates the HamsterProfiler `prof` and the model parameters in `ham_train` and `ham_val`.
"""
function optimize_model!(ham_train, ham_val, optim, dl, prof, comm, conf=get_empty_config(); verbosity=get_verbosity(conf), Nbatch=get_nbatch(conf), validate=get_validate(conf), valeachiter=get_valeachiter(conf), rank=0, nranks=1, write_output=false)
    # The status lines are written to hamster.out on rank 0 only
    wout = write_output && rank == 0
    print_start_message(prof; verbosity=verbosity, write_output=wout)
    for iter in 1:optim.Niter
        iter_begin = MPI.Wtime()
        for (batch_id, indices) in enumerate(get_local_batches(ham_train.Nstrc, Nbatch))
            train_step!(ham_train, indices, optim, dl.train_data, prof, iter, batch_id, comm, conf, rank=rank, nranks=nranks)
            print_train_status(prof, iter, batch_id, verbosity=verbosity, write_output=wout)
        end
        if validate && mod(iter, valeachiter) == 0
            print_val_start(prof, iter, verbosity=verbosity, write_output=wout)
            copy_params!(ham_val, ham_train)
            val_step!(ham_val, optim.val_loss, dl.val_data, prof, iter, comm, rank=rank, nranks=nranks, valeachiter=valeachiter, conf=conf)
            print_val_status(prof, iter, verbosity=verbosity, write_output=wout)
        end
        MPI.Barrier(comm)
        iter_time = MPI.Wtime() - iter_begin
        if verbosity > 1 && rank == 0; println("Iteration time: $(format_duration(iter_time))"); end
    end
    if get_offset(conf) && get_onsite_shift(conf) == "end"
        shift_onsite_params!(ham_train, optim.loss, comm, val_loss=optim.val_loss, rank=rank, verbosity=verbosity)
    end
    print_final_status(prof; verbosity=verbosity, write_output=wout)
end

"""
    average_system_offsets(systems_offsets, comm; rank=0)

Averages the energy offsets per system over all ranks. `systems_offsets` holds the local `(system, offset)` pairs;
every rank receives the `Dict` of system => mean offset.
"""
function average_system_offsets(systems_offsets, comm; rank=0)
    all_systems_offsets = MPI.gather(systems_offsets, comm, root=0)
    all_systems_offsets = MPI.bcast(rank == 0 ? reduce(vcat, all_systems_offsets) : nothing, comm, root=0)
    sums = Dict{String, Float64}()
    counts = Dict{String, Int}()
    for (system, offset) in all_systems_offsets
        sums[system] = get(sums, system, 0.0) + offset
        counts[system] = get(counts, system, 0) + 1
    end
    return Dict(system => sums[system] / counts[system] for system in keys(sums))
end

"""
    shift_onsite_params!(ham, loss::Loss, comm; val_loss=nothing, rank=0, verbosity=1)

Subtracts the mean energy offset across systems from the diagonal onsite parameters of the `TBModel` in `ham`. The
offsets (model minus reference) stored in `loss.offsets` are averaged per system first, so that every system counts
once. As the diagonal onsites enter H as an identity block, this shifts the TB spectra rigidly onto the reference
energies on average. The offsets stored in `loss` (and in `val_loss`, which do not enter the mean) are shifted
accordingly. Nothing is done if the TB parameters are not updated.
"""
function shift_onsite_params!(ham, loss::Loss, comm; val_loss=nothing, rank=0, verbosity=1)
    any(model -> model isa TBModel && any(model.update), ham.models) || return
    all_systems_offsets = MPI.gather(collect(pairs(loss.offsets)), comm, root=0)
    Δ = Ref(0.0)
    if rank == 0
        offsets = isempty(all_systems_offsets) ? [] : reduce(vcat, all_systems_offsets)
        sums = Dict{String, Float64}()
        counts = Dict{String, Int}()
        for (system, offset) in offsets
            sums[system] = get(sums, system, 0.0) + offset
            counts[system] = get(counts, system, 0) + 1
        end
        Δ[] = isempty(sums) ? 0.0 : mean(sums[system] / counts[system] for system in keys(sums))
    end
    Δ = MPI.Bcast!(Δ, 0, comm)[]

    for model in ham.models
        model isa TBModel || continue
        for (v, label) in enumerate(model.param_labels)
            if label.nnlabel == 0 && label.overlap_label[3] == 0
                model.params[v] -= Δ
            end
        end
    end
    for (key, val) in loss.offsets; loss.offsets[key] = val - Δ; end
    isnothing(val_loss) || (for (key, val) in val_loss.offsets; val_loss.offsets[key] = val - Δ; end)
    if rank == 0 && verbosity > 1; println(" Onsite shift: $(-Δ) eV"); end
end

"""
    get_number_of_batches(nbatch, Nstrc, comm; rank=0)

The number of batches per iteration of a fit with `nbatch` batches requested and `Nstrc` training structures on this
rank. Every rank splits its own structures into batches and every batch ends with collective MPI calls, so all ranks
must run the same number of batches. It is at most the largest number of training structures of a rank; then every
batch contains structures of at least one rank. A smaller number than `nbatch` is reported with a warning.
"""
function get_number_of_batches(nbatch, Nstrc, comm; rank=0)
    nbatch ≥ 1 || error("nbatch = $nbatch: the number of batches must be at least 1.")
    Nstrc_max = MPI.Allreduce(Nstrc, max, comm)
    if nbatch > Nstrc_max && rank == 0
        @warn "nbatch = $nbatch is larger than the number of training structures per MPI rank (at most $Nstrc_max); the fit uses $Nstrc_max batches."
    end
    return min(nbatch, Nstrc_max)
end

"""
    get_local_batches(Nstrc, Nbatch)

Split the local structure indices `1:Nstrc` into `Nbatch` batches. A rank with fewer than `Nbatch` structures gets one
structure per batch and empty batches at the end, so that it takes part in the collective calls of every batch.
"""
function get_local_batches(Nstrc, Nbatch)
    batches = Nstrc == 0 ? UnitRange{Int64}[] : collect(UnitRange{Int64}, chunks(1:Nstrc, n=min(Nbatch, Nstrc)))
    return vcat(batches, fill(1:0, Nbatch - length(batches)))
end

"""
    train_step!(ham_train, indices, optim, train_data)

Performs a single training step on a Hamiltonian model by computing gradients and updating model parameters.

# Arguments
- `ham_train`: The Hamiltonian model being trained.
- `indices`: The indices of the structures to be evaluated.
- `optim`: A `GDOptimizer` instance.
- `train_data`: The training data.
- `prof`: A `HamsterProfiler` instance.
- `iter`: The iteration index.
- `batch_id`: The batch index.
- `comm`: The MPI communicator.
- `conf`: A `Config` instance.
- `rank`: The active MPI rank.
- `nranks`: The total number of MPI ranks.

# Side Effects
- Updates the model parameters in-place within `ham_train`.
- Writes timing information and training loss to `prof`.
"""
function train_step!(ham_train, indices, optim, train_data, prof, iter, batch_id, comm, conf=get_empty_config(); 
    rank=0, 
    nranks=1,
    lr=get_lr(conf),
    lr_min=get_lr_min(conf),
    verbosity=get_verbosity(conf),
    offset_step=get_offset_step(conf),
    onsite_shift=get_onsite_shift(conf))

    # The energy offset is a loss quantity for eigenvalue data only
    offset_flag = get_offset(conf) && eltype(train_data) <: EigData
    if rank == 0 && offset_flag && batch_id == 1 && iter == offset_step + 1
        println("-------------Iter $iter : energy offsets frozen (last refitted at iteration $offset_step)------------")
    end

    Nstrc_tot = MPI.Reduce(length(indices), +, comm, root=0)
    forward_times = Float64[]
    backward_times = Float64[]
    Ls_train = Float64[]

    # First pass: forward pass with the current offsets. With `offset` on, the raw energy offset of every structure
    # (model minus reference) is collected as well, to average it per system over all ranks below
    caches = Vector{Any}(undef, length(indices))
    systems_offsets = Tuple{String, Float64}[]
    for (i, index) in enumerate(indices)
        f_time = @elapsed L_train, cache = forward(ham_train, index, optim.loss, train_data[index])
        caches[i] = cache
        push!(forward_times, f_time); push!(Ls_train, L_train)
        if offset_flag
            push!(systems_offsets, (decide_system(ham_train.systems[index], optim.loss.offset_mode),
                                    offset_scalar(calc_offset(optim.loss, train_data[index].Es, cache[1]))))
        end
    end
    # The offsets are refitted (averaged per system over all MPI ranks) up to `offset_step` and frozen afterwards
    offset_elapsed = 0.0
    if offset_flag && offset_step >= iter
        offset_elapsed = @elapsed averages = average_system_offsets(systems_offsets, comm, rank=rank)
        merge!(optim.loss.offsets, averages)
        # Second pass: the loss of the cached eigenvalues with the updated offsets
        for (i, index) in enumerate(indices)
            f_time = @elapsed L_train = forward(optim.loss, caches[i][1], train_data[index];
                                                offset=structure_offset(optim.loss, ham_train.systems[index]))
            forward_times[i] += f_time
            Ls_train[i] = L_train
        end
    end

    dL_dHr = map(enumerate(indices)) do (i, index)
        b_time = @elapsed dL_dHr_index = backward(ham_train, index, optim.loss, train_data[index], caches[i], conf)
        push!(backward_times, b_time)
        return dL_dHr_index
    end
    
    all_systems = MPI.gather(ham_train.systems[indices], comm, root=0)
    all_losses = MPI.gather(Ls_train, comm, root=0)
    if rank == 0
        all_systems = vcat(all_systems...)
        all_losses = vcat(all_losses...)

        for system in unique(all_systems)
            if !haskey(prof.L_train_system, system)
                prof.L_train_system[system] = zeros(size(prof.L_train))
            end
            idxs = findall(s -> s == system, all_systems)
            loss_system = all_losses[idxs]
            prof.L_train_system[system][batch_id, iter] = mean(loss_system)
        end
    end

    update_begin = MPI.Wtime()
    for (model_index, model) in enumerate(ham_train.models)
        model_grad_local = get_model_gradient(model, indices, rank_regularization(optim.reg, rank), model_gradient_input(dL_dHr, model_index); soc=ham_train.soc)
        model_grad = MPI.Reduce(model_grad_local, +, comm, root=0)
        if rank == 0; update!(model, optim.adam, model_grad ./ Nstrc_tot); end
        params = get_params(model)
        MPI.Bcast!(params, comm, root=0)
        set_params!(model, params)
    end
    if offset_flag && onsite_shift == "step"
        shift_onsite_params!(ham_train, optim.loss, comm, val_loss=optim.val_loss, rank=rank, verbosity=verbosity)
    end
    optim.adam.eta = lr_min + 0.5 * (lr - lr_min) * (1 + cos(π * iter / optim.Niter))
    update_time_local = MPI.Wtime() - update_begin

    L_train = MPI.Reduce(sum(Ls_train), +, comm, root=0)
    # The offset averaging happens once per batch, so its time is counted once per rank and not per structure
    forward_time = MPI.Reduce(sum(forward_times) + offset_elapsed, +, comm, root=0)
    backward_time = MPI.Reduce(sum(backward_times), +, comm, root=0) 
    update_time = MPI.Reduce(update_time_local, +, comm, root=0)

    if rank == 0
        prof.L_train[batch_id, iter] = L_train ./ Nstrc_tot
        prof.timings[batch_id, iter, 1] = forward_time ./ nranks
        prof.timings[batch_id, iter, 2] = backward_time ./ nranks
        prof.timings[batch_id, iter, 3] = update_time ./ nranks
        if verbosity > 1
            println(" Forward time: $(forward_time ./ nranks) s")
            println(" Backward time: $(backward_time ./ nranks) s")
            println(" Update time: $(update_time ./ nranks) s")
        end
    end
end

"""
    rank_regularization(reg, rank)

The regularization that rank `rank` adds to its part of the model gradient: the gradients of all ranks are summed, so
only rank 0 adds the gradient of the regularization (otherwise it would enter once per MPI rank).
"""
rank_regularization(reg::Regularization, rank) = rank == 0 ? reg : Regularization(reg.b, 0.0, reg.n)

"""
    val_step!(ham_val, loss, val_data, prof, iter, comm, rank=0)

Evaluates the validation loss for a Hamiltonian model over a given validation dataset, and stores the results in the `HamsterProfiler` instance. This function also tracks the time taken for validation.

# Arguments
- `ham_val`: The Hamiltonian model being validated.
- `loss`: The loss function used to evaluate the performance of the model.
- `val_data`: A collection of validation data.
- `prof`: An instance of the `HamsterProfiler` struct that tracks various profiling information, including validation times and losses.
- `iter`: The current iteration number, used to store the validation results at the correct index in the `prof` instance.

# Returns
- `L_val`: The average validation loss computed over all validation structures. This value is also stored in `prof.L_val` at the index corresponding to `iter`.
- Updates to `prof.val_times`: The elapsed time for the validation step is stored in `prof.val_times[iter]`.
"""
function val_step!(ham_val, loss, val_data, prof, iter, comm; rank=0, nranks=1, valeachiter=valeachiter, conf=get_empty_config())
    # The energy offset is a loss quantity for eigenvalue data only
    offset_flag = get_offset(conf) && eltype(val_data) <: EigData
    offset_step = get_offset_step(conf)
    val_begin = MPI.Wtime()
    caches = Vector{Any}(undef, ham_val.Nstrc)
    Ls_val = Float64[]
    systems_offsets = Tuple{String, Float64}[]
    for index in 1:ham_val.Nstrc
        L, cache = forward(ham_val, index, loss, val_data[index])
        caches[index] = cache
        push!(Ls_val, L)
        if offset_flag
            push!(systems_offsets, (decide_system(ham_val.systems[index], loss.offset_mode),
                                    offset_scalar(calc_offset(loss, val_data[index].Es, cache[1]))))
        end
    end
    # Offsets are shared per system as in `train_step!`, but averaged over the validation data. They are updated as
    # long as the training offsets were not frozen at some iteration since the last validation, frozen afterwards.
    if offset_flag && iter - valeachiter < offset_step
        averages = average_system_offsets(systems_offsets, comm, rank=rank)
        merge!(loss.offsets, averages)
        for index in 1:ham_val.Nstrc
            Ls_val[index] = forward(loss, caches[index][1], val_data[index]; offset=structure_offset(loss, ham_val.systems[index]))
        end
    end

    all_systems = MPI.gather(ham_val.systems, comm, root=0)
    all_losses = MPI.gather(Ls_val, comm, root=0)
    if rank == 0
        all_systems = vcat(all_systems...)
        all_losses = vcat(all_losses...)

        for system in unique(all_systems)
            if !haskey(prof.L_val_system, system)
                prof.L_val_system[system] = zeros(size(prof.L_val))
            end
            idxs = findall(s -> s == system, all_systems)
            loss_system = all_losses[idxs]
            prof.L_val_system[system][iter] = mean(loss_system)
        end
    end
    
    val_time_local = MPI.Wtime() - val_begin
    val_time = MPI.Reduce(val_time_local, +, comm, root=0)
    L_val = MPI.Reduce(sum(Ls_val, init=0.0), +, comm, root=0)
    Nstrc_val = MPI.Reduce(ham_val.Nstrc, +, comm, root=0)
    if rank == 0
        prof.val_times[iter] = val_time ./ nranks
        prof.L_val[iter-valeachiter+1:iter] .= L_val ./ Nstrc_val
    end
end

"""
    forward(ham::EffectiveHamiltonian, index, loss, data)

Computes the loss for a given Hamiltonian model `ham` using a specified loss function `loss` and input data `data`.
The behavior of the function depends on the type of `data`, which can be either `EigData` or `HrData`.

# Arguments
- `ham::EffectiveHamiltonian`: The Hamiltonian model from which effective Hamiltonians or real-space Hamiltonians are derived.
- `index`: An index that specifies which structure to compute.
- `loss`: A function that calculates the discrepancy between computed and ground truth values.
- `data`: Either an `EigData` object containing k-point and ground truth eigenvalues, or an `HrData` object containing real-space Hamiltonian data.

# Returns
- `L_train::Float64`: The calculated loss.
- `cache`: A preliminary result that is needed to compute the gradient.
"""
function forward(ham::EffectiveHamiltonian, index, loss, data::EigData)
    if uses_device_path(ham); return device_forward(ham, index, loss, data); end
    Hk = get_hamiltonian(ham, index, data.kp)
    Es, vs = diagonalize(Hk)
    L_train = loss(Es, data; offset=structure_offset(loss, ham.systems[index]))
    return L_train, (Es, vs)
end

function forward(ham::EffectiveHamiltonian, index, loss, data::HrData)
    Hr = get_hr(ham, index)
    L_train = loss(Hr, data.Hr)
    return L_train, (Hr,)
end

"""
    backward(ham::EffectiveHamiltonian, index, loss, data, cache)

Computes the gradient of the loss for a given Hamiltonian model `ham` with respect to its matrix elements, based on the specified loss function `loss` and input data `data`. 
The function behavior varies depending on the type of `data`, which can be either `EigData` or `HrData`.

# Arguments
- `ham::EffectiveHamiltonian`: The Hamiltonian model for which the gradient of the loss is being computed.
- `index`: An index that specifies which Hamiltonian structure to use in the gradient computation.
- `loss`: A function that calculates the discrepancy between computed and ground truth values.
- `data`: Either an `EigData` object containing k-point and ground truth eigenvalues, or an `HrData` object containing real-space Hamiltonian data.
- `cache`: A preliminary result from `forward` that is required to compute the gradient.

# Returns
- `gradient`: The computed gradient of the loss with respect to the parameters of `ham`.
"""
function backward(ham::EffectiveHamiltonian, index, loss, data::EigData, cache, conf=get_empty_config())
    if uses_device_path(ham); return device_backward(ham, index, loss, data, cache); end
    Es_tb, vs = cache
    dL_dE = backward(loss, Es_tb, data; offset=structure_offset(loss, ham.systems[index]))
    return get_loss_gradient_hr(dL_dE, vs, ham.Rs[index], data.kp, ham.sp_mode, ham.sp_iterators[index], sp_tol=ham.sp_tol)
end

backward(ham::EffectiveHamiltonian, index, loss, data::HrData, cache, conf) = backward(loss, cache[1], data.Hr)