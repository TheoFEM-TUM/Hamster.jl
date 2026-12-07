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
- `shuffle_batches`: A flag indicating whether the structures are shuffled before they are split into batches in every iteration.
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
function optimize_model!(ham_train, ham_val, optim, dl, prof, comm, conf=get_empty_config(); verbosity=get_verbosity(conf), Nbatch=get_nbatch(conf), validate=get_validate(conf), valeachiter=get_valeachiter(conf), shuffle_batches=get_shuffle_batches(conf), rank=0, nranks=1,
                         patience=get_early_stopping(conf), es_metric=get_early_stopping_metric(conf), restore_best=get_restore_best(conf), write_output=false)
    # The status lines are written to hamster.out on rank 0 only
    wout = write_output && rank == 0
    print_start_message(prof; verbosity=verbosity, write_output=wout)
    early_stopping = patience > 0 && validate
    if patience > 0 && !validate && rank == 0; @warn "early_stopping requires validate = true and is switched off."; end
    # Best validation metric, its iteration and the parameters and energy offsets at that point
    best_value, best_iter = Inf, 0
    best_params = [copy(get_params(model)) for model in ham_train.models]
    best_offsets = [l.offset for l in optim.losses]
    last_iter = optim.Niter
    for iter in 1:optim.Niter
        iter_begin = MPI.Wtime()
        strc_indices = shuffle_batches ? shuffle(1:ham_train.Nstrc) : collect(1:ham_train.Nstrc)
        for (batch_id, batch) in enumerate(get_local_batches(ham_train.Nstrc, Nbatch))
            indices = strc_indices[batch]
            train_step!(ham_train, indices, optim, dl.train_data, prof, iter, batch_id, comm, conf, rank=rank, nranks=nranks)
            print_train_status(prof, iter, batch_id, verbosity=verbosity, write_output=wout)
        end
        if validate && mod(iter, valeachiter) == 0
            print_val_start(prof, iter, verbosity=verbosity, write_output=wout)
            copy_params!(ham_val, ham_train)
            val_step!(ham_val, optim.val_losses, dl.val_data, prof, iter, comm, rank=rank, nranks=nranks, valeachiter=valeachiter, conf=conf)
            print_val_status(prof, iter, verbosity=verbosity, write_output=wout)
        end
        stop = false
        if early_stopping && mod(iter, valeachiter) == 0
            value = MPI.bcast(rank == 0 ? get_val_metric(prof, iter, es_metric) : nothing, comm, root=0)
            if value < best_value
                best_value, best_iter = value, iter
                best_params = [copy(get_params(model)) for model in ham_train.models]
                best_offsets = [l.offset for l in optim.losses]
            elseif iter - best_iter ≥ patience
                stop = true
            end
        end
        MPI.Barrier(comm)
        iter_time = MPI.Wtime() - iter_begin
        if verbosity > 1 && rank == 0; println("Iteration time: $(format_duration(iter_time))"); end
        if stop
            last_iter = iter
            if verbosity > 0 && rank == 0
                line = "Early stopping at iteration $iter: no improvement of the validation $es_metric since iteration $best_iter."
                println(line)
                wout && log_to_hamster_out(line)
            end
            break
        end
    end
    final_iter = last_iter
    if early_stopping && restore_best && 0 < best_iter < last_iter
        for (model, params) in zip(ham_train.models, best_params); set_params!(model, params); end
        for (l, offset) in zip(optim.losses, best_offsets); l.offset = offset; end
        final_iter = best_iter
        if verbosity > 0 && rank == 0
            line = "Restored the parameters of iteration $best_iter (validation $es_metric: $(round(best_value, digits=6)))."
            println(line)
            wout && log_to_hamster_out(line)
        end
    end
    if uses_offsets(dl.train_data, conf) && get_onsite_shift(conf) == "end"
        shift_onsite_params!(ham_train, optim.losses, comm, val_losses=optim.val_losses, rank=rank, verbosity=verbosity)
    end
    print_final_status(prof; verbosity=verbosity, iter=final_iter, write_output=wout)
end

"""
    learning_rate(iter, Niter; lr, lr_min, warmup_ratio, lr_start=lr_min/100, batch_id=1) -> Float64

Learning rate of batch `batch_id` of iteration `iter` of `Niter`.

- `warmup_ratio = 0` (default): the schedule of earlier versions, a cosine decay from `lr` to `lr_min` that is updated
  after every batch, lr_min + ½ (lr - lr_min) (1 + cos(π m / Niter)) with m = iter - 1 for the first batch of an
  iteration and m = iter for the others (the first batch of the fit uses `lr`).
- `warmup_ratio > 0`: an exponential warm-up from `lr_start` (`lr_warmup`) to `lr` during the first
  `warmup_ratio * Niter` iterations (at least one), followed by a cosine decay from `lr` to `lr_min` at the last
  iteration, the same for all batches of an iteration.
"""
function learning_rate(iter, Niter; lr, lr_min, warmup_ratio, lr_start=lr_min * 0.01, batch_id=1)
    if warmup_ratio == 0
        m = batch_id == 1 ? iter - 1 : iter
        return lr_min + 0.5 * (lr - lr_min) * (1 + cos(π * m / Niter))
    end
    warmup = max(1.0, warmup_ratio * Niter)
    iter < warmup && return lr_start * (lr / lr_start)^(iter / warmup)
    progress = Niter > warmup ? (iter - warmup) / (Niter - warmup) : 0.0
    return lr_min + 0.5 * (lr - lr_min) * (1 + cos(π * progress))
end

"""
    uses_offsets(data, conf) -> Bool

Whether the losses of the fit subtract energy offsets (`offset = true` and eigenvalue data), such that the onsite
parameters are shifted by the mean offset (`onsite_shift`). The same on all MPI ranks (also those without structures),
since the shift is a collective operation.
"""
uses_offsets(data, conf) = get_offset(conf) && eltype(data) <: EigData

"""
    structure_weights(Ls, pc_weights, L_sum, pc_weights_tot, system_ls_weight)

Weights of the losses `Ls` of the structures in the total loss: `pc_weights` times, with `system_ls_weight`, the loss of
the structure relative to the (`pc_weights`-weighted) mean loss `L_sum / pc_weights_tot` over all structures. Without
`system_ls_weight` or if all losses are zero, the weights are `pc_weights`.
"""
function structure_weights(Ls, pc_weights, L_sum, pc_weights_tot, system_ls_weight)
    (system_ls_weight && L_sum > 0) || return Float64.(pc_weights)
    return Ls ./ (L_sum / pc_weights_tot) .* pc_weights
end

"""
    get_val_metric(prof, iter, metric)

Validation metric `metric` (`loss`, `mae` or `bg`) of iteration `iter` stored in the `HamsterProfiler` `prof`.
"""
function get_val_metric(prof, iter, metric)
    metric == "loss" && return prof.L_val[iter]
    metric == "mae" && return prof.L_val_MAE[iter]
    metric == "bg" && return prof.L_val_BG[iter]
    error("Unknown early_stopping_metric $metric (loss, MAE or BG).")
end

"""
    shift_onsite_params!(ham, losses, comm; rank=0, verbosity=1)

Subtracts the mean energy offset across systems from the diagonal onsite parameters of the `TBModel` in `ham`. The
offsets (TB minus reference) are averaged per system first, so that every system counts once. As the diagonal onsites
enter H as an identity block, this shifts the TB spectra rigidly onto the reference energies on average. The offsets
stored in `losses` (and in `val_losses`, which do not enter the mean) are shifted accordingly. Nothing is done if the
TB parameters are not updated.
"""
function shift_onsite_params!(ham, losses, comm; val_losses=(), rank=0, verbosity=1)
    any(model -> model isa TBModel && any(model.update), ham.models) || return
    all_systems_offsets = MPI.gather([(l.system, l.offset) for l in losses], comm, root=0)
    Δ = Ref(0.0)
    if rank == 0
        sums = Dict{String, Float64}()
        counts = Dict{String, Int}()
        for (system, offset) in reduce(vcat, all_systems_offsets)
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
    for l in losses; l.offset -= Δ; end
    for l in val_losses; l.offset -= Δ; end
    if rank == 0 && verbosity > 1; println(" Onsite shift: $(-Δ) eV"); end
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
    load_simmats!(ham::EffectiveHamiltonian, indices)
    unload_simmats!(ham::EffectiveHamiltonian, indices)

Loads / unloads the `SimMat`s of the structures `indices` for every `HamiltonianKernelPrecalced` in `ham.models`.
"""
function load_simmats!(ham::EffectiveHamiltonian, indices)
    for model in ham.models
        model isa HamiltonianKernelPrecalced && load_simmats!(model, indices)
    end
    return ham
end

function unload_simmats!(ham::EffectiveHamiltonian, indices)
    for model in ham.models
        model isa HamiltonianKernelPrecalced && unload_simmats!(model, indices)
    end
    return ham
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
    warmup_ratio=get_warmup_ratio(conf),
    lr_warmup=get_lr_warmup(conf),
    offset_step = get_offset_step(conf),
    system_ls_weight = get_system_ls_weight(conf),
    nbatch = get_nbatch(conf),
    onsite_shift = get_onsite_shift(conf)
    )

    # The energy offset is a loss quantity for eigenvalue data only (as in a single-loss fit)
    offset_flag = uses_offsets(train_data, conf)
    if rank == 0 && offset_flag && batch_id == 1 && iter == offset_step + 1 && verbosity > 0
        println("-------------Iter $iter : energy offsets frozen (last refitted at iteration $offset_step)------------")
    end

    optim.adam.eta = learning_rate(iter, optim.Niter, lr=lr, lr_min=lr_min, warmup_ratio=warmup_ratio, lr_start=lr_warmup,
                                   batch_id=batch_id)
    lr_log = optim.adam.eta

    # The device path keeps the linear maps of all structures, so the SimMats are only needed for real-space data
    load_sms = nbatch > 1 && !(uses_device_path(ham_train) && train_data isa AbstractVector{<:EigData})
    if load_sms; load_simmats!(ham_train, indices); end

    N = length(indices)
    forward_times = zeros(N)
    backward_times = zeros(N)
    caches = Vector{Any}(undef, N)
    systems_offsets = Tuple{String, Float64}[]
    for (i, index) in enumerate(indices)
        forward_times[i] = @elapsed cache, offset = forward(ham_train, index, train_data[index], optim.losses[index])
        caches[i] = cache
        offset_flag && push!(systems_offsets, (optim.losses[index].system, offset))
    end
    # The offsets are refitted (averaged per system over all MPI ranks) up to `offset_step` and frozen afterwards
    offset_elapsed = 0.0
    if offset_flag && offset_step >= iter
        offset_elapsed = @elapsed averages = average_system_offsets(systems_offsets, comm, rank=rank)
        for index in indices
            optim.losses[index].offset = averages[optim.losses[index].system]
        end
    end

    # Losses of the structures (with the error weights of ls_weight), MAE and band gap error; the losses also set the
    # structure weights of the gradient (system_ls_weight)
    Ls = zeros(N); Ls_MAE = zeros(N); Ls_BG = zeros(N); Ls_weighted = zeros(N)
    pc_weights = Float64[optim.losses[index].pc_weight for index in indices]
    for (i, index) in enumerate(indices)
        forward_times[i] += @elapsed Ls[i], Ls_MAE[i], Ls_BG[i], Ls_weighted[i] = forward(caches[i][1], optim.losses[index], train_data[index])
    end
    pc_weights_tot = MPI.Allreduce(sum(pc_weights), +, comm)
    L_weighted_sum = MPI.Allreduce(sum(Ls_weighted .* pc_weights), +, comm)
    gradient_weights = structure_weights(Ls_weighted, pc_weights, L_weighted_sum, pc_weights_tot, system_ls_weight)

    dL_dHr = map(enumerate(indices)) do (i, index)
        backward_times[i] = @elapsed dL_dHr_index = backward(gradient_weights[i], ham_train, index, optim.losses[index], train_data[index], caches[i], conf)
        return dL_dHr_index
    end
    record_system_losses!(prof.L_train_system, prof.L_train_system_MAE, prof.L_train_system_BG, (batch_id, iter),
                          ham_train.systems[indices], Ls, Ls_MAE, Ls_BG, comm, shape=size(prof.L_train), rank=rank)

    update_begin = MPI.Wtime()
    for (model_index, model) in enumerate(ham_train.models)
        model_grad_local = get_model_gradient(model, indices, rank_regularization(optim.reg, rank), model_gradient_input(dL_dHr, model_index); soc=ham_train.soc)
        model_grad = MPI.Reduce(model_grad_local, +, comm, root=0)
        if rank == 0; update!(model, optim.adam, model_grad ./ pc_weights_tot); end
        params = get_params(model)
        MPI.Bcast!(params, comm, root=0)
        set_params!(model, params)
    end
    if offset_flag && onsite_shift == "step"
        shift_onsite_params!(ham_train, optim.losses, comm, val_losses=optim.val_losses, rank=rank, verbosity=verbosity)
    end
    update_time_local = MPI.Wtime() - update_begin

    # The reported loss is the minimized one: with the structure weights of system_ls_weight (else pc_weight)
    L_train, L_train_MAE, L_train_BG = weighted_means(Ls_weighted, Ls_MAE, Ls_BG, pc_weights, pc_weights_tot, comm,
                                                      loss_weights=gradient_weights)
    # The offset averaging happens once per batch, so its time is counted once per rank and not per structure
    forward_time = MPI.Reduce(sum(forward_times) + offset_elapsed, +, comm, root=0)
    backward_time = MPI.Reduce(sum(backward_times), +, comm, root=0)
    update_time = MPI.Reduce(update_time_local, +, comm, root=0)

    if rank == 0
        prof.L_train[batch_id, iter] = L_train
        prof.L_train_MAE[batch_id, iter] = L_train_MAE
        prof.L_train_BG[batch_id, iter] = L_train_BG
        prof.timings[batch_id, iter, 1] = forward_time ./ nranks
        prof.timings[batch_id, iter, 2] = backward_time ./ nranks
        prof.timings[batch_id, iter, 3] = update_time ./ nranks
        if verbosity > 1
            println(" Forward time: $(forward_time ./ nranks) s")
            println(" Backward time: $(backward_time ./ nranks) s")
            println(" Update time: $(update_time ./ nranks) s")
            println(" Learning rate: $(lr_log)")
        end
    end
    if load_sms; unload_simmats!(ham_train, indices); end
end

"""
    rank_regularization(reg, rank)

The regularization that rank `rank` adds to its part of the model gradient: the gradients of all ranks are summed, so
only rank 0 adds the gradient of the regularization (otherwise it would enter once per MPI rank).
"""
rank_regularization(reg::Regularization, rank) = rank == 0 ? reg : Regularization(reg.b, 0.0, reg.n)

"""
    weighted_means(Ls, Ls_MAE, Ls_BG, weights, weights_tot, comm; loss_weights=weights) -> (L, MAE, BG)

The loss, MAE and band gap error of all structures (on rank 0; reduced over the ranks of `comm`): the means of the
values `Ls`, `Ls_MAE`, `Ls_BG` of the local structures, weighted with their `weights` (`pc_weight`, summed over all ranks
`weights_tot`); the losses with `loss_weights` instead (the structure weights of `system_ls_weight`, see
`structure_weights`), normalized by `weights_tot` as well. The band gap error only counts structures with band edges (finite values, see `forward_BG`); `NaN` if
there is none.
"""
function weighted_means(Ls, Ls_MAE, Ls_BG, weights, weights_tot, comm; loss_weights=weights)
    has_BG = isfinite.(Ls_BG)
    sums = MPI.Reduce([sum(Ls .* loss_weights, init=0.0), sum(Ls_MAE .* weights, init=0.0),
                       sum(Ls_BG[has_BG] .* weights[has_BG], init=0.0), sum(weights[has_BG], init=0.0)], +, comm, root=0)
    isnothing(sums) && return NaN, NaN, NaN
    return sums[1] / weights_tot, sums[2] / weights_tot, sums[4] > 0 ? sums[3] / sums[4] : NaN
end

"""
    record_system_losses!(L_system, L_system_MAE, L_system_BG, position, systems, Ls, Ls_MAE, Ls_BG, comm; shape, rank=0)

Store the mean loss, MAE and band gap error of the structures of every system (gathered on rank 0) at `position` (e.g.
`(batch_id, iter)`) of the per-system arrays of the profiler (created with size `shape` for a new system). The values of the structures are not weighted
(`pc_weight` only weights the systems in the total); the band gap error is the mean over the structures with band edges
(`NaN` if there is none).
"""
function record_system_losses!(L_system, L_system_MAE, L_system_BG, position, systems, Ls, Ls_MAE, Ls_BG, comm; shape, rank=0)
    all_systems = MPI.gather(collect(systems), comm, root=0)
    all_losses = MPI.gather([collect(zip(Ls, Ls_MAE, Ls_BG))...], comm, root=0)
    rank == 0 || return nothing
    all_systems = reduce(vcat, all_systems, init=String[])
    all_losses = reduce(vcat, all_losses, init=Tuple{Float64, Float64, Float64}[])
    for system in unique(all_systems)
        if !haskey(L_system, system)
            L_system[system] = zeros(shape); L_system_MAE[system] = zeros(shape); L_system_BG[system] = zeros(shape)
        end
        values = all_losses[findall(==(system), all_systems)]
        BGs = filter(isfinite, last.(values))
        L_system[system][position...] = mean(first.(values))
        L_system_MAE[system][position...] = mean(getindex.(values, 2))
        L_system_BG[system][position...] = isempty(BGs) ? NaN : mean(BGs)
    end
    return nothing
end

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
function val_step!(ham_val, losses, val_data, prof, iter, comm; rank=0, nranks=1, valeachiter=valeachiter, conf=get_empty_config(), offset_step=get_offset_step(conf))
    # The energy offset is a loss quantity for eigenvalue data only
    offset_flag = uses_offsets(val_data, conf)
    nbatch = get_nbatch(conf)
    val_begin = MPI.Wtime()
    load_sms = nbatch > 1 && !(uses_device_path(ham_val) && val_data isa AbstractVector{<:EigData})
    if load_sms; load_simmats!(ham_val, 1:ham_val.Nstrc); end
    # Diagonalize once and keep only the eigenvalues
    Es_val = Vector{Any}(undef, ham_val.Nstrc)
    systems_offsets = Tuple{String, Float64}[]
    for index in 1:ham_val.Nstrc
        cache, offset = forward(ham_val, index, val_data[index], losses[index])
        Es_val[index] = cache[1]
        offset_flag && push!(systems_offsets, (losses[index].system, offset))
    end
    # Offsets are shared per system as in `train_step!`, but averaged over the validation data. They are updated as long
    # as the training offsets were not frozen at some iteration since the last validation, and frozen afterwards.
    if offset_flag && iter - valeachiter < offset_step
        averages = average_system_offsets(systems_offsets, comm, rank=rank)
        for index in 1:ham_val.Nstrc
            losses[index].offset = averages[losses[index].system]
        end
    end
    Ls_all = map(index -> forward(Es_val[index], losses[index], val_data[index]), 1:ham_val.Nstrc)
    Ls = Float64[L[1] for L in Ls_all]
    Ls_MAE = Float64[L[2] for L in Ls_all]
    Ls_BG = Float64[L[3] for L in Ls_all]
    pc_weights = Float64[losses[index].pc_weight for index in 1:ham_val.Nstrc]
    pc_weights_tot = MPI.Allreduce(sum(pc_weights, init=0.0), +, comm)
    record_system_losses!(prof.L_val_system, prof.L_val_system_MAE, prof.L_val_system_BG, (iter,), ham_val.systems, Ls, Ls_MAE,
                          Ls_BG, comm, shape=size(prof.L_val), rank=rank)

    val_time_local = MPI.Wtime() - val_begin
    val_time = MPI.Reduce(val_time_local, +, comm, root=0)
    # As in the training: the loss with the structure weights of system_ls_weight
    L_sum = MPI.Allreduce(sum(Ls .* pc_weights, init=0.0), +, comm)
    loss_weights = structure_weights(Ls, pc_weights, L_sum, pc_weights_tot, get_system_ls_weight(conf))
    L_val, L_val_MAE, L_val_BG = weighted_means(Ls, Ls_MAE, Ls_BG, pc_weights, pc_weights_tot, comm, loss_weights=loss_weights)
    if rank == 0
        prof.val_times[iter] = val_time ./ nranks
        prof.L_val[iter-valeachiter+1:iter] .= L_val
        prof.L_val_MAE[iter-valeachiter+1:iter] .= L_val_MAE
        prof.L_val_BG[iter-valeachiter+1:iter] .= L_val_BG
    end
    if load_sms; unload_simmats!(ham_val, 1:ham_val.Nstrc); end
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
function forward(ham::EffectiveHamiltonian, index, data::EigData, l::Loss)
    if uses_device_path(ham); return device_forward(ham, index, data, l); end
    Hk = get_hamiltonian(ham, index, data.kp)
    Es, vs = diagonalize(Hk)
    offset = calc_offset(l, data.Es, Es)

    return (Es, vs), offset
end

"""
    forward(Es, loss::Loss, data::EigData) -> (L, MAE, BG, L_weighted)
    forward(Hr, loss::Loss, data::HrData) -> (L, MAE, BG, L_weighted)

The losses of one structure from its eigenvalues `Es` (or real-space Hamiltonian `Hr`): the loss `L`, the mean absolute
error, the band gap error (`NaN` without band edges) and the loss `L_weighted` that the gradient minimizes. Both losses
include the relative error weights of `ls_weight` (`L_weighted == L`); the reported loss of a fit is the mean of `L`
with the structure weights of the gradient (`structure_weights`), i.e. the loss that is minimized. Without `ls_weight`
and `system_ls_weight` this is the plain loss of the eigenvalues.
"""
function forward(Es, loss::Loss, data::EigData)
    L = reported_loss(loss, Es, data)
    return L, forward_MAE(loss, Es, data.Es), forward_BG(loss, Es, data.Es), L
end

"""
    reported_loss(loss, Es, data::EigData)

The loss of the eigenvalues `Es` that a fit reports: the loss that the gradient minimizes, for a `Loss` with the relative
error weights of `ls_weight` (without them the plain loss).
"""
reported_loss(loss::Loss, Es, data::EigData) = forward(loss, Es, data)
reported_loss(loss, Es, data::EigData) = loss(Es, data)

function forward(ham::EffectiveHamiltonian, index, loss, data::EigData)
    if uses_device_path(ham); return device_forward(ham, index, loss, data); end
    Hk = get_hamiltonian(ham, index, data.kp)
    Es, vs = diagonalize(Hk)
    L_train = reported_loss(loss, Es, data)
    L_train_MAE = forward_MAE(loss, Es, data.Es)
    L_train_BG = forward_BG(loss, Es, data.Es)
    return L_train, (Es, vs), L_train_MAE, L_train_BG
end

function forward(ham::EffectiveHamiltonian, index, loss, data::HrData)
    Hr = get_hr(ham, index)
    L_train = loss(Hr, data.Hr)
    return L_train, (Hr,)
end

# Fits to Hamiltonian data with one loss per structure: no energy offset, MAE of the matrix elements, no band gap
forward(ham::EffectiveHamiltonian, index, data::HrData, l::Loss) = ((get_hr(ham, index),), 0.0)

function forward(Hr::AbstractVector{<:AbstractMatrix}, loss::Loss, data::HrData)
    L = loss(Hr, data.Hr)
    return L, mean(mean(abs.(H - Ĥ)) for (H, Ĥ) in zip(Hr, data.Hr)), NaN, L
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
function backward(L_train_weight::Float64, ham::EffectiveHamiltonian, index, loss, data::EigData, cache, conf=get_empty_config())
    if uses_device_path(ham); return device_backward(L_train_weight, ham, index, loss, data, cache); end
    Es_tb, vs = cache
    dL_dE = backward(loss, Es_tb, data) .* L_train_weight
    return get_loss_gradient_hr(dL_dE, vs, ham.Rs[index], data.kp, ham.sp_mode, ham.sp_iterators[index], sp_tol=ham.sp_tol)
end

backward(ham::EffectiveHamiltonian, index, loss, data::HrData, cache, conf) = backward(loss, cache[1], data.Hr)
backward(ham::EffectiveHamiltonian, index, loss, data::EigData, cache, conf=get_empty_config()) = backward(1.0, ham, index, loss, data, cache, conf)
backward(L_train_weight::Float64, ham::EffectiveHamiltonian, index, loss, data::HrData, cache, conf) =
    [L_train_weight .* dL for dL in backward(loss, cache[1], data.Hr)]