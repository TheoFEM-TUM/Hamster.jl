"""
    GDOptimizer

A gradient descent optimizer for training Hamiltonian models, incorporating loss functions, regularization, and an Adam optimizer for parameter updates.

# Fields
- `losses::Vector{Loss}`: The loss function of every training structure (local to the MPI rank).
- `val_losses::Vector{Loss}`: The loss function of every validation structure.
- `reg::Regularization`: Regularization strategy applied during training to prevent overfitting.
- `adam::Adam`: The Adam optimizer instance used for updating model parameters with gradient-based methods.
- `Niter::Int64`: The number of training iterations.

# Usage
This structure encapsulates all components required for optimizing a Hamiltonian model. It is typically passed to training functions, such as `train_step!` or `optimize_model!`, to guide the optimization process.
"""
struct GDOptimizer
    losses :: Vector{Loss} 
    val_losses :: Vector{Loss} 
    reg :: Regularization
    adam :: Adam
    Niter :: Int64
end

"""
    GDOptimizer(Nε, Nk, conf=get_empty_config(); lr=get_lr(conf), Niter=get_niter(conf))

Creates a gradient descent optimizer for a given loss function, regularization term, and optimizer configuration.

# Arguments
- `Nε::Int` (optional): Parameter representing the number of energy levels. If `Nε == 0`, a default configuration is used.
- `Nk::Int` (optional): Parameter representing the number of k-points. If `Nk == 0`, a default configuration is used.
- `conf::Any`: Configuration object for the optimizer, defaults to `get_empty_config()`.
- `lr::Float64` (optional): Learning rate for the Adam optimizer. Defaults to the value returned by `get_lr(conf)`.
- `Niter::Int` (optional): Number of iterations for the optimization process. Defaults to the value returned by `get_niter(conf)`.
- `val_weights::Bool` (optional): If true, the band and k-point weights (`wE`, `wk`) of the training are also used
  for validation. The weights of the validation data (`weights` dataset) are used if `val_weights = true` in `conf`.
- `Nstrc`, `Nstrc_val`: number of training and validation structures, which all get the same loss.
"""
function GDOptimizer(Nε::Integer, Nk::Integer, conf=get_empty_config(); lr=get_lr(conf), Niter=get_niter(conf), val_weights=get_val_weights(conf),
                     Nstrc=1, Nstrc_val=1)
    loss() = Nε == 0 && Nk == 0 ? Loss(conf) : Loss(Nε, Nk, conf)
    losses = [loss() for _ in 1:Nstrc]
    val_losses = [val_weights ? loss() : Loss(conf) for _ in 1:Nstrc_val]
    get_val_weights(conf) || (val_losses = without_data_weights.(val_losses))
    reg = Regularization(conf)
    adam = Adam(lr)
    return GDOptimizer(losses, val_losses, reg, adam, Niter)
end

"""
    GDOptimizer(Nε, Nk, N_eig_avg, Nε_val, Nk_val, N_eig_avg_val, N_VBM_train, N_VBM_val, N_core_train, N_core_val,
                N_weight_train, N_weight_val, systems_train, systems_val, conf=get_empty_config(); lr=get_lr(conf),
                Niter=get_niter(conf), val_weights=get_val_weights(conf))

Gradient descent optimizer with one `Loss` per training and validation structure (see `Losses`): `Nε`, `Nk`, `N_VBM`,
`N_core`, `N_weight` and `systems` hold the number of bands and k-points, the valence band maximum, the number of core
bands, the weight and the system of every structure. The weights of the validation data are only used with `val_weights`.
"""
function GDOptimizer(Nε, Nk, N_eig_avg, Nε_val, Nk_val, N_eig_avg_val, N_VBM_train, N_VBM_val, N_core_train, N_core_val, N_weight_train, N_weight_val, systems_train, systems_val, conf=get_empty_config(); lr=get_lr(conf), Niter=get_niter(conf), val_weights=get_val_weights(conf))
    losses = Losses(Nε, Nk, N_eig_avg, N_VBM_train, N_core_train, N_weight_train, systems_train, conf, weights = true)

    val_losses = Losses(Nε_val, Nk_val, N_eig_avg_val, N_VBM_val, N_core_val, N_weight_val, systems_val, conf, weights = val_weights,
                        data_weights = get_val_weights(conf))
    reg = Regularization(conf)
    adam = Adam(lr)
    return GDOptimizer(losses, val_losses, reg, adam, Niter)
end

GDOptimizer(conf=get_empty_config()) = GDOptimizer(0, 0, conf)

"""
    has_weight_tags(conf) -> Bool

Return whether band or k-point weights (`wE`, `wk`, `wE_<n>`, `wk_<n>`) are set in the `Optimizer` block.
"""
function has_weight_tags(conf)
    haskey(conf.blocks, "Optimizer") || return false
    return any(key -> key ∈ ("we", "wk") || startswith(key, "we_") || startswith(key, "wk_"), lowercase.(keys(conf.blocks["Optimizer"])))
end

"""
    weight_warning(dl, Nε, Nk, val_weights, conf; write_output=true)

Warn (and write a line to `hamster.out` if `write_output`) if band or k-point weights are set but cannot be applied:
in fits to Hamiltonian data, if the training structures differ in the number of bands or k-points (`Nε = Nk = 0`),
and, with `val_weights = true`, if the validation data has another number of bands or k-points than the training data.
"""
function weight_warning(dl, Nε, Nk, val_weights, conf; write_output=true)
    has_weight_tags(conf) || return nothing
    message = if eltype(dl.train_data) <: HrData
        "Band and k-point weights (wE, wk) are ignored in fits to Hamiltonian data."
    elseif Nε == 0 && Nk == 0
        "Band and k-point weights (wE, wk) are ignored: the training structures differ in the number of bands or k-points."
    elseif get_val_weights(conf) && get_validate(conf) && !val_weights
        "Band and k-point weights (wE, wk) are not used for validation (val_weights = true): the validation data has another number of bands or k-points than the training data."
    else
        return nothing
    end
    @warn message
    write_output && append_output_line("Warning: " * message)
    return nothing
end


"""
    data_weight_note(dl, conf, comm=nothing; rank=0, write_output=true) -> (train, val)

Whether the training and validation data have weights of the eigenvalues (`weights` dataset of the HDF5 data files),
over all ranks of `comm`. If any data has weights, rank 0 writes a line to `hamster.out` (with `write_output`).
"""
function data_weight_note(dl, conf, comm=nothing; rank=0, write_output=true)
    has_weights(data) = any(d -> d isa EigData && !isempty(d.w), data)
    flags = Int[has_weights(dl.train_data), has_weights(dl.val_data)]
    isnothing(comm) || (flags = MPI.Allreduce(flags, max, comm))
    train, val = flags .== 1
    if rank == 0 && write_output && (train || val)
        parts = String[]
        train && push!(parts, "training data: used")
        val && push!(parts, get_val_weights(conf) ? "validation data: used" : "validation data: not used (val_weights = false)")
        append_output_line("Weights of the eigenvalues from the data files ($(join(parts, "; "))).")
    end
    return train, val
end
