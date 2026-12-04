"""
    TBModel

A mutable struct representing a tight-binding model.

# Fields
- `h::Matrix{SparseMatrixCSC{Float64, Int64}}`: A matrix where each element is a sparse matrix representing the geometry tensor.
- `parameter_labels::Vector`: A vector containing the label for each parameter.
- `V::Vector{Float64}`: A vector containing the model's parameters.
- `update::Bool`: A boolean flag indicating whether the model's parameters `V` should be updated during optimization or kept fixed.
- `fixed_params::Vector{Vector{Float64}}`: Per structure, fixed parameters (in the order of the parameters of its basis)
  used instead of the parameters of the model, read once from the `params.dat` of the system's directory
  (`target_directory`); empty for the structures with the parameters of the model.
"""
mutable struct TBModel{G, P}
    hs :: G
    params :: Vector{Float64}
    param_labels :: Vector{P}
    params_per_strc :: Vector{Vector{Int64}}
    update :: Vector{Bool}
    fixed_params :: Vector{Vector{Float64}}
end

TBModel(hs, params::Vector{Float64}, param_labels, params_per_strc::Vector{Vector{Int64}}, update::Vector{Bool}) =
    TBModel(hs, params, param_labels, params_per_strc, update, [Float64[] for _ in params_per_strc])

"""
    read_fixed_params(dir, basis) -> Vector{Float64}

The parameters of `basis` (in its order), matched by label with the parameters of `dir/params.dat` (fixed parameters of
a system, see `target_directory`). Every parameter of the basis must be in the file.
"""
function read_fixed_params(dir, basis)
    file = joinpath(dir, "params.dat")
    labels, values = read_params(file)
    return map(basis.parameters) do label
        n = findfirst(other -> isequal(other, label), labels)
        isnothing(n) && error("The parameter $(string(label)) of the basis is not in $file (target_directory).")
        values[n]
    end
end

"""
    TBModel(strc::Structure, basis::Basis, conf=get_empty_config(); update_tb, initas)

Constructs a `TBModel` for the given structure `strc` and basis `basis`, based on the configuration `conf`.

# Arguments
- `strc::Structure`: The structure of the material or system being modeled.
- `basis::Basis`: The basis functions or orbitals used to describe the electronic states in the tight-binding model.
- `conf`: (Optional) A configuration object that contains various settings and parameters for building the model.
- `update_tb`: (Optional) A flag indicating whether the model's parameters should be updated during optimization. Defaults to `get_update_tb(conf)`.
- `initas`: (Optional) Initialization parameters for the model. Defaults to `get_init_params(conf)`.

# Returns
- A `TBModel` object with the geometry tensor `h` and the model's parameters set via `init_params!`.
"""
function TBModel(strc::Structure, basis::Basis, conf=get_empty_config(); update_tb=get_update_tb(conf, nparams(basis)), initas=get_init_params(conf))
    h = get_geometry_tensor(strc, basis, conf)
    Nparams = length(basis.parameters)
    model = TBModel(h, ones(Nparams), basis.parameters, [collect(1:Nparams)], update_tb)
    init_params!(model, conf, initas=initas)
    return model
end

"""
    TBModel(strcs, bases, comm, conf=get_empty_config(); rank=0, nranks=1, update_tb=nothing, filename=get_rllm_file(conf),
            initas=get_init_params(conf), label="", write_summary=true, keep_rllm=false, subdirs=nothing)

TB model of the structures `strcs` with the parameters of all their bases (gathered over the ranks of `comm`). With
`subdirs` (one directory or `"missing"` per structure, see `target_directory`), a structure with a directory keeps the
fixed parameters of its `params.dat` (matched by label, `read_fixed_params`) and the radial functions of its rllm file;
it does not contribute to the gradient of the model parameters.
"""
function TBModel(strcs::Vector{Structure}, bases::Vector{<:Basis}, comm, conf=get_empty_config();
                rank=0,
                nranks=1,
                update_tb=nothing,
                filename = get_rllm_file(conf),
                initas=get_init_params(conf),
                label="",
                write_summary=true,
                keep_rllm=false,
                subdirs=nothing)

    if get_load_rllm(conf) == false
        rllm_file = get_rllm_file(conf)
        # keep_rllm: the tables of the training model of the same run stay (the validation set may lack some systems)
        if isfile(rllm_file) && rank == 0 && !keep_rllm; rm(rllm_file); end
        precalc_rllm(bases, conf, rank=rank, nranks=nranks, comm=comm)
    end
    file = nothing
    if occursin(".h5", filename) || get_load_model(conf)
        if isnothing(comm)
            file = h5open(filename, "r")
        else
            file = h5open(filename, "r", comm)
        end
    end
    # Closed also on errors, otherwise an MPI-IO file is closed by its finalizer after MPI.Finalize
    fixed(n) = !isnothing(subdirs) && subdirs[n] ≠ "missing"
    hs = try
        map(eachindex(strcs)) do n
            fixed(n) ? get_geometry_tensor(strcs[n], bases[n], subdirs[n], conf, comm=comm, rank=rank, nranks=nranks) :
                       get_geometry_tensor(strcs[n], bases[n], conf, file=file, comm=comm)
        end
    finally
        isnothing(file) || close(file)
    end
    # Fixed parameters of the structures with a directory, read once
    fixed_params = [fixed(n) ? read_fixed_params(subdirs[n], bases[n]) : Float64[] for n in eachindex(strcs)]

    param_labels_local = unique(Iterators.flatten([basis.parameters for basis in bases]))
    param_labels = MPI.gather(param_labels_local, comm, root=0)
    if rank == 0
        param_labels = unique(Iterators.flatten(param_labels))
        nparams = length(param_labels)
    else
        param_labels = Vector{ParameterLabel}()
        nparams = 0
    end
    nparams = MPI.Bcast(nparams, 0, comm)

    if rank ≠ 0
        resize!(param_labels, nparams)
    end
    MPI.Bcast!(param_labels, comm, root=0)
    MPI.Barrier(comm)

    # Indices in update_tb refer to the global parameter order (as in params.dat), so the mask is built after the gather
    if isnothing(update_tb)
        update_tb = get_update_tb(conf, nparams)
    elseif length(update_tb) ≠ nparams
        allequal(update_tb) || error("update_tb has $(length(update_tb)) entries, but the model has $nparams parameters.")
        update_tb = fill(first(update_tb), nparams)
    end
    params_per_strc = [[findfirst(p->p==param, param_labels) for param in basis.parameters] for basis in bases]
    model = TBModel(hs, ones(nparams), param_labels, params_per_strc, update_tb, fixed_params)
    init_params!(model, conf, initas=initas, warn=rank==0)
    write_summary && write_model_summary(model, strcs, bases, comm, conf, rank=rank, label=label)
    return model
end

get_params_for_strc(model::TBModel, index) = model.params[model.params_per_strc[index]]

"""
    get_hr(h, V=model.V, mode=Val{:dense})

Construct the real-space Hamiltonian (`Hr`) by multiplying the geometry tensor `h` with the parameters `V`.

# Arguments
- `h`: A 2D array of matrices where each element `h[v, R]` represents a Hamiltonian block associated with parameter `v` and lattice vector `R`.
- `V`: A vector of parameters.
- `mode`: Optional argument that specifies the format of the resulting Hamiltonian (`Hr`). Defaults to `Val{:dense}`, but can be other types such as sparse.

# Returns
- `Hr`: The resulting real-space Hamiltonian matrix (or array of matrices), constructed by summing the weighted Hamiltonian blocks for each lattice vector `R`.
"""
function get_hr(h::AbstractMatrix, V::AbstractVector, mode=Val{:dense}; apply_soc=false)
    Hr = get_empty_complex_hamiltonians(size(h[1, 1], 1), size(h, 2), mode)
    Threads.@threads for R in axes(h, 2)
        for v in axes(h, 1)
            if Hr[R] isa SparseMatrixCSC
                @. Hr[R] += h[v, R] * V[v]
            else
                add_scaled!(Hr[R], h[v, R], V[v])
            end
        end
    end
    return apply_soc ? apply_spin_basis.(Hr) : Hr
end

get_hr(model::TBModel, V, mode; apply_soc=false) = get_hr(model.hs, V, mode, apply_soc=apply_soc)
get_hr(model::TBModel, mode; apply_soc=false) = get_hr(model, model.params, mode, apply_soc=apply_soc)
function get_hr(model::TBModel, mode, index::Int64; apply_soc=false)
    # Fixed parameters of a system (target_directory) or the parameters of the model
    params = isempty(model.fixed_params[index]) ? get_params_for_strc(model, index) : model.fixed_params[index]
    return get_hr(model.hs[index], params, mode, apply_soc=apply_soc)
end

"""
    update!(model::TBModel, opt, dV)

Updates the parameters of the given TB model `model` using the provided optimizer `opt` and the gradient `dV`.

# Arguments
- `model`: A `TBModel` object that contains the parameters to be updated.
- `opt`: An optimization algorithm or method used to update the model's parameters.
- `dV`: The gradient of the loss w.r.t. to the model parameters.
"""
function update!(model::TBModel, opt, dV)
    update!(opt, model.params, dV)
end

"""
    get_model_gradient(model, dL_dHr)

Computes the gradient of the model's parameters using the given derivative of the Hamiltonian dL_dHr. If dL_dHr is not a vector of matrices (i.e., it represents multiple structures), 
the function assumes it contains gradients for multiple structures and returns the average gradient across these structures.

# Arguments
- `model`: A model object containing the parameters `V` and the geometry tensor `h`.
- `dL_dHr`: A matrix or array representing the derivative of the loss w.r.t. real-space Hamiltonian matrix elements.

# Returns
- The gradients for each parameter in `model.V`.
"""
function get_model_gradient(h, dL_dHr::Vector{<:AbstractMatrix}; soc=false)
    dV = zeros(size(h, 1))
    # Real part (projected to the spin-free basis with SOC) of dL_dHr, computed once per R instead of once per parameter
    G = [soc ? gradient_apply_spin_basis(real.(dL_dHr[R])) : real.(dL_dHr[R]) for R in eachindex(dL_dHr)]
    @tasks for v in axes(h, 1)
        for R in eachindex(G)
            dV[v] += sum_product(h[v, R], G[R])
        end
    end
    return dV
end

"""
    sum_product(A, B)

Return `sum(A .* B)`, visiting only the nonzeros of `A` if it is sparse.
"""
sum_product(A::AbstractMatrix, B::AbstractMatrix) = sum(A .* B)
function sum_product(A::SparseMatrixCSC, B::AbstractMatrix)
    rows = rowvals(A); vals = nonzeros(A)
    s = zero(promote_type(eltype(A), eltype(B)))
    @inbounds for col in axes(A, 2), n in nzrange(A, col)
        s += vals[n] * B[rows[n], col]
    end
    return s
end

"""
    get_model_gradient(ham::EffectiveHamiltonian, indices, reg, dL_dHr)

Computes the gradient of the loss w.r.t. the model parameters.

# Arguments
- `ham::EffectiveHamiltonian`: The effective Hamiltonian model.
- `indices::AbstractVector`: A set of structure indices.
- `reg`: A regularization term or parameter used in the gradient computation.
- `dL_dHr`: The derivative of the loss function with respect to the Hamiltonian.

# Returns
- `AbstractVector`: A collection of gradients, one for each model in the `ham.models`, computed using the provided indices, regularization term, and loss derivative.
"""
function get_model_gradient(model::TBModel, indices, reg, dL_dHr; soc=false)
    if any(model.update)
        @views dVs = map(enumerate(indices)) do (n, index)
            get_model_gradient(model.hs[index], dL_dHr[n], soc=soc)
        end
        dV_ = zeros(length(model.params), length(indices))
        for (n, index) in enumerate(indices)
            # structures with fixed parameters (target_directory) do not depend on the parameters of the model
            isempty(model.fixed_params[index]) && (dV_[model.params_per_strc[index], n] = dVs[n])
        end

        dV_grad = dropdims(sum(dV_, dims=2), dims=2)

        dV_penal = backward(reg, model.params)
        dV = @. ifelse(model.update, dV_grad + dV_penal, 0.)
        return dV
    else
        return zeros(length(model.params))
    end
end

"""
    init_params!(model, basis, conf=get_empty_config(); initas=get_init_params(conf))

Initialize the parameters of a `model` based on the provided configuration and initialization method.

# Arguments
- `model`: The model whose parameter array `V` will be initialized.
- `conf`: Configuration settings that can be used to customize how parameters are initialized. By default, an empty configuration is used.
- `initas`: Initialization method (e.g., `ones`, `random` or a file).

# Keyword Arguments
- `conf`: Configuration settings.
- `initas`: The initialization method or file path for parameters (see [`get_init_mode`](@ref)). Defaults to `ones`.
- `warn`: Warn about model parameters that are missing in the parameter file (they keep the value 1).
"""
function init_params!(model, conf=get_empty_config(); initas=get_init_params(conf), warn=true)
    if get_load_model(conf)
        set_params!(model, model_parameter_values(conf, "tb", string.(model.param_labels)))
        zero_excluded_params!(model, conf)
        return
    end
    init_mode = get_init_mode(initas)
    if init_mode == :ones
        set_params!(model, ones(length(model.params)))
    elseif init_mode == :rand
        set_params!(model, rand(length(model.params)))
    elseif init_mode == :zeros
        set_params!(model, zeros(length(model.params)))
    else
        parameters, parameter_values, _, _, conf_values = read_params(initas)
        check_consistency(conf_values, conf, params_file=initas)
        file_values = Dict(zip(parameters, parameter_values))
        missing_labels = similar(model.param_labels, 0)
        for (v, model_param) in enumerate(model.param_labels)
            if haskey(file_values, model_param)
                model.params[v] = file_values[model_param]
            else
                push!(missing_labels, model_param)
            end
        end
        if warn && !isempty(missing_labels)
            @warn "$(length(missing_labels)) of $(length(model.params)) TB parameters are not in $initas and start from 1: " *
                  join(string.(missing_labels[1:min(end, 10)]), ", ") * (length(missing_labels) > 10 ? ", ..." : "")
        end
    end
    zero_excluded_params!(model, conf)
end

"""
    excluded_pair_param(label, rcuts, onsite) -> Bool

Whether the TB parameter `label` belongs to a pair of elements without interactions (pair cutoff 0, see
[`get_rcut_matrix`](@ref) for `rcuts`): a parameter between different ions (`nnlabel ≥ 1`). With `onsite = false`,
the on-site terms of a species use its `nnlabel = 1` parameters, which are kept.
"""
function excluded_pair_param(label, rcuts, onsite)
    t1, t2 = label.ion_label.types
    iszero(rcuts[t1, t2]) || return false
    label.nnlabel ≥ 1 || return false
    return onsite || t1 ≠ t2
end

"""
    zero_excluded_params!(model, conf=get_empty_config())

Set the TB parameters of pairs of elements with the pair cutoff `rcut_<A>_<B> = 0` to zero (see
[`excluded_pair_param`](@ref)). They have no matrix elements, so they stay zero in a fit and in `params.dat`.
"""
function zero_excluded_params!(model, conf=get_empty_config())
    any(iszero, values(get_pair_rcuts(conf))) || return model
    rcuts = get_rcut_matrix(conf)
    onsite = get_onsite(conf)
    for (v, label) in enumerate(model.param_labels)
        excluded_pair_param(label, rcuts, onsite) && (model.params[v] = 0.0)
    end
    return model
end

"""
    get_params(model::TBModel)

Retrieve the parameters associated with a `TBModel`.

# Arguments
- `model::TBModel`: The tight-binding model instance from which to extract parameters.

# Returns
- The parameters stored in the `params` field of the given `TBModel` instance.
"""
get_params(model::TBModel) = model.params

"""
    write_params(model::TBModel, conf=get_empty_config())

Writes the parameters of a `TBModel` using its parameter labels and values.

# Arguments
- `model::TBModel`: The tight-binding model whose parameters need to be written.
- `conf`: (Optional) Configuration settings, defaults to an empty configuration.
"""
write_params(model::TBModel, conf=get_empty_config()) = write_params(model.param_labels, model.params, conf)

"""
    set_params!(model::TBModel, params)

Set the parameters of a `TBModel` instance while ensuring consistency with the model's structure.

# Arguments
- `model::TBModel`: The tight-binding model whose parameters are to be updated.
- `params`: The new parameter vector to assign to the model's `params` field.

# Error Conditions
- Throws an error if the parameter vector `params` is not of the correct size.

# Returns
- Updates the `params` field of the `model` in place if the consistency checks pass.
"""
function set_params!(model::TBModel, params)
    throw_error = size(model.params) ≠ size(params)
    if throw_error
        error("Parameter vector is not of correct size!")
    else
        model.params = params
    end
end

"""
    copy_params!(receiving_model::TBModel, sending_model::TBModel) -> Nothing

Copy matching parameters from one TB model to another.

# Arguments
- `receiving_model::TBModel`: The model whose parameters will be updated.
- `sending_model::TBModel`: The model providing parameter values.
"""
function copy_params!(receiving_model::TBModel, sending_model::TBModel)
    for (i, sending_label) in enumerate(sending_model.param_labels)
        for (j, receiving_label) in enumerate(receiving_model.param_labels)
            if sending_label == receiving_label
                receiving_model.params[j] = sending_model.params[i]
            end
        end
    end
end