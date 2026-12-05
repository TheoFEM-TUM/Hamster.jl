"""
    mutable struct SOCModel{V, M}

A mutable struct representing a model for Spin-Orbit Coupling (SOC) effects.

# Type Parameters
- `V`: Type representing a structure-specific ion labeling or identifier.
- `M`: Type of the matrices describing SOC interactions, e.g., `Matrix{ComplexF64}`.

# Fields
- `params::Vector{Float64}`: A vector of model parameters.
- `param_labels::Vector{UInt8}`: A vector of integer labels identifying which parameters belong to which ion.
- `types_per_strc::Vector{V}`: A vector containing the ion labeling or types for each structure in the dataset.
- `matrices::OrderedDict{UInt8, M}`: Ordered dictionary mapping integer type keys to SOC matrices for the orbital basis.
- `Rs_info::Matrix{Int64}`: Matrix storing R0 and number of translation vectors for each structure.
- `update::Bool`: Flag indicating whether the model is currently set to update its parameters.
"""
mutable struct SOCModel{V, M}
    params :: Vector{Float64}
    param_labels :: Vector{UInt8}
    types_per_strc :: Vector{V}
    matrices :: OrderedDict{UInt8, M}
    Rs_info :: Matrix{Int64}
    update :: Bool
end

function SOCModel(strcs::Vector{Structure}, bases::Vector{<:Basis}, comm, conf=get_empty_config(); 
        rank=0,
        update_soc=get_soc_update(conf))
    
    soc_matrices_per_type = OrderedDict{UInt8, Matrix{ComplexF64}}()
    types_per_strc = Vector{UInt8}[]
    Rs_info = zeros(Int64, 2, length(strcs))
    
    for n in eachindex(strcs)
        types_for_strc = get_ion_types(strcs[n].ions, conf, withorbitals=true)
        push!(types_per_strc, types_for_strc)

        soc_matrices = get_soc_matrices(strcs[n], bases[n], conf)
        merge_soc_matrices!(soc_matrices_per_type, soc_matrices)

        Rs_info[1, n] = size(strcs[n].Rs, 2)
        Rs_info[2, n] = findR0(strcs[n].Rs)
    end

    param_labels_local = UInt8.(collect(keys(soc_matrices_per_type)))
    param_labels = MPI.gather(param_labels_local, comm, root=0)
    if rank == 0
        # Sorted, such that the order of the elements does not depend on how the structures are distributed over the ranks
        param_labels = sort!(unique(Iterators.flatten(param_labels)))
        nparams = length(param_labels)
    else
        param_labels = UInt8[]
        nparams = 0
    end
    nparams = MPI.Bcast(nparams, 0, comm)

    if rank ≠ 0
        resize!(param_labels, nparams)
    end
    MPI.Bcast!(param_labels, comm, root=0)
    MPI.Barrier(comm)

    params = init_soc_params(param_labels, conf, warn=rank==0)
    return SOCModel(params, param_labels, types_per_strc, soc_matrices_per_type, Rs_info, update_soc)
end

get_param(soc_model::SOCModel, type) = soc_model.params[findfirst(t->t==type, soc_model.param_labels)]

check_param_type(soc_model, param_index, type) = findfirst(k->k==type, soc_model.param_labels) == param_index

"""
    get_hr(soc_model::SOCModel, sp_mode, index; apply_soc=true) -> BlockDiagonal

Constructs the Hamiltonian representation for a given spin-orbit coupling (SOC) model.

# Arguments
- `soc_model::SOCModel`: The spin-orbit coupling model containing ion types, parameters, and matrices.
- `sp_mode`: Unused parameter (possibly reserved for future functionality).
- `index`: The index of the ion type for parameter retrieval.
- `apply_soc::Bool` (default: `true`): If `true`, applies SOC-related modifications (not explicitly used in this function).

# Returns
- A `BlockDiagonal` matrix where each block corresponds to an ion type, with parameters expanded and applied to SOC matrices.
"""
function get_hr(soc_model::SOCModel, sp_mode, index; apply_soc=true)
    Msoc = BlockDiagonal([get_param(soc_model, type) * soc_model.matrices[type] for type in soc_model.types_per_strc[index]])
    Msoc = convert_block_matrix_to_sparse(Msoc)
    Mzero = spzeros(ComplexF64, size(Msoc, 1), size(Msoc, 2))
    Hr = [ifelse(R == soc_model.Rs_info[2, index], Msoc, Mzero) for R in 1:soc_model.Rs_info[1, index]]
    return Hr
end

"""
    update!(soc_model::SOCModel, opt, dparams) -> Nothing

Updates the parameters of a spin-orbit coupling (SOC) model using an optimization routine.

# Arguments
- `soc_model::SOCModel`: The SOC model whose parameters will be updated.
- `opt`: The optimizer or update rule to apply to the parameters.
- `dparams`: The parameter updates (e.g., gradients or step values).
"""
function update!(soc_model::SOCModel, opt, dparams)
    update!(opt, soc_model.params, dparams)
end

"""
    get_model_gradient(soc_model::SOCModel, indices, reg, dL_dHr)

Computes the gradient of loss w.r.t. the SOC model's parameters.

# Arguments:
- `soc_model::SOCModel`: The SOC model.
- `indices`: The structure indices (not used here).
- `reg`: A regularization term that penalizes certain parameter values to avoid overfitting or enforce specific behavior.
- `dL_dHr`: Gradient of the loss w.r.t. the Hamiltonian matrix elements.

# Returns:
- `dparams`: A vector containing the gradient of the loss w.r.t. the model parameters (zero if the parameters are not
  updated, also without the regularization term).
"""
function get_model_gradient(soc_model::SOCModel, indices, reg, dL_dHr; soc=true)
    dparams = zeros(length(soc_model.params))
    soc_model.update || return dparams
    for (n, index) in enumerate(indices)
        dL_dHr0 = dL_dHr[n][soc_model.Rs_info[2, index]]
        offset = 0
        for type in soc_model.types_per_strc[index]
            Msoc = soc_model.matrices[type]
            block = offset+1:offset+size(Msoc, 1)
            param_index = findfirst(==(type), soc_model.param_labels)
            if !isnothing(param_index)
                dparams[param_index] += real(sum_product(Msoc, dL_dHr0[block, block]))
            end
            offset += size(Msoc, 1)
        end
    end
    dparams_penal = backward(reg, soc_model.params)
    return dparams + dparams_penal
end

"""
    init_soc_params(ions, conf=get_empty_config(); initas=get_soc_init_params(conf)) -> Vector{Float64}

Initializes spin-orbit coupling (SOC) parameters for a given set of ions based on the specified initialization method.

# Arguments
- `ions`: A collection of ion objects.
- `conf`: (Optional) Configuration object used for consistency checks. Defaults to `get_empty_config()`.
- `initas`: (Optional) Specifies the initialization method (see [`get_init_mode`](@ref)):
  - `zeros`: Initializes all parameters to zero.
  - `ones`: Initializes all parameters to one.
  - `rand`: Initializes parameters with random values.
  - File path: Reads SOC parameters from a parameter file. Elements of the file that are not in `ion_types` are
    ignored; elements without an entry in the file start from zero (with a warning if `warn=true`).
"""
function init_soc_params(ion_types, conf=get_empty_config(); initas=get_soc_init_params(conf), warn=true)
    get_load_model(conf) && return model_parameter_values(conf, "soc", string.(ion_types))
    Nparams = length(ion_types)
    init_mode = get_init_mode(initas)
    if init_mode == :zeros
        return zeros(Nparams)
    elseif init_mode == :ones
        return ones(Nparams)
    elseif init_mode == :rand
        return rand(Nparams)
    else
        params = zeros(Nparams)
        _, _, unique_ion_types, soc_params, conf_values = read_params(initas)
        check_consistency(conf_values, conf, params_file=initas)
        file_types = element_to_number.(unique_ion_types)
        for (n, type) in enumerate(file_types)
            index = findfirst(t->type==t, ion_types)
            isnothing(index) || (params[index] = soc_params[n])
        end
        missing_types = filter(t -> t ∉ file_types, ion_types)
        if warn && !isempty(missing_types)
            @warn "No SOC parameter for $(join(number_to_element.(missing_types), ", ")) in $initas; it starts from zero."
        end
        return params
    end
end

"""
    get_params(soc_model::SOCModel) -> Vector

Retrieves the parameters of a given spin-orbit coupling (SOC) model.

# Arguments
- `soc_model::SOCModel`: The SOC model containing the parameter set.

# Returns
- A vector of parameters associated with the SOC model.
"""
get_params(soc_model::SOCModel) = soc_model.params

"""
    set_params!(soc_model::SOCModel, params) -> Nothing

Updates the parameters of a spin-orbit coupling (SOC) model.

# Arguments
- `soc_model::SOCModel`: The SOC model whose parameters will be updated.
- `params`: A vector of new parameters to assign to the model.
"""
function set_params!(soc_model::SOCModel, params)
    throw_error = size(soc_model.params) ≠ size(params)
    if throw_error
        error("Parameter vector is not of correct size!")
    else
        soc_model.params = params
    end
end

"""
    copy_params!(receiving_model::SOCModel, sending_model::SOCModel) -> Nothing

Copy matching parameters from one SOC model to another.

# Arguments
- `receiving_model::SOCModel`: The model whose parameters will be updated.
- `sending_model::SOCModel`: The model providing parameter values.
"""
function copy_params!(receiving_model::SOCModel, sending_model::SOCModel)
    for (i, sending_label) in enumerate(sending_model.param_labels)
        for (j, receiving_label) in enumerate(receiving_model.param_labels)
            if sending_label == receiving_label
                receiving_model.params[j] = sending_model.params[i]
            end
        end
    end
end

"""
    write_params(soc_model::SOCModel, conf=get_empty_config()) -> Nothing

Writes the parameters of a spin-orbit coupling (SOC) model to a file.

# Arguments
- `soc_model::SOCModel`: The SOC model whose parameters will be written.
- `conf`: Configuration settings (default: an empty configuration from `get_empty_config()`).
"""
function write_params(soc_model::SOCModel, conf=get_empty_config())
    parameters, parameter_values, _, _, conf_values, ewald_types, ewald_parameters, pol_types, pol_parameters = read_params("params.dat")
    check_consistency(conf_values, conf)
    write_params(parameters, parameter_values, number_to_element.(soc_model.param_labels), soc_model.params, conf,
                 ewald_types=ewald_types, ewald_parameters=ewald_parameters, pol_types=pol_types, pol_parameters=pol_parameters)
end