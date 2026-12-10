struct EffectiveHamiltonian{T, S1, S2, IT, DC}
    Nstrc :: Int64
    models :: T
    systems :: Vector{String}
    sp_mode :: S1
    sp_diag :: S2
    sp_tol :: Float64
    sp_iterators :: IT
    soc :: Bool
    Rs :: Vector{Matrix{Float64}}
    device_ctx :: DC
end

function EffectiveHamiltonian(strcs, bases, comm, conf=get_empty_conf(); 
                              tb_model=get_tb_model(conf), 
                              ml_model=get_ml_model(conf),
                              ewald=get_ewald(conf), 
                              sp_mode=get_sp_mode(conf),
                              sp_diag=get_sp_diag(conf), 
                              sp_tol=get_sp_tol(conf), 
                              soc=get_soc(conf), 
                              ml_data_points=nothing, 
                              rank=0, 
                              nranks=1,
                              systems=[strc.system for strc in strcs],
                              device=nothing,
                              verbosity=get_verbosity(conf),
                              label="",
                              write_summary=true,
                              training=false,
                              ewald_reference=nothing,
                              keep_rllm=false,
                              sparse_iterators=true)

    if isempty(strcs) && isempty(bases)
        return EffectiveHamiltonian(0, Nothing[], String[], Dense(), Dense(), 1e-10, Tuple{Int64, Int64, Int64}[], false, [zeros(3, 1)], nothing)
    end

    check_model_species(strcs, conf)
    if rank == 0 && verbosity > 0; println("Building effective Hamiltonian model..."); end
    eff_ham_begin_time = MPI.Wtime() 

    Rs = [strc.Rs for strc in strcs]
    if rank == 0 && verbosity > 1; println("   Getting sparse iterators..."); end
    begin_time = MPI.Wtime()
    sp_iterators = map(zip(strcs, bases)) do (strc, basis)
        sparse_iterators ? get_sparse_iterator(strc, basis, conf, soc=soc) : [Tuple{Int64, Int64}[] for _ in axes(strc.Rs, 2)]
    end
    sp_time = MPI.Wtime() - begin_time
    if rank == 0 && verbosity > 1; println("    Sparse iterator time: $sp_time s"); end

    models = ()
    if tb_model
        if rank == 0 && verbosity > 1; println("   Getting TB model..."); end
        begin_time = MPI.Wtime()
        models = (models..., TBModel(strcs, bases, comm, conf, rank=rank, nranks=nranks, label=label, write_summary=write_summary,
                                       keep_rllm=keep_rllm))
        tb_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println("    TB time: $tb_time s"); end
    end
    if ml_model && tb_model
        if rank == 0 && verbosity > 1; println("   Getting ML model..."); end
        begin_time = MPI.Wtime()
        if get_ml_method(conf) == "envsk"
            isnothing(ml_data_points) && apply_envsk_settings!(conf)
            ml = EnvSKModel(strcs, bases, models[1], comm, conf, basis=ml_data_points, rank=rank, nranks=nranks,
                            label=label, write_summary=write_summary)
        else
            isnothing(ml_data_points) && apply_ml_settings!(conf)
            ml = HamiltonianKernel(strcs, bases, models[1], comm, conf, rank=rank, nranks=nranks, data_points=ml_data_points,
                                   label=label, write_summary=write_summary)
        end
        models = (models..., ml)
        ml_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println("    ML time: $ml_time s"); end
    end
    if soc
        if rank == 0 && verbosity > 1; println("   Getting SOC model..."); end
        begin_time = MPI.Wtime()
        soc_model = SOCModel(strcs, bases, comm, conf, rank=rank)
        models = (models..., soc_model)
        soc_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println("    SOC time: $soc_time s"); end
    end
    if ewald
        if rank == 0 && verbosity > 1; println("   Getting Ewald model..."); end
        begin_time = MPI.Wtime()
        apply_ewald_settings!(conf, strcs=strcs, comm=comm, training=training, rank=rank)
        ewald_model = EwaldOnsites(strcs, bases, comm, conf, rank=rank, label=label, write_summary=write_summary,
                                   training=training, reference=ewald_reference)
        models = (models..., ewald_model)
        ewald_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println("    Ewald time: $ewald_time s"); end
    end

    device_ctx = nothing
    device = isnothing(device) ? init_device(conf, comm) : device
    if uses_device_path(device)
        if rank == 0 && verbosity > 1; println("   Moving Hamiltonian models to device..."); end
        begin_time = MPI.Wtime()
        device_ctx = DeviceContext(device, models, strcs, bases, conf, soc=soc)
        device_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println("    Device time: $device_time s"); end
    end

    eff_ham_time = MPI.Wtime() - eff_ham_begin_time
    if rank == 0 && verbosity > 0; println("Effective Hamiltonian model time: $eff_ham_time s"); end

    return EffectiveHamiltonian(length(strcs), models, systems, sp_mode, sp_diag, sp_tol, sp_iterators, soc, Rs, device_ctx)
end

"""
    get_hamiltonian(ham::EffectiveHamiltonian, index, ks)

Construct the Hamiltonian matrix for given k-points `ks` from the real-space Hamiltonian and lattice vectors.

# Arguments
- `ham::EffectiveHamiltonian`: The effective Hamiltonian object.
- `index::Int`: The index of the structure for which the Hamiltonian is to be calculated.
- `ks`: The k-points for which the Hamiltonian matrix is to be calculated.
- `comm` (optional): The MPI communicator.

# Returns
- `Hk`: The Hamiltonian matrix in reciprocal space corresponding to the given k-points.
"""
uses_device_path(ham::EffectiveHamiltonian) = !isnothing(ham.device_ctx)

function get_hamiltonian(ham::EffectiveHamiltonian, index, ks; write_hr=false, config_index=index, system="", deflate=0)
    if uses_device_path(ham); return get_device_hamiltonian(ham, index, ks)[1]; end
    Hr = get_hr(ham, index)
    Hk = get_hamiltonian(Hr, ham.Rs[index], ks, ham.sp_diag)
    return Hk
end

function get_hamiltonian(ham::EffectiveHamiltonian, index, ks, comm; write_hr=false, config_index=index, system="", rank=rank, nranks=nranks, ham_file="ham.h5", deflate=0)
    if uses_device_path(ham)
        if write_hr; write_ham(get_hr(ham, index), ham.Rs[index], comm, config_index, space="r", system=system, rank=rank, nranks=nranks, filename=ham_file, temp=true, deflate=deflate); end
        return get_device_hamiltonian(ham, index, ks)[1]
    end
    Hr = get_hr(ham, index)
    if write_hr; write_ham(Hr, ham.Rs[index], comm, config_index, space="r", system=system, rank=rank, nranks=nranks, filename=ham_file, temp=true, deflate=deflate); end
    Hk = get_hamiltonian(Hr, ham.Rs[index], ks, ham.sp_diag)
    return Hk
end

"""
    get_hr(ham::EffectiveHamiltonian, index)

Retrieve the real-space Hamiltonian (`Hr`) by combining contributions from individual models within the `EffectiveHamiltonian`.

# Arguments
- `ham::EffectiveHamiltonian`: The effective Hamiltonian object.
- `index::Int`: The index of the structure for which the Hamiltonian is to be calculated.

# Returns
- `Hr`: The combined real-space Hamiltonian matrix, obtained by summing the Hamiltonians of all the models in the `ham.models` tuple.
"""
function get_hr(ham::EffectiveHamiltonian, index)
    Hr = mapreduce(+, ham.models) do model
        get_hr(model, ham.sp_mode, index, apply_soc=ham.soc)
    end
    return Hr
end

"""
    update!(ham::EffectiveHamiltonian, opt, dL_dHr)

Update the parameters of each model within the `EffectiveHamiltonian` object using a provided update rule.

# Arguments
- `ham::EffectiveHamiltonian`: The effective Hamiltonian object containing multiple models.
- `opt`: An optimizer object specifying the update rule (e.g., ADAM).
- `model_grad`: The gradient of the loss w.r.t. the model parameters.

# Returns
- This function modifies the `ham` object in place, updating the parameters of each model it contains.
"""
function update!(ham::EffectiveHamiltonian, opt, model_grad)
    for (model, grad) in zip(ham.models, model_grad)
        update!(model, opt, grad)
    end
end

"""
    copy_params!(receiving_ham::H1, sending_ham::H2) where {H1,H2<:EffectiveHamiltonian}

Copy parameters from one EffectiveHamiltonian (`sending_ham`) to another (`receiving_ham`).

# Arguments
- `receiving_ham`: The Hamiltonian object that will receive the parameters.
- `sending_ham`: The Hamiltonian object providing the parameters to be copied.
"""
function copy_params!(receiving_ham::H1, sending_ham::H2) where {H1,H2<:EffectiveHamiltonian}
    for (receiving_model, sending_model) in zip(receiving_ham.models, sending_ham.models) 
        copy_params!(receiving_model, sending_model)
    end
end

"""
    write_params(eff_ham::EffectiveHamiltonian, conf)

Writes the parameters of all models contained within an `EffectiveHamiltonian`.

# Arguments
- `eff_ham::EffectiveHamiltonian`: An EffectiveHamiltonian model.
- `conf::Config`: A configuration object.

# Behavior
- Iterates through all models within `eff_ham` and calls `write_params(model)` for each.
"""
function write_params(eff_ham::EffectiveHamiltonian, conf=get_empty_config())
    for model in eff_ham.models
        write_params(model, conf)
    end
end

"""
    get_ewald_reference(eff_ham)

The species means subtracted from the Ewald potentials of `eff_ham` (`EwaldOnsites.means`), e.g. of the training set,
which the validation set uses with `centering = reference`; `nothing` without Ewald model.
"""
function get_ewald_reference(eff_ham)
    n = findfirst(m -> m isa EwaldOnsites, eff_ham.models)
    return isnothing(n) ? nothing : eff_ham.models[n].means
end

function get_ml_data_points(eff_ham, conf=get_empty_config(); tb_model=get_tb_model(conf), ml_model=get_ml_model(conf))
    if tb_model && ml_model
        if eff_ham.models[2] isa HamiltonianKernel
            return eff_ham.models[2].data_points
        elseif eff_ham.models[2] isa HamiltonianKernelPrecalced
            return eff_ham.models[2].kp.datapoints
        elseif eff_ham.models[2] isa EnvSKModel
            return eff_ham.models[2].basis
        end
    else
        return nothing
    end
end

"""
    get_sparse_iterator(strc, basis, conf=get_empty_config(), rcut=get_rcut(conf), rcut_tol=get_rcut_tol(conf);
                        soc=get_soc(conf), rcut_pair_selection=get_rcut_pair_selection(conf))

Constructs an iterator that generates sparse matrix indices for interactions within a specified cutoff radius.

# Arguments
- `strc`: A structure object containing information about ions, positions, lattice, and grid points.
- `basis`: A basis object, containing the orbitals associated with each ion.
- `conf`: Configuration object, which contains relevant simulation parameters.
- `rcut`: A cutoff radius, that defines the maximum distance for interactions to be included (pair cutoffs
  `rcut_<A>_<B>` of `conf` up to `rcut`; pairs with cutoff 0 keep only on-site terms).
- `rcut_tol`: Width of the smooth cutoff, see [`pair_in_cutoff`](@ref).
- `rcut_pair_selection`: value of the `rcut_pair_selection` tag, see [`pair_in_cutoff`](@ref).

# Returns
- `indices`: A vector of vectors, where each sub-vector corresponds to a specific grid point (denoted by `R`) 
  and contains tuples `(i, j)` representing the sparse matrix indices for interactions within the cutoff radius.
"""
function get_sparse_iterator(strc, basis, conf=get_empty_config(), rcut=get_rcut(conf), rcut_tol=get_rcut_tol(conf);
                             soc=get_soc(conf), rcut_pair_selection=get_rcut_pair_selection(conf))
    Norb_per_ion = soc ? 2 .* length.(basis.orbitals) : length.(basis.orbitals)
    offset = cumsum(vcat(0, Norb_per_ion[1:end-1]))
    TRs = [SVector{3, Float64}(T) for T in eachcol(frac_to_cart(strc.Rs, strc.lattice))]
    NR = size(strc.Rs, 2)
    rcuts = get_rcut_matrix(conf; rcut=rcut)
    parts = tmap(grid_cell_chunks(strc.point_grid)) do chunk
        indices = [Tuple{Int64, Int64}[] for _ in 1:NR]
        for (grid_point, inds) in chunk, nn_grid_point in nn_grid_points(grid_point, strc.point_grid.dictR),
            (jion, R) in strc.point_grid.dictR[nn_grid_point], iion in inds
            rcut_pair = rcuts[strc.ions[iion].type, strc.ions[jion].type]
            r_ref = normdiff(strc.ions[iion].pos, strc.ions[jion].pos - TRs[R])
            if iszero(rcut_pair)
                iszero(r_ref) || continue
            elseif rcut_pair_selection == "frame"
                r_dist = normdiff(strc.ions[iion].pos - strc.ions[iion].dist, strc.ions[jion].pos - TRs[R] - strc.ions[jion].dist)
                r_dist < rcut_pair + max(rcut_tol, 0.0) || continue
            else
                r_ref ≤ rcut_pair || continue
            end
            for iorb in 1:Norb_per_ion[iion], jorb in 1:Norb_per_ion[jion]
                push!(indices[R], (offset[iion] + iorb, offset[jion] + jorb))
            end
        end
        indices
    end
    return [reduce(vcat, [part[R] for part in parts]) for R in 1:NR]
end