"""
    mutable struct HamiltonianKernel{T1, T2, T3}

A kernel structure used for computing weighted similarity functions. The similarities of the descriptors to all data points
are evaluated on the fly (`sim_mat = false`); see `HamiltonianKernelPrecalced` for precalculated similarity matrices (default).

# Fields
- `params :: Vector{Float64}`: Weights for each data point.
- `data_points :: Vector{T1}`: Data points.
- `sim_params :: T2`: Parameters for the similarity function.
- `structure_descriptors :: Vector{T3}`: Descriptors of the matrix elements of each structure (one sparse matrix per `R`).
- `update :: Bool`: Whether the parameters are optimized.
"""
mutable struct HamiltonianKernel{T1, T2, T3}
    params :: Vector{Float64}
    data_points :: Vector{T1}
    sim_params :: T2
    structure_descriptors :: Vector{T3}
    update :: Bool
end

#ham_val = EffectiveHamiltonian(val_strcs, val_bases, comm_active, conf, rank=active_rank, nranks=active_size, ml_data_points=get_ml_data_points(ham_train, conf))

"""
    HamiltonianKernel(strcs, bases, model, conf)

Constructor for a HamiltonianKernel model. Returns a `HamiltonianKernelPrecalced` (precalculated similarity matrices) if
`sim_mat = true`.
"""
function HamiltonianKernel(strcs::Vector{<:Structure}, bases::Vector{<:Basis}, model, comm, conf=get_empty_config(), data_points_arg = nothing;
                            data_points = data_points_arg,
                            label = "",
                            write_summary = true,
                            verbosity=get_verbosity(conf),
                            Ncluster=get_ml_ncluster(conf),
                            Npoints=get_ml_npoints(conf),
                            sim_params=get_ml_sim_params(conf), 
                            sp_tol=get_sp_tol(conf),
                            update_ml=get_ml_update(conf),
                            sample_strat = get_ml_sample_strat(conf),
                            only_sample = get_only_sample(conf),
                            kernel_chunck_size = get_ml_kernel_chunk_size(conf),
                            kernel_strat = get_ml_kernel_strat(conf),
                            sample_norm = get_ml_sample_norm(conf),
                            sim_mat = get_ml_sim_mat(conf),
                            rank=0,
                            nranks=1,
                            simmat_prefix="simmat")
    summary_strcs, summary_bases = strcs, bases
    Nstrc = length(strcs)
    structure_descriptors = Vector{Any}(undef, Nstrc)
    tmap!(structure_descriptors, 1:Nstrc) do n
        get_tb_descriptor(
            model.hs[n],
            model.params,
            strcs[n],
            bases[n],
            conf
        )
    end
    systems = [strc.system for strc in strcs]
    strcs = nothing
    bases = nothing
    GC.gc()
    if get_load_model(conf)
        # Parameters and data points of a model file (load_model)
        params, data_points = model_ml_parameters(conf)
        weights = ones(Int, length(data_points))
    elseif get_init_mode(get_ml_init_params(conf)) != :file && data_points === nothing
        Npoints_local = floor(Int64, Npoints / nranks)
        Ncluster_local = floor(Int64, Ncluster / nranks)
        #Ncluster_local = Ncluster
        Np_per_strc = zeros(Int, length(structure_descriptors))
        if sample_strat == "cluster"
            @info "Sampling data points using clustering strategy with Ncluster = $Ncluster_local"
            
            reshaped_descr = reshape_structure_descriptors(structure_descriptors, Np_per_strc, get_ml_weight_factor(conf))
            data_points_local = sample_structure_descriptors(reshaped_descr, Ncluster=Ncluster_local, Npoints=Npoints_local, ml_sampling=get_ml_sampling(conf), dim_weights=get_dim_weights(conf))
            #println("Np_per_strc: ", Np_per_strc)
        elseif sample_strat == "single_rank"
            @info "Sampling data points using single_rank strategy with Ncluster = $Ncluster"

            # build local descriptor matrix
            data_points_local = reshape_structure_descriptors(structure_descriptors, Np_per_strc, get_ml_weight_factor(conf))

            #println("local size: ", size(data_points_local))

            dim = size(data_points_local, 1)
            local_cols = size(data_points_local, 2)

            # gather number of columns from all ranks
            counts_1 = MPI.Gather(local_cols, 0, comm)
            counts_1 = MPI.bcast(counts_1, 0, comm)

            data_points_buf = nothing
            recv_mat = nothing

            if rank == 0
                total_cols = sum(counts_1)

                println("total columns: ", total_cols)

                recv_mat = Matrix{Float32}(undef, dim, total_cols)

                # MPI expects number of elements
                counts_elements = counts_1 .* dim

                data_points_buf = MPI.VBuffer(vec(recv_mat), counts_elements)
            end

            # gather all matrices as flat vectors
            MPI.Gatherv!(
                vec(data_points_local),
                data_points_buf,
                0,
                comm
            )

            # gather structure counts
            #Np_per_strc_per_rank = MPI.Gather(Np_per_strc, 0, comm)

            if rank == 0
                total_cols = sum(counts_1)

                reshaped_descr = reshape(data_points_buf.data, dim, total_cols)

                println("size reshaped_descr: ", size(reshaped_descr))

                # combine structure counts
                #Np_per_strc = vcat(Np_per_strc_per_rank...)

                #println("Np_per_strc: ", Np_per_strc)

                # sampling
                data_points_local = sample_structure_descriptors(
                    reshaped_descr,
                    Ncluster = Ncluster,
                    Npoints = Npoints,
                    ml_sampling = get_ml_sampling(conf),
                    dim_weights = get_dim_weights(conf)
                )

            else
                data_points_local = Matrix{Float64}(undef, dim - 1, 0)
            end

        elseif sample_strat == "cluster_single"
            
            data_points_local = Vector{Any}(undef, Nstrc)
            N_points_vec = [1 for i in 1:Nstrc]
            tforeach(1:Nstrc) do i
                strc_descriptors = reshape_structure_descriptor_single_system(structure_descriptors[i])
                N_descr = size(strc_descriptors)[2]
                N_points_single = ceil(Int, N_descr/4)
                Ncluster_single = ceil(Int, N_points_single/4)
                #N_points_single = Npoints
                #Ncluster_single = Ncluster
                N_points_vec[i] = N_points_single
                data_points_local[i] = sample_structure_descriptors(strc_descriptors, Ncluster=Ncluster_single, Npoints=N_points_single, ml_sampling=get_ml_sampling(conf), dim_weights=get_dim_weights(conf))
                #println(size(data_points_local[i]))
                system = systems[i]
                @info "$system Sampling data points using clustering single strategy with Ncluster = $Ncluster_single and Npoints_local_total = $N_points_single"
            end
            data_points_local = reduce(vcat, data_points_local)
        elseif sample_strat == "split"
            if rank == 0
                @info "Sampling data points using split strategy with Ncluster = $Ncluster"
            end

            # build local descriptor matrix
            data_points_local = reshape_structure_descriptors(structure_descriptors, Np_per_strc, get_ml_weight_factor(conf))

            #println("local size: ", size(data_points_local))

            dim = size(data_points_local, 1)
            local_cols = size(data_points_local, 2)

            # gather number of columns from all ranks
            counts_1 = MPI.Gather(local_cols, 0, comm)
            counts_1 = MPI.bcast(counts_1, 0, comm)

            data_points_buf = nothing
            recv_mat = nothing

            if rank == 0
                total_cols = sum(counts_1)

                println("total columns: ", total_cols)

                recv_mat = Matrix{Float32}(undef, dim, total_cols)

                # MPI expects number of elements
                counts_elements = counts_1 .* dim

                data_points_buf = MPI.VBuffer(vec(recv_mat), counts_elements)
            end

            # gather all matrices as flat vectors
            MPI.Gatherv!(
                vec(data_points_local),
                data_points_buf,
                0,
                comm
            )

            # gather structure counts
            #Np_per_strc_per_rank = MPI.Gather(Np_per_strc, 0, comm)

            sampling_start_time = MPI.Wtime()
            sampling_data = nothing
            if rank == 0
                total_cols = sum(counts_1)
                reshaped_descr = reshape(data_points_buf.data, dim, total_cols)

                sub_descr = build_submatrices(reshaped_descr, conf)
                keys_list = collect(keys(sub_descr))
                Np_Nc_dict = calc_npoint_ncluster(sub_descr, Npoints, Ncluster, conf)

                sort!(keys_list; by = k -> Np_Nc_dict[k][1], rev = true)
                keys_by_rank = [eltype(keys_list)[] for _ in 1:nranks]
                Np_by_rank = zeros(Int, nranks)
                for key in keys_list
                    target_rank = argmin(Np_by_rank)
                    push!(keys_by_rank[target_rank], key)
                    Np_by_rank[target_rank] += Np_Nc_dict[key][1]
                end

                sampling_data = (sub_descr, keys_by_rank, Np_Nc_dict)
            end

            sub_descr, keys_by_rank, Np_Nc_dict = MPI.bcast(sampling_data, comm)
            local_keys = keys_by_rank[rank + 1]
            sort!(local_keys; by = key -> Np_Nc_dict[key][1])
            data_points_local = SVector{dim - 1, Float64}[]

            sampled_by_key = Vector{Vector{SVector{dim - 1, Float64}}}(undef, length(local_keys))
            N_key_finished = Threads.Atomic{Int}(0)
            if kernel_strat == "Sample"
                tmap!(sampled_by_key, eachindex(local_keys); scheduler=GreedyScheduler()) do n
                    key = local_keys[n]
                    Np, Nc = Np_Nc_dict[key]
                    elapsed = @elapsed result = sample_structure_descriptors(
                        sub_descr[key],
                        Ncluster=Nc,
                        Npoints=Np,
                        ml_sampling=get_ml_sampling(conf),
                        dim_weights=get_dim_weights(conf),
                        kernel_strat = kernel_strat,
                        sample_norm = sample_norm
                    )
                    finished = Threads.atomic_add!(N_key_finished, 1) + 1
                    
                    @info "Rank $rank thread $(Threads.threadid()) finished key $key with Np=$Np, Nc=$Nc in $(round(elapsed, digits=2)) s. ($finished / $(length(local_keys)) local keys)"
                    result
                end
            else

                sampled_by_key = map(eachindex(local_keys)) do n
                    key = local_keys[n]
                    Np, Nc = Np_Nc_dict[key]

                    elapsed = @elapsed result = sample_structure_descriptors(
                        sub_descr[key],
                        Ncluster=Nc,
                        Npoints=Np,
                        ml_sampling=get_ml_sampling(conf),
                        dim_weights=get_dim_weights(conf),
                        kernel_strat=kernel_strat,
                        sample_norm=sample_norm
                    )

                    finished = Threads.atomic_add!(N_key_finished, 1) + 1
                    @info "Rank $rank finished key $key with Np=$Np, Nc=$Nc in $(round(elapsed, digits=2)) s. ($finished / $(length(local_keys)) local keys)"

                    result
                end
            end

            for sampled_key in sampled_by_key
                append!(data_points_local, sampled_key)
            end

            MPI.Barrier(comm)
            sampling_time = MPI.Allreduce(MPI.Wtime() - sampling_start_time, max, comm)
            if rank == 0 && verbosity > 0
                println("Sampling data points using split strategy finished in $sampling_time s.")
            end
        end
        local_counts::Int32 = length(data_points_local)
        counts = MPI.Gather(local_counts, 0, comm)
        counts = MPI.bcast(counts, 0, comm)

        data_points_buf = nothing
        if rank == 0
            data_points_buf = MPI.VBuffer(similar(data_points_local, sum(counts)), counts)
            if verbosity > 1
                println("Npoints_local sampled: ", Npoints_local)
                println("nranks: ", nranks)
            end
        end

        MPI.Gatherv!(view(data_points_local, 1:counts[rank + 1]), data_points_buf, 0, comm)
        data_points = rank == 0 ? data_points_buf.data : nothing
        weights = nothing
        if rank == 0
            d_counts = Hamster.countmap(map(x -> round.(x; digits=6), data_points))
            data_points = collect(keys(d_counts))
            weights = collect(values(d_counts))
            #data_points = data_points_buf.data
        end
        data_points = MPI.bcast(data_points, comm)
        weights = MPI.bcast(weights, comm)

        N_real = length(weights)
        N_theo = sum(weights)
        # COV_EXCL_START
        if N_real ≠ Npoints && rank == 0 && verbosity > 0
            #@info "Number of samples changed from $Npoints to $N_theo"
        end
        if rank == 0 && verbosity > 0
            @info "Number of datapoints changed from $N_theo to $N_real"
        end

    elseif data_points === nothing
        _, data_points = read_ml_params(conf, filename=get_ml_init_params(conf))
        weights = ones(Int, length(data_points))
    else
        weights = ones(Int, length(data_points))
    end
    get_load_model(conf) || ((params, data_points) = init_ml_params!(data_points, conf))
    # mode = expand puts the data points of the old model in front of the new ones
    length(weights) < length(data_points) && (weights = vcat(ones(Int, length(data_points) - length(weights)), weights))

    if rank == 0
        filename = only_sample ? "ml_params_sample" : "ml_params_temp"
        write_params((params, data_points), conf, filename=filename)
        if only_sample
            @info "Only sampling data points and writing to file because only_sample=true. Stopping program now."
            sleep(10)
            throw(ErrorException("Forcefully stopping programm because of only_sample=true"))
        end
    end

    kernel = HamiltonianKernel(params, data_points, sim_params, structure_descriptors, update_ml)
    sim_mat && return HamiltonianKernelPrecalced(kernel, rank, systems, conf, weights=weights, tol=sp_tol, simmat_prefix=simmat_prefix)
    # The coverage summary compares every descriptor with every data point, as the kernel evaluated on the fly
    write_summary && write_model_summary(kernel, summary_strcs, summary_bases, comm, conf, rank=rank, label=label)
    return kernel
end


(k::HamiltonianKernel)(xin) = mapreduce(wx->wx[1]*exp_sim(wx[2], xin, σ=k.sim_params), +, zip(k.params, k.data_points))

"""
    get_hr(kernel::HamiltonianKernel, mode, index; apply_soc=false) -> Vector{Matrix{Float64}}

Constructs a set of real-space Hamiltonians from a `HamiltonianKernel`.

# Arguments
- `kernel::HamiltonianKernel`: The Hamiltonian kernel used for computing matrix elements.
- `mode`: Specifies the sparsity mode.
- `index`: Index specifying which structure to evaluate.

# Keyword Arguments
- `apply_soc`: If `true`, applies the spin-orbit coupling (SOC) basis transformation.

# Returns
- A vector of real-space Hamiltonian matrices, optionally modified with SOC transformations.
"""
function get_hr(kernel::HamiltonianKernel, mode::Dense, index; apply_soc=false)
    h_env = kernel.structure_descriptors[index]
    Hr = get_empty_complex_hamiltonians(size(h_env[1], 1), length(h_env), mode)
    for R in eachindex(h_env)
        is, js, hins = findnz(h_env[R])
        vals = evaluate_kernel(kernel, hins)
        for t in eachindex(vals)
            Hr[R][is[t], js[t]] = vals[t]
        end
    end
    return apply_soc ? apply_spin_basis.(Hr) : Hr
end

function get_hr(kernel::HamiltonianKernel, mode::Sparse, index; apply_soc=false)
    h_env = kernel.structure_descriptors[index]
    Nε = size(h_env[1], 1)
    Hr = get_empty_complex_hamiltonians(Nε, length(h_env), mode)
    for R in eachindex(h_env)
        is, js, hins = findnz(h_env[R])
        Hr[R] = sparse(is, js, evaluate_kernel(kernel, hins), Nε, Nε)
    end
    return apply_soc ? apply_spin_basis.(Hr) : Hr
end

"""
    evaluate_kernel(kernel::HamiltonianKernel, hins) -> Vector{Float64}

Evaluate the kernel model for every descriptor in `hins` (in parallel).
"""
function evaluate_kernel(kernel::HamiltonianKernel, hins)
    vals = Vector{Float64}(undef, length(hins))
    tforeach(eachindex(hins)) do t
        vals[t] = kernel(hins[t])
    end
    return vals
end

"""
    update!(kernel::HamiltonianKernel, opt, grad)

Updates the parameters of a `HamiltonianKernel` using an optimization method `opt`.

# Arguments
- `kernel::HamiltonianKernel`: The Hamiltonian kernel whose parameters are to be updated.
- `opt`: The optimizer used to perform the update.
- `grad`: The gradient used for updating the parameters.
"""
function update!(kernel::HamiltonianKernel, opt, grad)
    update!(opt, kernel.params, grad)
end

"""
    get_params(kernel::HamiltonianKernel)

Retrieve the parameters associated with a `HamiltonianKernel`.

# Arguments
- `kernel::HamiltonianKernel`: The Hamiltonian kernel instance from which to extract parameters.

# Returns
- The parameters stored in the `ws` field of the given `HamiltonianKernel` instance.
"""
get_params(kernel::HamiltonianKernel) = kernel.params

"""
    copy_params!(receiving_model::HamiltonianKernel, sending_model::HamiltonianKernel) -> Nothing

Copy parameters from one Hamiltonian kernel to another.

# Arguments
- `receiving_model::HamiltonianKernel`: The kernel that will receive the parameters.
- `sending_model::HamiltonianKernel`: The kernel providing the parameters.
"""
function copy_params!(receiving_model::HamiltonianKernel, sending_model::HamiltonianKernel)
    set_params!(receiving_model, get_params(sending_model))
end

"""
    write_ml_header(io, conf)

Write the header (`begin` ... `end`) of an ML parameter file: the settings of `ML_HEADER_TAGS`, `rcut_pair_selection`
and the pair cutoffs `rcut_<A>_<B>` of the Options block (read back by `apply_ml_settings!` and `check_ml_settings`).
"""
function write_ml_header(io, conf)
    println(io, "begin ", get_system(conf))
    for key in ML_HEADER_TAGS
        value = ml_setting(conf, key)
        text = value isa AbstractVector ? (isempty(value) ? "0" : join(value, " ")) : string(value)
        println(io, "  $key = ", text)
    end
    println(io, "  rcut_pair_selection = ", get_rcut_pair_selection(conf))
    for ((a, b), value) in sort(collect(get_pair_rcuts(conf)))
        println(io, "  rcut_$(a)_$(b) = ", value)
    end
    println(io, "end")
    println(io, "")
end

"""
    write_params(kernel::HamiltonianKernel, conf=get_empty_config(); filename=get_ml_filename(conf))

Writes the parameters and data points of a HamiltonianKernel object to `filename.dat`, with the settings of the ML model
(`ML_HEADER_TAGS`) in its header.

# Arguments
- `kernel::HamiltonianKernel`: The HamiltonianKernel object containing the parameters and data points to write to the file.
- `conf`: A configuration object (default: `get_empty_config()`) containing simulation parameters and settings.
- `filename`: The name of the file to which the data will be written (default: `get_ml_filename(conf)`).
"""
write_params(kernel::HamiltonianKernel, conf=get_empty_config(); filename=get_ml_filename(conf)) =
    write_ml_params_file(filename * ".dat", kernel.params, kernel.data_points, conf)

write_params(params_data_points_tuple::Tuple{Vector{Float64}, <:AbstractVector}, conf=get_empty_config(); filename=get_ml_filename(conf)) =
    write_ml_params_file(filename * ".dat", params_data_points_tuple..., conf)

"""
    write_datapoints(data_points, target_dir, conf=get_empty_config(); filename=get_ml_filename(conf))

Write the data points with zero parameters to `target_dir/filename.dat`.
"""
function write_datapoints(data_points::AbstractVector, target_dir::String, conf=get_empty_config(); filename=get_ml_filename(conf))
    write_ml_params_file(joinpath(target_dir, filename * ".dat"), zeros(length(data_points)), data_points, conf)
    println("Wrote datapoints to ", filename*".dat")
end

"""
    ML_HEADER_TAGS

The tags of the ML block that define an ML model, written to the header of its parameter file (`write_params`).
"""
const ML_HEADER_TAGS = ["rcut", "sim_params", "env_scale", "Z_scale", "overlap_scale", "strc_scale", "R_scale",
                        "apply_distortion", "apply_distance_distortion", "apply_distortion_scaling", "apply_orthogonality",
                        "key_dims"]

ml_setting(conf, key) = getfield(@__MODULE__, Symbol("get_ml_", key))(conf)

"""
    write_ml_params_file(filename, params, data_points, conf)

Write the ML parameter file `filename`: a header with the settings `ML_HEADER_TAGS` of `conf` (`begin <system>` ...
`end`), followed by one line per data point with its parameter and the descriptor entries.
"""
function write_ml_params_file(filename, params, data_points, conf)
    open(filename, "w") do file
        write_ml_header(file, conf)
        for n in eachindex(params)
            print(file, params[n])
            for data_point in data_points[n]
                print(file, " "); print(file, data_point)
            end
            print(file, "\n")
        end
    end
end

"""
    read_ml_header(filename) -> Dict{String, String}

The settings in the header (`begin` ... `end`) of the ML parameter file `filename` (with or without `.dat`). Headers
with `overlap_scale` but without `apply_distortion_scaling` were written by ML_features_GPU, whose descriptor is not
scaled: they get `apply_distortion_scaling = false` (main's headers have neither).
"""
function read_ml_header(filename)
    endswith(filename, ".dat") || (filename *= ".dat")
    header = Dict{String, String}()
    for line in eachline(filename)
        words = split(line)
        isempty(words) && continue
        words[1] == "begin" && continue
        words[1] == "end" && break
        occursin('=', line) || continue
        key, value = strip.(split(line, '=', limit=2))
        header[lowercase(key)] = value
    end
    haskey(header, "overlap_scale") && !haskey(header, "apply_distortion_scaling") && (header["apply_distortion_scaling"] = "false")
    return header
end

"""
    same_ml_setting(value, text; key="")

Whether the setting `value` (from the config) equals `text` (from the header of a parameter file); numbers are compared
with a relative tolerance of 1e-10. For `key_dims`, `0` stands for no keys.
"""
function same_ml_setting(value, text; key="")
    other = convert_value(text)
    if key == "key_dims"
        other = other == 0 ? Int64[] : other
    end
    value isa AbstractVector && !(other isa AbstractVector) && (other = [other])
    value isa AbstractVector && return length(value) == length(other) && all(same_ml_setting.(value, string.(other)))
    value isa Bool && return other isa Bool && value == other
    value isa Number && other isa Number && return isapprox(value, other, rtol=1e-10)
    return string(value) == string(other)
end

"""
    check_ml_settings(conf, filename)

Throw an error if a setting in the header of the ML parameter file `filename` (see `ML_HEADER_TAGS`) differs from the
value in `conf`, or if `rcut_pair_selection` or a pair cutoff `rcut_<A>_<B>` differs (`reference` and no pair cutoffs
for files without them; not taken from the file, as the structures are built before the ML model). Not checked in
hyperparameter optimizations (`HyperOpt` block), which vary the settings.
"""
function check_ml_settings(conf, filename)
    haskey(conf, "HyperOpt") && return nothing
    header = read_ml_header(filename)
    fitted = get(header, "rcut_pair_selection", "reference")
    fitted == get_rcut_pair_selection(conf) ||
        error("The ML model in $filename was fitted with rcut_pair_selection = $fitted; set it in the Options block.")
    # pair cutoffs rcut_<A>_<B> of the Options block, as seen by the ML descriptor (at most the ML rcut)
    ml_rcut = get_ml_rcut(conf)
    fitted_pairs = Dict(pair_rcut_elements(key) => parse(Float64, text) for (key, text) in header
                        if !isnothing(pair_rcut_elements(key)))
    conf_pairs = get_pair_rcuts(conf)
    for pair in sort(collect(union(keys(fitted_pairs), keys(conf_pairs))))
        fitted_value = min(get(fitted_pairs, pair, ml_rcut), ml_rcut)
        conf_value = min(get(conf_pairs, pair, ml_rcut), ml_rcut)
        isapprox(fitted_value, conf_value, rtol=1e-10) ||
            error("The ML model in $filename was fitted with the cutoff $fitted_value of the pair $(pair[1])-$(pair[2]), " *
                  "but it is $conf_value with the config file; set rcut_$(pair[1])_$(pair[2]) as in the fit.")
    end
    for (key, text) in header
        key = something(findfirst(k -> lowercase(k) == key, ML_HEADER_TAGS), 0)
        key == 0 && continue
        key = ML_HEADER_TAGS[key]
        value = ml_setting(conf, key)
        same_ml_setting(value, text, key=key) ||
            error("The ML model in $filename was fitted with $key = $text, but $key = $(value isa AbstractVector ? join(value, " ") : value) " *
                  "in the ML block. Remove $key from the ML block to use the value of the file.")
    end
    return nothing
end

"""
    apply_ml_settings!(conf)

Use a fitted ML model with the settings it was fitted with: the settings in the header of the ML parameter files
(`init_params` of the ML block if it is a file, and `filename` with `mode = expand`) that are not set in the ML block
are taken from the file; settings that are set and differ raise an error (`check_ml_settings`). Files written before
the header contained all settings of `ML_HEADER_TAGS` keep the defaults for the missing ones.
"""
function apply_ml_settings!(conf)
    get_load_model(conf) && return nothing
    files = String[]
    get_init_mode(get_ml_init_params(conf)) == :file && push!(files, get_ml_init_params(conf))
    get_ml_mode(conf) == "expand" && push!(files, get_ml_filename(conf))
    for file in files
        for (key, text) in read_ml_header(file)
            n = findfirst(k -> lowercase(k) == key, ML_HEADER_TAGS)
            isnothing(n) && continue
            conf(ML_HEADER_TAGS[n], "ML") == "default" && set_value!(conf, ML_HEADER_TAGS[n], "ML", text)
        end
        check_ml_settings(conf, endswith(file, ".dat") ? file : file * ".dat")
    end
    return nothing
end

"""
    read_ml_params(conf=get_empty_config(); filename=get_ml_filename(conf), zero_params=get_ml_zero_params(conf))
    read_ml_params(target_dir, conf=get_empty_config(); filename=get_ml_filename(conf))

Reads the parameters for a HamiltonianKernel model from a file (in `target_dir`) and returns the parameters and
associated data points. The settings in the header of the file are checked against `conf` (`check_ml_settings`).
The data points follow the header (`begin` ... `end`), so files with any number of header lines can be read. With
`zero_params`, the parameters are set to zero.
"""
function read_ml_params(conf=get_empty_config(); filename=get_ml_filename(conf), zero_params=get_ml_zero_params(conf))
    endswith(filename, ".dat") || (filename *= ".dat")
    check_ml_settings(conf, filename)
    lines = split_lines(open_and_read(filename))
    data_start = something(findfirst(line -> !isempty(line) && line[1] == "end", lines), 0) + 1
    params = Float64[]
    rows = Vector{Float64}[]
    for line in lines[data_start:end]
        if length(line) > 1
            parsed_line = parse.(Float64, line)
            push!(params, parsed_line[1])
            push!(rows, parsed_line[2:end])
        end
    end
    N = isempty(rows) ? 0 : length(rows[1])
    overlap_scale = get_ml_overlap_scale(conf)
    # Files of the 8-dimensional descriptor (without the overlap type) are the descriptor with overlap_scale = 0
    if N == ML_DESCRIPTOR_DIM - 1 && iszero(overlap_scale)
        rows = [vcat(0.0, row) for row in rows]
        N = ML_DESCRIPTOR_DIM
    end
    N == 0 || N == ML_DESCRIPTOR_DIM ||
        error("The data points in $filename have $N dimensions, but the ML descriptor has $ML_DESCRIPTOR_DIM (overlap type, " *
              "atomic numbers, distance, angles, environment)" *
              (N == ML_DESCRIPTOR_DIM - 1 ? ": files without the overlap type need overlap_scale = 0 in the ML block." :
                                            ": the file was written with another version of the descriptor."))
    if N > 0 && iszero(overlap_scale) && any(row -> !iszero(row[1]), rows)
        error("The data points in $filename have overlap types (first dimension), but overlap_scale = 0: set the overlap_scale " *
              "of the fit (e.g. overlap_scale = 1) in the ML block.")
    end
    data_points = [SVector{N, Float64}(row) for row in rows]
    return zero_params ? zeros(length(params)) : params, data_points
end

read_ml_params(target_dir::String, conf=get_empty_config(); filename=get_ml_filename(conf)) =
    read_ml_params(conf, filename=joinpath(target_dir, filename), zero_params=false)

"""
    init_ml_params!(data_points, conf=get_empty_config(); initas=get_ml_init_params(conf), filename=get_ml_filename(conf), mode=get_ml_mode(conf))

Initializes machine learning parameters based on a given initialization strategy and updates the `data_points`.

# Arguments
- `data_points`: The data points associated with the machine learning parameters.
- `conf`: A configuration object (default: `get_empty_config()`) containing simulation parameters and settings.
- `initas`: A string (default: `get_ml_init_params(conf)`) that specifies the initialization strategy. Possible values:
  - `zeros`, `ones`, `rand`: Initialize the parameters with zeros, ones or random values.
  - `file`: Initialize parameters (and data points) from a file `initas`
- `filename`: The file from which old parameters are loaded when `mode = "expand"`.
- `mode`: With `"expand"`, the parameters and data points of `filename` are put in front of the new ones.
"""
function init_ml_params!(data_points, conf=get_empty_config();
                            initas=get_ml_init_params(conf),
                            filename=get_ml_filename(conf),
                            mode=get_ml_mode(conf))
    Nparams = isnothing(data_points) ? 1 : length(data_points)
    init_mode = get_init_mode(initas)
    if init_mode == :zeros
        params = zeros(Nparams)
    elseif init_mode == :ones
        params = ones(Nparams)
    elseif init_mode == :rand
        params = rand(Nparams)
    else
        params, data_points = read_ml_params(conf, filename=initas)
    end
    if mode == "expand"
        params_old, data_points_old = read_ml_params(conf, filename=filename)
        params = vcat(params_old, params)
        data_points = vcat(data_points_old, data_points)
    end
    return params, data_points
end

"""
    set_params!(kernel::HamiltonianKernel, ws)

Set the parameters of a `HamiltonianKernel` instance.

# Arguments
- `kernel::HamiltonianKernel`: The kernel model whose parameters are to be updated.
- `ws`: The new parameter vector.

# Error Conditions
- Throws an error if the parameter vector `ws` is not of the correct size.

# Returns
- Updates the `Vs` field of the `kernel` in place if the consistency checks pass.
"""
function set_params!(kernel::HamiltonianKernel, params)
    throw_error = length(kernel.data_points) ≠ length(params)
    if throw_error
        error("Parameter vector is not of correct size ($(length(kernel.data_points)) ≠ $(length(params)))!")
    else
        kernel.params = params
    end
end

"""
    get_model_gradient(kernel::HamiltonianKernel, indices, reg, dL_dHr) -> Vector{Float64}

Computes the gradient of the model parameters for a given `HamiltonianKernel`.

# Arguments
- `kernel::HamiltonianKernel`: The Hamiltonian kernel for which the gradient is computed.
- `indices`: Indices specifying which structure descriptors to use.
- `reg`: Regularization term.
- `dL_dHr`: Gradient of the loss function with respect to the real-space Hamiltonian.

# Returns
- `dparams`: A vector containing the computed gradients of the model parameters.
"""
function get_model_gradient(kernel::HamiltonianKernel, indices, reg, dL_dHr; soc=false)
    dparams = zeros(length(kernel.params))
    if kernel.update
        # Collect the descriptors and the gradient w.r.t. their matrix elements once (instead of once per parameter)
        hins = eltype(eltype(first(kernel.structure_descriptors)))[]
        gs = Float64[]
        for (bi, index) in enumerate(indices)
            h_env = kernel.structure_descriptors[index]
            for R in eachindex(dL_dHr[bi])
                for (i, j, hin) in zip(findnz(h_env[R])...)
                    push!(hins, hin)
                    if !soc
                        push!(gs, real(dL_dHr[bi][R][i, j]))
                    else
                        push!(gs, real(dL_dHr[bi][R][2i-1, 2j-1] + dL_dHr[bi][R][2i, 2j]))
                    end
                end
            end
        end
        tforeach(eachindex(dparams)) do n
            acc = 0.0
            for t in eachindex(hins)
                acc += exp_sim(kernel.data_points[n], hins[t], σ=kernel.sim_params) * gs[t]
            end
            dparams[n] = acc
        end
        dparams_penal = backward(reg, kernel.params)
        return dparams .+ dparams_penal
    else 
        return dparams
    end
end
