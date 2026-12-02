"""
    is_universal_strc_file(file) -> Bool

Whether `file` is an HDF5 structure file with one group per system (universal mode), as opposed to an XDATCAR or an
HDF5 file with the datasets of a single trajectory (md mode).
"""
function is_universal_strc_file(file)
    (isfile(file) && occursin(".h5", file)) || return false
    return h5open(f -> !isempty(keys(f)) && all(key -> f[key] isa HDF5.Group, keys(f)), file, "r")
end

"""
    get_systems(conf) -> Vector{String}

Return the list of system names available for a given configuration `conf`.

# Arguments
- `conf`: A configuration object.

# Returns
- `Vector{String}`: A list of system names (HDF5 group names or a single system).
"""
function get_systems(conf; is_val = false)
    pc_weight = is_val ? get_pc_weight_val(conf) : get_pc_weight(conf)
    strc_file = is_val && get_xdatcar_val(conf) != "none" ? get_xdatcar_val(conf) : get_xdatcar(conf)
    filter_systems = get_systems_conf(conf)
    if get_train_mode(conf) != "pc" && is_universal_strc_file(strc_file)
        h5open(strc_file, "r") do file
            systems = keys(file)
            if pc_weight == 0
                systems = [sys for sys in systems if !endswith(sys, "PC")]
            end
            if length(filter_systems) > 0
                systems = [sys for sys in systems if sys in filter_systems]
            end
            return systems
        end
    else
        return [""]
    end
end

"""
    get_structures(conf=get_empty_config(); index_file="config_inds.dat", xdatcar=get_xdatcar(conf), sc_poscar=get_sc_poscar(conf))

Generates a list of `Structure` objects based on the configurations from an XDATCAR file (or an h5 file) and the initial POSCAR structure. 

# Arguments
- `conf`: A configuration object. By default, `get_empty_config()`.
- `index_file`: A string specifying the filename containing the configuration indices. If this file exists, the configuration indices are read from it. If not, they are sampled using `get_config_index_sample()`.
- `xdatcar`: The path to the XDATCAR file, containing configuration data for the system. 
- `sc_poscar`: The path to the POSCAR file, representing the initial supercell structure.

# Returns
- `strcs`: A vector of `Structure` objects. Each structure represents the ion positions and their displacements relative to the initial configuration.
"""
function get_structures(conf=get_empty_config();
                        Rs=zeros(3, 1), 
                        mode="pc",
                        system="",
                        config_indices=[1], 
                        poscar=get_poscar(conf), is_val = false)
    

    if lowercase(mode) == "md" || lowercase(mode) == "mixed" || lowercase(mode) == "universal"
        rs_0, atom_types, lattice, rs_all = read_structure_file(system, conf, mode=mode, is_val = is_val)
        lattice_0 = lattice isa AbstractMatrix ? lattice : lattice[:, :, 1]
        Rs = Rs == zeros(3, 1) ? get_translation_vectors(rs_0, lattice_0, rcut=get_rcut(conf)) : Rs
        
        config_indices_ = length(config_indices) < size(rs_all, 3) ? config_indices : collect(1:size(rs_all, 3)) 
        strcs = map(config_indices_) do index
            δrs_ion = similar(rs_0)
            lattice_i = lattice isa AbstractMatrix ? lattice : lattice[:, :, index]
            Ts = frac_to_cart(get_translation_vectors(1), lattice_i)

            # Check if an atom has crossed the cell border. Distortions are otherwise not correct.
            @views for iion in axes(rs_0, 2)
                Rmin = findmin([normdiff(rs_0[:, iion], rs_all[:, iion, index], Ts[:, R]) for R in axes(Ts, 2)])[2]
                δrs_ion[:, iion] = rs_0[:, iion] - apply_pbc(rs_all[:, iion, index], Ts[:, Rmin])
            end

            Structure(Rs, rs_0, δrs_ion, atom_types, lattice_i, conf, system=system)
        end

        if lowercase(mode) == "md" || lowercase(mode) == "universal"
            return strcs
        else
            return [Structure(conf), strcs...]
        end

    elseif lowercase(mode) == "pc" && length(config_indices) > 0
        pc_poscar = read_poscar(poscar)
        @unpack rs_atom, lattice = pc_poscar
        Rs = Rs == zeros(3, 1) ? get_translation_vectors(frac_to_cart(rs_atom, lattice), lattice, rcut=get_rcut(conf)) : Rs
        return [Structure(conf, Rs=Rs)]
    else
        return Structure[]
    end
end

"""
    read_structure_file(system, conf=get_empty_config(); mode="md", sc_poscar=get_sc_poscar(conf), xdatcar=get_xdatcar(conf))
        -> (rs_atom, atom_types, lattice, configs)

Read atomic structures and lattice information for a given system from POSCAR/XDATCAR
or HDF5 files, depending on the selected mode.

# Arguments
- `system::String`: Name of the system (material) to load, used when reading from an HDF5 file.
- `conf`: Configuration object containing simulation paths and metadata.
  Defaults to `get_empty_config()`.
- `mode::String` (keyword, default = `"md"`): Determines data source and type.
  - `"md"` → single dataset.
  - `"universal"` → read from system group in an HDF5 file.
- `sc_poscar`: Path to the POSCAR or supercell POSCAR file.
- `xdatcar`: Path to the XDATCAR or `.h5` file containing configurations.

# Returns
A tuple containing:
1. `rs_atom::Matrix{Float64}` — Cartesian positions of atoms in the reference structure.  
2. `atom_types::Vector{String}` — Atomic species labels.  
3. `lattice::Matrix{Float64}` — Lattice vectors (3×3 matrix).  
4. `configs::Array{Float64,3}` — Atomic positions for all configurations  
   (shape: `3 × N_atoms × N_configs`).
"""
function read_structure_file(system, conf=get_empty_config(); mode="md", sc_poscar=get_sc_poscar(conf), xdatcar=get_xdatcar(conf), is_val = false)
    xdatcar = get_xdatcar_val(conf) != "none" && is_val == true ?   get_xdatcar_val(conf) : xdatcar
    if mode == "md"
        sc_poscar = read_poscar(sc_poscar)
        @unpack rs_atom, atom_types, lattice = sc_poscar
        rs_atom = frac_to_cart(rs_atom, lattice)
        if occursin(".h5", xdatcar)
            pos_key = ""
            h5open(xdatcar, "r") do file
                pos_key = haskey(file, "configs") ? "configs" : "positions"
            end
            lattice, configs = (h5read(xdatcar, "lattice"), h5read(xdatcar, pos_key))
            for n in axes(configs, 3)
                lattice_n = lattice isa Matrix ? lattice : lattice[:, :, n]
                configs[:, :, n] .= frac_to_cart(configs[:, :, n], lattice_n)
            end
        else
            lattice, configs = read_xdatcar(xdatcar, frac=false)
        end
        return rs_atom, atom_types, lattice, configs
    elseif mode == "universal"
        h5open(xdatcar, "r") do file
            system_group = file[system]
            atom_types = read(system_group["atom_types"])
            if universal_strc_format(system_group, conf) == "configs"
                # Reference structure rs_atom and one lattice for all configurations
                configs = read(system_group["configs"])
                lattice = read(system_group["lattice"])
                lattice = ndims(lattice) == 3 ? lattice[:, :, 1] : lattice
                rs_atom = frac_to_cart(read(system_group["rs_atom"]), lattice)
                for n in axes(configs, 3)
                    configs[:, :, n] .= frac_to_cart(configs[:, :, n], lattice)
                end
                return rs_atom, atom_types, lattice, configs
            else
                # positions with one lattice per configuration (or one for all); the first configuration is the reference
                configs = read(system_group["positions"])
                lattice = read(system_group["lattice"])
                for n in axes(configs, 3)
                    lattice_n = ndims(lattice) == 3 ? lattice[:, :, n] : lattice
                    configs[:, :, n] .= frac_to_cart(configs[:, :, n], lattice_n)
                end
                return configs[:, :, 1], atom_types, lattice, configs
            end
        end
    end
end

"""
    universal_strc_format(group, conf=get_empty_config(); strc_format=get_strc_format(conf)) -> String

Layout of the system group `group` of an HDF5 structure file in universal mode (see the `strc_format` tag): `"configs"`
(datasets `configs`, `rs_atom` and one `lattice`) or `"positions"` (datasets `positions` and `lattice` per
configuration, the first configuration is the reference structure). With `strc_format = auto`, `"configs"` if the group
has `configs` and `rs_atom`, else `"positions"`.
"""
function universal_strc_format(group, conf=get_empty_config(); strc_format=get_strc_format(conf))
    format = lowercase(strc_format)
    has_configs = haskey(group, "configs") && haskey(group, "rs_atom")
    format == "auto" && return has_configs ? "configs" : "positions"
    format == "configs" && !has_configs &&
        error("strc_format = configs, but the group $(HDF5.name(group)) of the structure file has no datasets configs and rs_atom.")
    format == "positions" && !haskey(group, "positions") &&
        error("strc_format = positions, but the group $(HDF5.name(group)) of the structure file has no dataset positions.")
    return format
end

"""
    get_config_inds_for_systems(systems, comm; rank=0) -> (train_inds, val_inds)

Distribute and synchronize configuration indices for multiple systems across MPI
processes, returning training and validation index sets for each system.

# Arguments
- `systems::Vector{String}`: List of system names (e.g. materials or datasets).
- `comm`: MPI communicator used to synchronize configuration indices between ranks.
- `rank::Int` (keyword, default = `0`): Current MPI process rank.

# Returns
- `(train_config_inds, val_config_inds)`:
  Two dictionaries mapping each system name (`String`) to a vector of integer
  indices (`Vector{Int64}`) representing the selected configurations for training
  and validation, respectively.
"""
function get_config_inds_for_systems(
    systems,
    comm,
    conf=get_empty_config();
    rank=0,
    write_output=false,
    optimize=true,
    is_val = false
)

    train_config_inds = Dict{String, Vector{Int64}}()
    val_config_inds   = Dict{String, Vector{Int64}}()

    # -------------------------------------------------
    # Open input HDF5 file ONCE (collective if using comm)
    # -------------------------------------------------
    file = nothing
    if length(systems) > 1
        if is_val && get_xdatcar_val(conf) != "none"
            file = h5open(get_xdatcar_val(conf), "r", comm)
        else
            file = h5open(get_xdatcar(conf), "r", comm)
        end
    end

    for system in systems

        Nconf     = get_Nconf(conf)
        Nconf_max = get_Nconf_max(conf)

        if file !== nothing
            # All ranks execute this collectively
            which_key = universal_strc_format(file[system], conf) == "configs" ? "configs" : "positions"
            Nconf_total = size(file[system][which_key], 3)

            if Nconf_total < Nconf
                Nconf = Nconf_total
            end
            if Nconf_total < Nconf_max
                Nconf_max = Nconf_total
            end
        end

        system_train_inds, system_val_inds = if is_val
            # Separate validation set (val_ratio = 0): only validation indices, read from val_config_inds
            Int64[], get_val_config_index_sample(system, conf; Nconf=Nconf, Nconf_max=Nconf_max)
        elseif !optimize && get_filter_config_inds(conf) && !endswith(system, "_PC")
            get_filtered_config_index_sample(system, conf; Nconf=Nconf, Nconf_max=Nconf_max, rank=rank), Int64[]
        else
            get_config_index_sample(system, conf; Nconf=Nconf, Nconf_max=Nconf_max)
        end

        # -------------------------------------------------
        # Only rank 0 writes output (serial HDF5)
        # -------------------------------------------------
        if rank == 0 && write_output
            h5open("hamster_out.h5", "cw") do outfile
                g = system == "" ?
                    outfile :
                    (haskey(outfile, system) ?
                        outfile[system] :
                        create_group(outfile, system))

                if optimize
                    if is_val
                        write(g, "val_config_inds", system_val_inds)
                    else
                        write(g, "train_config_inds", system_train_inds)
                        if get_val_ratio(conf) > 0
                            write(g, "val_config_inds", system_val_inds)
                        end
                    end
                else
                    write(g, "config_inds", system_train_inds)
                end
            end
        end

        # -------------------------------------------------
        # Broadcast to all ranks
        # -------------------------------------------------
        MPI.Bcast!(system_train_inds, comm, root=0)
        MPI.Bcast!(system_val_inds,   comm, root=0)
        MPI.Barrier(comm)

        train_config_inds[system] = system_train_inds
        val_config_inds[system]   = system_val_inds
    end

    # -------------------------------------------------
    # Close input file collectively
    # -------------------------------------------------
    if file !== nothing
        close(file)
    end

    return train_config_inds, val_config_inds
end


"""
    read_config_inds(system, inds_conf, key; missing_ok=false) -> Vector{Int64}

Reads configuration indices for `system` as specified by the `config_inds`/`val_config_inds` tag value `inds_conf`.

# Arguments
- `system`: Name of the system, used as the HDF5 group name.
- `inds_conf`: A vector of indices, a `.dat` file, a `.h5` file, or `"none"`.
- `key`: Dataset name inside the system group of the `.h5` file (e.g., `"train_config_inds"`); without such a dataset
  in the group of the system, the dataset `key` in the root of the file is used for all systems.
- `missing_ok`: If `true`, a missing dataset in the `.h5` file yields an empty vector instead of an error.

# Returns
- `Vector{Int64}`: The configuration indices (empty if none are given).
"""
function read_config_inds(system, inds_conf, key; missing_ok=false)::Vector{Int64}
    if inds_conf isa Vector{Int64}
        return copy(inds_conf)
    elseif inds_conf isa String && occursin(".dat", inds_conf)
        return vec(read_from_file(inds_conf, type=Int64))
    elseif inds_conf isa String && occursin(".h5", inds_conf)
        # Per system (<system>/<key>), or one set of indices for all systems (<key>, the layout of Hamster ≤ 0.7)
        dataset = h5open(inds_conf, "r") do file
            system ≠ "" && haskey(file, "$system/$key") && return "$system/$key"
            haskey(file, key) && return key
            return nothing
        end
        if isnothing(dataset)
            missing_ok && return Int64[]
            error("$inds_conf has no configuration indices $(system == "" ? key : "$system/$key").")
        end
        return vec(h5read(inds_conf, dataset))
    end
    return Int64[]
end

"""
    get_filtered_config_index_sample(system, conf=get_empty_config(); Nconf=get_Nconf(conf), Nconf_min=get_Nconf_min(conf), Nconf_max=get_Nconf_max(conf), rank=0)

Randomly selects configuration indices from `Nconf_min:Nconf_max` that are neither training (`config_inds`) nor validation (`val_config_inds`) indices.
Used for standard calculations with `filter_config_inds = true`. If fewer than `Nconf` indices remain, all remaining indices are returned.

# Returns
- `Vector{Int64}`: The sampled configuration indices.
"""
function get_filtered_config_index_sample(system, conf=get_empty_config();
                                Nconf=get_Nconf(conf),
                                Nconf_min=get_Nconf_min(conf),
                                Nconf_max=get_Nconf_max(conf),
                                inds_conf=get_config_inds(conf),
                                val_inds_conf=get_val_config_inds(conf),
                                rank=0)::Vector{Int64}
    excluded_inds = union(read_config_inds(system, inds_conf, "train_config_inds", missing_ok=true),
                          read_config_inds(system, val_inds_conf, "val_config_inds", missing_ok=true))
    remaining_indices = setdiff(Nconf_min:Nconf_max, excluded_inds)
    Nsample = min(Nconf, length(remaining_indices))
    if Nsample < Nconf && rank == 0
        @warn "System $system: only $Nsample configurations remain after filtering out training and validation indices (Nconf = $Nconf)."
    end
    return sample(remaining_indices, Nsample, replace=false, ordered=true)
end

"""
    get_config_index_sample(conf=get_empty_config(); Nconf=get_Nconf(conf), Nconf_min=get_Nconf_min(conf), Nconf_max=get_Nconf_max(conf), val_ratio=get_val_ratio(conf))

Randomly selects training and validation configuration indices from a given range of configurations.

# Arguments
- `conf`: (Optional) A configuration object from which all other parameters may be derived. Defaults to an empty configuration.
- `Nconf`: (Optional) The number of configurations to sample for training. Derived from `conf` if not specified.
- `Nconf_min`: (Optional) The minimum configuration index. Derived from `conf` if not specified.
- `Nconf_max`: (Optional) The maximum configuration index. Derived from `conf` if not specified.
- `validate`: (Optional) Boolean flag indicating whether validation should be performed. Derived from `conf` if not specified.
- `val_ratio`: (Optional) Ratio of validation configurations to training configurations. Used only if `train_mode == val_mode`.
- `train_mode`: (Optional) Mode identifier for training configurations. Derived from `conf`.
- `val_mode`: (Optional) Mode identifier for validation configurations. Derived from `conf`.

# Returns
- `train_config_inds`: A vector of indices for training configurations.
- `val_config_inds`: A vector of indices for validation configurations.
"""
function get_config_index_sample(system, conf=get_empty_config(); 
                                Nconf=get_Nconf(conf), 
                                Nconf_min=get_Nconf_min(conf), 
                                Nconf_max=get_Nconf_max(conf),
                                validate=get_validate(conf), 
                                val_ratio=get_val_ratio(conf), 
                                train_mode=get_train_mode(conf), 
                                val_mode = get_val_mode(conf), 
                                inds_conf=get_config_inds(conf), 
                                val_inds_conf=get_val_config_inds(conf),
                                pc_weight_val = get_pc_weight_val(conf),
                                pc_weight = get_pc_weight(conf)) :: Tuple{Vector{Int64}, Vector{Int64}}
    # Training config inds
    train_config_inds = read_config_inds(system, inds_conf, "train_config_inds")

    if (lowercase(train_mode) ∈ ["md", "universal"] || lowercase(train_mode) == lowercase(val_mode)) && length(train_config_inds) < Nconf && endswith(system, "_PC") == false
        remaining_indices = setdiff(Nconf_min:Nconf_max, train_config_inds)
        Ntrain = min(Nconf - length(train_config_inds), length(remaining_indices))
        append!(train_config_inds, sample(remaining_indices, Ntrain, replace=false, ordered=true))
    elseif length(train_config_inds) == 0
        push!(train_config_inds, 1)
    end

    # Validation config inds (a parameter file of a previous run may have none for a system, e.g. a _PC system with pc_weight_val = 0)
    val_config_inds = read_config_inds(system, val_inds_conf, "val_config_inds", missing_ok=true)

    if length(val_config_inds) < Nconf && (lowercase(val_mode) ∈ ["md", "universal"])  && endswith(system, "_PC") == false
        Nval = train_mode == val_mode ? round(Int64, max(Nconf, 1) * val_ratio) : Nconf
        Nval = max(Nval - length(val_config_inds), 0)
        remaining_indices = lowercase(train_mode) == "pc" ? (Nconf_min:Nconf_max) : setdiff(Nconf_min:Nconf_max, train_config_inds)
        remaining_indices = setdiff(remaining_indices, val_config_inds)
        if length(remaining_indices) ≥ Nval
            append!(val_config_inds, sample(remaining_indices, Nval, replace=false, ordered=true))
        end
    end
    
    if Nconf == 1 && validate && lowercase(val_mode) == "pc"
        val_config_inds = [1] # only one config, e.g., pc
    elseif !validate
        val_config_inds = Int64[]
    end

    if endswith(system, "_PC")
        if pc_weight != 0
            train_config_inds = [1]
        else
            train_config_inds = []
        end
        if validate && pc_weight_val != 0
            val_config_inds = [1]
        else
            val_config_inds = []
        end
    elseif pc_weight > 100000
        train_config_inds = []
        if validate && pc_weight_val > 100000
            val_config_inds = []
        end
    end

    return train_config_inds, val_config_inds
end

"""
    get_val_config_index_sample(system, conf=get_empty_config(); Nconf=get_Nconf(conf), Nconf_min=get_Nconf_min(conf), Nconf_max=get_Nconf_max(conf), validate=get_validate(conf), train_mode=get_train_mode(conf), val_mode=get_val_mode(conf), val_inds_conf=get_val_config_inds(conf), pc_weight_val=get_pc_weight_val(conf))

Selects validation configuration indices for `system` when the validation set is sampled independently of the training set
(`val_ratio = 0`, e.g., validation structures from `xdatcar_val` and eigenvalues from `val_data`).

Indices are read from `val_config_inds` (from `.h5` files: `<system>/val_config_inds`; a missing dataset or group yields no indices).
In MD/universal mode, they are topped up to `Nconf` by random sampling from `Nconf_min:Nconf_max`. Training indices are not used.
`_PC` systems get `[1]` if `pc_weight_val ≠ 0`.

# Returns
- `Vector{Int64}`: The validation configuration indices.
"""
function get_val_config_index_sample(system, conf=get_empty_config();
                                Nconf=get_Nconf(conf),
                                Nconf_min=get_Nconf_min(conf),
                                Nconf_max=get_Nconf_max(conf),
                                validate=get_validate(conf),
                                train_mode=get_train_mode(conf),
                                val_mode=get_val_mode(conf),
                                val_inds_conf=get_val_config_inds(conf),
                                pc_weight_val=get_pc_weight_val(conf))::Vector{Int64}
    if !validate
        return Int64[]
    elseif endswith(system, "_PC")
        return pc_weight_val != 0 ? [1] : Int64[]
    elseif pc_weight_val > 100000
        return Int64[]
    end

    val_config_inds = read_config_inds(system, val_inds_conf, "val_config_inds", missing_ok=true)

    if (lowercase(val_mode) ∈ ["md", "universal"] || lowercase(val_mode) == lowercase(train_mode)) && length(val_config_inds) < Nconf
        remaining_indices = setdiff(Nconf_min:Nconf_max, val_config_inds)
        Nval = min(Nconf - length(val_config_inds), length(remaining_indices))
        append!(val_config_inds, sample(remaining_indices, Nval, replace=false, ordered=true))
    elseif isempty(val_config_inds)
        push!(val_config_inds, 1)
    end

    return val_config_inds
end

"""
    split_indices_into_chunks(indices, nchunks; rank=0)

Splits a collection of indices into `nchunks` approximately equal-sized chunks and returns the chunk corresponding to the specified `rank`.

# Arguments
- `indices::AbstractVector`: The collection of indices to be split.
- `nchunks::Int`: The number of chunks to divide the indices into.
- `rank::Int=0`: The rank (0-based) specifying which chunk to return. Defaults to `0`.

# Returns
- `AbstractVector`: The chunk of indices corresponding to the specified `rank`. If the `rank` exceeds the number of chunks, an empty array of type `Int64[]` is returned.
"""
function split_indices_into_chunks(indices::AbstractVector{T}, nchunks; rank=0) where {T}
    chunk_indices = collect(chunks(indices, n=nchunks))
    if length(chunk_indices) ≥ rank + 1
       return chunk_indices[rank+1]
    else
       return T[]
    end
 end

"""
    split_indices_into_chunks(indices::AbstractDict, nchunks, costs=Dict{String, Float64}(); rank=0) -> OrderedDict

Distributes the configurations `indices` (system => config indices) over `nchunks` ranks and returns those of `rank`.
The configurations are assigned greedily, largest first (longest-processing-time scheduling): sorted by the cost of
their system (descending), each goes to the rank with the lowest total cost so far (ties: fewer configurations, then
lower rank). This balances the memory and the time per step across ranks much better than equal numbers of
configurations when the systems differ in size. Systems missing in `costs` cost 1, so without costs the configurations
are spread evenly (the counts differ by at most one). The result is the same on every rank.
"""
function split_indices_into_chunks(indices::AbstractDict{String, <:AbstractVector{T}}, nchunks, costs=Dict{String, Float64}(); rank=0) where {T}
    cost(sys) = Float64(get(costs, sys, 1.0))
    all_pairs = sort!([(sys, i) for (sys, idxs) in indices for i in idxs], by = ((sys, i),) -> (-cost(sys), sys, i))
    loads = zeros(Float64, nchunks)
    counts = zeros(Int64, nchunks)
    local_inds = OrderedDict{String, Vector{T}}()
    for (sys, i) in all_pairs
        r = argmin(k -> (loads[k], counts[k], k), 1:nchunks)
        loads[r] += cost(sys)
        counts[r] += 1
        r - 1 == rank && push!(get!(local_inds, sys, T[]), i)
    end
    return local_inds
end

"""
    estimate_structure_cost(rs_ion, atom_types, lattice, conf=get_empty_config(); rcut=get_rcut(conf)) -> Float64

Estimated number of real-space Hamiltonian matrix elements of a structure (Cartesian positions `rs_ion`): the sum of
`norb(i) * norb(j)` over all atom pairs `(i, j, R)` within `rcut`. The memory of the similarity matrices and the time
per step grow with this number, so it is used to balance the structures across ranks.
"""
function estimate_structure_cost(rs_ion, atom_types, lattice, conf=get_empty_config(); rcut=get_rcut(conf))
    norb = Dict(t => length(get_orbitals(conf, number_to_element(t))) for t in unique(atom_types))
    Ts = frac_to_cart(get_translation_vectors(rs_ion, lattice, rcut=rcut), lattice)
    cost = 0
    for (i, j, R) in iterate_nn_grid_points(PointGrid(rs_ion, Ts, grid_size=rcut))
        if normdiff(rs_ion[:, i], rs_ion[:, j], Ts[:, R]) ≤ rcut
            cost += norb[atom_types[i]] * norb[atom_types[j]]
        end
    end
    return Float64(cost)
end

"""
    get_system_costs(systems, conf=get_empty_config(); mode=get_train_mode(conf), is_val=false) -> Dict{String, Float64}

The `estimate_structure_cost` of the reference structure of every system, used by `split_indices_into_chunks`.
Only computed in `universal` mode (several systems in one file); otherwise empty (all configurations cost the same).
"""
function get_system_costs(systems, conf=get_empty_config(); mode=get_train_mode(conf), is_val=false)
    costs = Dict{String, Float64}()
    lowercase(mode) == "universal" || return costs
    for system in systems
        rs_0, atom_types, lattice, _ = read_structure_file(system, conf, mode="universal", is_val=is_val)
        lattice_0 = ndims(lattice) == 3 ? lattice[:, :, 1] : lattice     # strc_format = positions: one lattice per configuration
        costs[system] = max(estimate_structure_cost(rs_0, atom_types, lattice_0, conf), 1.0)
    end
    return costs
end

"""
    get_number_of_bands_per_structure(bases, indices; soc=false) -> Dict{String, Int}

Compute the number of electronic bands per system, given a list of
Basis and a mapping from systems to configuration indices.

# Arguments
- `bases`: A vector of bases.
- `indices`: A `Dict{String, Vector{Int}}` containing atomic configuration indices.
- `soc` (keyword, default = `false`): If `true`, doubles the band count per to account for SOC.

# Returns
- `Dict{String, Int}`: A dictionary mapping each system name to its number of bands.
"""
function get_number_of_bands_per_structure(bases, indices; soc=false)
    Nε_all = Dict{String, Int64}()
    i = 0
    for (system, index_list) in indices
        Nε_system = Int64[]
        for index in index_list
            i += 1
            Nε = soc ? 2*length(bases[i]) : length(bases[i])
            push!(Nε_system, Nε)
        end
        @assert length(unique(Nε_system)) == 1
        Nε_all[system] = Nε_system[1]
    end
    return Nε_all
end

"""
    read_system_band_index(path, system, key) -> Int64

The band index `key` (`N_VBM` or `N_core_min`) of `system` in the HDF5 eigenvalue file `path` (dataset `<system>/<key>`,
or `<key>` without system); 0 if the file is not an HDF5 file or has no such dataset (e.g. data from an EIGENVAL file).
"""
function read_system_band_index(path, system, key)
    (occursin(".h5", path) && isfile(path)) || return 0
    dataset = system == "" ? key : "$system/$key"
    return h5open(path, "r") do file
        haskey(file, dataset) ? Int64(read(file[dataset])) : 0
    end
end

"""
    get_VBM_per_structure(indices; path="eigenval.h5", soc=false) -> Dict{String, Int64}

The index of the valence band maximum among the fitted bands of every system of `indices` (system => configuration
indices), from the dataset `<system>/N_VBM` of the eigenvalue file `path` (already counted with spin for SOC). 0 if the
data has no `N_VBM` (the band edges are then unknown, see `Losses`).
"""
function get_VBM_per_structure(indices; path = "eigenval.h5", soc=false)
    return Dict{String, Int64}(system => read_system_band_index(path, system, "N_VBM") for system in keys(indices))
end

"""
    get_core_band_min_per_structure(indices; path="eigenval.h5", soc=false) -> Dict{String, Int64}

The number of core bands among the fitted bands of every system (dataset `<system>/N_core_min` of the eigenvalue file
`path`, already counted with spin for SOC; 0 if there is none).
"""
function get_core_band_min_per_structure(indices; path = "eigenval.h5", soc=false)
    return Dict{String, Int64}(system => read_system_band_index(path, system, "N_core_min") for system in keys(indices))
end

function get_weight_per_structure(indices; pc_weight = 1)
    N_weight_all = Dict{String, Float64}()
    for (system, index_list) in indices
        N_weight = last(system, 2) == "PC" ? pc_weight : 1
        N_weight_all[system] = N_weight
    end
    return N_weight_all
end

"""
    get_system_and_config_index(index, local_inds)

Map a global index to a specific system and configuration index.

# Arguments
- `index::Int`: The global configuration index to look up.
- `local_inds::Dict{<:Any, Vector{<:Int}}`: A dictionary mapping system names to lists of local configuration indices.

# Returns
- `(system, config_index)`: A tuple where `system` is the key corresponding to the system, and `config_index` is the local index within that system.
"""
function get_system_and_config_index(index, local_inds)
    running_ind = 0
    for (system, indices) in local_inds, config_index in indices
        running_ind += 1
        if running_ind == index
            return system, config_index
        end
    end
end