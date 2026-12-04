"""
    get_tb_descriptor(model, strc, conf)

Calculate the TB descriptor for a given a TB `model`, a structure `strc` and a TBConfig file `conf`. The pairs are
selected as in the geometry tensor (see [`pair_in_cutoff`](@ref)), with the pair cutoffs `rcut_<A>_<B>` at most the
ML `rcut`.
"""
function get_tb_descriptor(h, V, strc::Structure, basis, conf::Config; rcut=get_ml_rcut(conf), rcut_tol=get_rcut_tol(conf),
                           apply_distortion=get_ml_apply_distortion(conf), env_scale=get_ml_env_scale(conf),
                           apply_distance_distortion=get_ml_apply_distance_distortion(conf), strc_scale=get_ml_strc_scale(conf),
                           overlap_scale=get_ml_overlap_scale(conf), apply_orthogonality=get_ml_apply_orthogonality(conf),
                           rcut_pair_selection=get_rcut_pair_selection(conf),
                           apply_distortion_scaling=get_ml_apply_distortion_scaling(conf))
    if rcut_pair_selection == "frame" && get_ml_model(conf) && !apply_distortion
        error("rcut_pair_selection = frame requires apply_distortion = true in the ML block.")
    end
    D = ML_DESCRIPTOR_DIM
    Nε = length(basis); Norb_per_ion = size(basis); NR = size(strc.Rs, 2)

    env = get_environmental_descriptor(h, V, strc, basis, conf)

    rs_ion = get_ion_positions(strc.ions)
    Ts = frac_to_cart(strc.Rs, strc.lattice)
    TRs = [Ts[:, R] for R in 1:NR]
    R0 = findR0(strc.Rs)
    rcuts = get_rcut_matrix(conf; rcut=rcut)                  # pair cutoffs rcut_<A>_<B>, at most the ML rcut

    offset = cumsum(vcat(0, Norb_per_ion[1:end-1]))          # basis index of the orbitals of an ion: offset + iorb
    l_map = [basis.orbitals[iion][iorb].type.l for iion in 1:length(Norb_per_ion) for iorb in 1:Norb_per_ion[iion]]
    types = [ion.type for ion in strc.ions]
    # Scaling of main (apply_distortion_scaling): distances and angles with a distortion tag, the environment always
    scale_strc = apply_distortion_scaling && (apply_distortion || apply_distance_distortion)
    env_factor = apply_distortion_scaling ? env_scale : 1.0

    # As main: the pairs are visited grid cell by grid cell (neighbor cells and periodic images are unique, so every pair
    # is visited once); the cells are distributed over tasks, each collecting its own matrix entries.
    cells = collect(strc.point_grid.dict0)
    parts = tmap(chunks(cells, n=4 * Threads.nthreads())) do chunk
        is = [Int64[] for _ in 1:NR]; js = [Int64[] for _ in 1:NR]; vals = [SVector{D, Float64}[] for _ in 1:NR]
        for (grid_point, inds) in chunk, nn_grid_point in nn_grid_points(grid_point, strc.point_grid.dictR),
            (jion, R) in strc.point_grid.dictR[nn_grid_point], iion in inds
            (Norb_per_ion[iion] == 0 || Norb_per_ion[jion] == 0) && continue
            ri = rs_ion[iion]
            rj = apply_pbc(rs_ion[jion], TRs[R])
            Δr = normdiff(ri, rj)
            Δr_dist = Δr
            # Displaced positions: for the distance with either tag, for the angles only with apply_distortion
            if apply_distortion || apply_distance_distortion
                ri_d = ri - strc.ions[iion].dist
                rj_d = rj - strc.ions[jion].dist
                Δr_dist = normdiff(ri_d, rj_d)
                if apply_distortion
                    ri, rj = ri_d, rj_d
                end
            end
            rcut_pair = rcuts[types[iion], types[jion]]
            if iszero(rcut_pair)
                iszero(Δr) || continue
            elseif rcut_pair_selection == "frame"
                Δr_dist < rcut_pair + max(rcut_tol, 0.0) || continue
            else
                (Δr ≤ rcut_pair && fcut(Δr_dist, rcut_pair + rcut_tol) > 0) || continue
            end
            Δr_in = (apply_distance_distortion || apply_distortion) ? Δr_dist : Δr
            scale_strc && (Δr_in = Δr_in / rcut * strc_scale)
            itype = types[iion]; jtype = types[jion]
            # Bond directions (see get_angular_descriptors)
            Δr_ang = apply_distortion ? Δr_dist : Δr
            Δrij = Δr_ang > 0 ? normalize(rj - ri) : nothing
            Δrji = Δr_ang > 0 ? normalize(ri - rj) : nothing
            # On-site only within the home cell: a hopping to a periodic image of the same atom (small cells) is a neighbor
            same_ion = iion == jion && R == R0
            for iorb in 1:Norb_per_ion[iion], jorb in 1:Norb_per_ion[jion]
                i = offset[iion] + iorb
                j = offset[jion] + jorb
                l_i = l_map[i]; l_j = l_map[j]
                decide_orthogonal(Δr, i, j, l_i, l_j; apply_orthogonality=apply_orthogonality) && continue
                orb_i = basis.orbitals[iion][iorb]; orb_j = basis.orbitals[jion][jorb]
                iaxis = get_sym_axis(orb_i)
                jaxis = get_sym_axis(orb_j)
                φ = l_i == 2 || l_j == 2 ? 0.0 : calc_angle(iaxis, jaxis)
                θ1 = orbital_angle(orb_i, iaxis, Δrij)
                θ2 = orbital_angle(orb_j, jaxis, Δrji)

                orbswap = decide_orbswap(itype, jtype, l_i, env[i], l_j, env[j])
                angleswap = (θ1 > θ2 && itype == jtype) || (orbswap && itype ≠ jtype)
                Z1, Z2 = orbswap ? (jtype, itype) : (itype, jtype)
                θ1, θ2 = angleswap ? (θ2, θ1) : (θ1, θ2)
                if scale_strc
                    φ = φ / 2π * strc_scale
                    θ1 = θ1 / 2π * strc_scale
                    θ2 = θ2 / 2π * strc_scale
                end
                # Overlap type of the orbital pair (on-site pairs have their own types), scaled by overlap_scale
                # (0: no overlap type, all orbital pairs share the data points)
                overlap_id = orbital_pairs_to_id[canonical_pair(lm_to_orbital_category[(orb_i.type.l, orb_i.type.m)],
                                                                lm_to_orbital_category[(orb_j.type.l, orb_j.type.m)])]
                same_ion && (overlap_id += length(orbital_pairs) + 1)
                ii, jj = orbswap ? (j, i) : (i, j)
                push!(is[R], i); push!(js[R], j)
                push!(vals[R], SVector{D, Float64}(overlap_id * overlap_scale, Z1, Z2, Δr_in, φ, θ1, θ2,
                                                   env[ii] * env_factor, env[jj] * env_factor))
            end
        end
        (is, js, vals)
    end
    return SparseMatrixCSC{SVector{D, Float64}, Int64}[sparse(reduce(vcat, [p[1][R] for p in parts]), reduce(vcat, [p[2][R] for p in parts]),
                                                              reduce(vcat, [p[3][R] for p in parts]), Nε, Nε) for R in 1:NR]
end


"""
    decide_orthogonal(Δr, i, j, l_i, l_j; apply_orthogonality=false) -> Bool

Determine whether two atomic orbitals should be treated as orthogonal.

# Arguments
- `Δr::Real` : Distance between the centers of the two orbitals.  
- `i::Int` : Index of the first orbital.  
- `j::Int` : Index of the second orbital.  
- `l_i::Int` : Angular momentum quantum number (or orbital type) of the first orbital.  
- `l_j::Int` : Angular momentum quantum number (or orbital type) of the second orbital.  
- `apply_orthogonality::Bool` (keyword, default=false) : Whether to enforce atomic orthogonality rules.

# Returns
- `Bool` : `true` if the orbitals are considered orthogonal, `false` otherwise.
"""
function decide_orthogonal(Δr, i, j, l_i, l_j; apply_orthogonality=false)
    !apply_orthogonality && return false
    Δr != 0 && return false
    (l_i < 0 || l_j < 0) && return false
    return i != j
end

"""
    reshape_structure_descriptors(descriptors) -> Matrix{Float64}

Reshapes a nested structure of sparse descriptors into a dense matrix (to be used as input for kmeans).

# Arguments
- `descriptors`: A nested collection of sparse matrices representing structure descriptors.

# Returns
- A matrix (`Matrix{Float64}`) where each column corresponds to a flattened descriptor.
"""
function reshape_structure_descriptors(descriptors)
    out = hcat([Vector(descriptor) for n in eachindex(descriptors) for R in eachindex(descriptors[n]) for (i, j, descriptor) in zip(findnz(descriptors[n][R])...)]...)
    return out
end

"""
    reshape_structure_descriptors(descriptors, counts, weight_factor) -> Matrix{Float32}

The descriptors as in `reshape_structure_descriptors(descriptors)` (`Float32`), with the weight N_strc^weight_factor of
every descriptor (N_strc descriptors in its structure, counted in `counts`) in the last row (`sample_strat = split`).
"""
function reshape_structure_descriptors(descriptors, counts, weight_factor)
    out = hcat([begin 
                    counts[n] += 1
                    Vector(descriptor) 
                end 
                for n in eachindex(descriptors) 
                for R in eachindex(descriptors[n]) 
                for (i, j, descriptor) 
                in zip(findnz(descriptors[n][R])...)]...)
    w = get_descriptor_weights(counts, weight_factor)
    return Float32.(vcat(out, w'))
end

function build_submatrices(
    X::AbstractMatrix,
    conf;
    Z_scale=get_ml_Z_scale(conf),
    overlap_scale=get_ml_overlap_scale(conf),
    key_dims =get_ml_key_dims(conf)
)
    d, n = size(X)
    nkeys = max(length(key_dims), 1)
    KeyT = NTuple{nkeys,Int}
    

    keyfun = if isempty(key_dims)
        p -> (0,)
    else
        p -> ntuple(j -> round(Int, p[key_dims[j]]), nkeys)
    end
    # Pass 1: count rows per (k1,k2)
    nthreads_total = Threads.maxthreadid() 
    local_counts = [Dict{KeyT,Int}() for _ in 1:nthreads_total]

    Threads.@threads for i in 1:n
        tid = Threads.threadid()
        key = keyfun(X[:, i])
        local_counts[tid][key] = get(local_counts[tid], key, 0) + 1
    end

    # Merge counts
    counts = Dict{KeyT,Int}()

    for lc in local_counts
        for (key, c) in lc
            counts[key] = get(counts, key, 0) + c
        end
    end

    # Preallocate submatrices
    submatrices = Dict{KeyT,Matrix{eltype(X)}}()

    for (key, c) in counts
        submatrices[key] = Matrix{eltype(X)}(undef, d, c)
    end

    # Pass 2: fill matrices
    cursors = Dict(key => Threads.Atomic{Int}(1) for key in keys(counts))

    Threads.@threads for i in 1:n
        key = keyfun(X[:, i])

        col = Threads.atomic_add!(cursors[key], 1)
        submatrices[key][:, col] = X[:, i]
    end

    return submatrices
end

"""
    decide_orbswap(itype, jtype, l_i, m_i, l_j, m_j) -> Bool

Determines whether two orbitals should be swapped to enforce a consistent ordering, based on their associated ion types and quantum numbers.
The ordering is determined by:

1. Comparing element types using a periodic table-based numerical ordering (`element_to_number`).
2. If element types are the same, comparing orbital angular momentum quantum numbers (`l_i`, `l_j`).
3. If `l` values are equal, comparing magnetic quantum numbers (`m_i`, `m_j`).

This helps maintain consistent descriptor or feature vector construction in systems involving atomic orbitals.

# Arguments
- `itype`: Symbol or string representing the first ion type (e.g., `:H`, `"O"`).
- `jtype`: Symbol or string representing the second ion type.
- `l_i`: Orbital angular momentum quantum number of the first orbital.
- `m_i`: Magnetic quantum number of the first orbital.
- `l_j`: Orbital angular momentum quantum number of the second orbital.
- `m_j`: Magnetic quantum number of the second orbital.

# Returns
- `true` if the orbitals should be swapped to maintain ordering; `false` otherwise.
"""
decide_orbswap(itype, jtype, l_i, env_i, l_j, env_j) = (itype == jtype && l_i > l_j) || (itype == jtype && l_i == l_j && env_i > env_j) || (itype > jtype)

"""
    get_angular_descriptors(itype, jtype, ri, rj, iaxis, jaxis, orbswap)

Computes angular descriptors based on the relative positions and orbital orientations of two atoms.

# Arguments
- `itype, jtype`: Atomic types of the two atoms.
- `ri, rj`: Position vectors of the two atoms.
- `iaxis, jaxis`: Axes defining the local orbital orientation for each atom.

# Returns
- `φ::Float64`: The angle between the two orbital axes.
- `θs::Vector{Float64}`: A sorted or conditionally reversed list of angles between each axis and the bond direction.

# Behavior
- Computes the normalized bond direction `Δrij` and `Δrji` depending on the distance between the atoms.
- Determines the angle `φ` between the two orbital axes.
- Computes `θs`, the angles between each axis (`iaxis`, `jaxis`) and the respective bond directions.
- Ensures consistent ordering of `θs` based on atomic types and orbital swapping rules.
"""
function get_angular_descriptors(ri, rj, iaxis, jaxis)
    Δr = normdiff(ri, rj)
    Δrij = Δr > 0 ? normalize(rj - ri) : normalize(iaxis)
    Δrji = Δr > 0 ? normalize(ri - rj) : normalize(jaxis)
    φ = calc_angle(iaxis, jaxis)
    θs = Float64[calc_angle(iaxis, Δrij), calc_angle(jaxis, Δrji)]
    return φ, θs
end

"""
    get_angular_descriptors(ri, rj, orb_i::Orbital, orb_j::Orbital)

Angular descriptors of two orbitals, using their symmetry axes (see `get_sym_axis`). d orbitals have no single axis,
so `φ = 0` if either orbital is a d orbital and the angles to the bond are given by `orbital_angle`.
"""
function get_angular_descriptors(ri, rj, orb_i::Orbital, orb_j::Orbital)
    iaxis = get_sym_axis(orb_i)
    jaxis = get_sym_axis(orb_j)
    Δr = normdiff(ri, rj)
    Δrij = Δr > 0 ? normalize(rj - ri) : nothing
    Δrji = Δr > 0 ? normalize(ri - rj) : nothing
    φ = orb_i.type.l == 2 || orb_j.type.l == 2 ? 0.0 : calc_angle(iaxis, jaxis)
    θs = Float64[orbital_angle(orb_i, iaxis, Δrij), orbital_angle(orb_j, jaxis, Δrji)]
    return φ, θs
end

"""
    orbital_angle(orb, axis, n̂) -> Float64

Angle descriptor of an orbital and the bond direction `n̂` (`nothing` on the same site: 0). For s, p and hybrid orbitals
the angle between the orbital axis and the bond. d orbitals have no single axis: θ = acos(T) with the normalized value
T = √(4π/5) Y(n̂) of the angular function along the bond (for a p orbital, T is the cosine of the angle between axis and
bond, so this is the same angle), e.g. 0 for dz2 and a bond along z, 120° for dz2 and a bond in the xy-plane.
"""
function orbital_angle(orb, axis, n̂)
    isnothing(n̂) && return calc_angle(axis, normalize(axis))
    orb.type.l == 2 || return calc_angle(axis, n̂)
    return acos(clamp(round(√(4π / 5) * orb.type(n̂[1], n̂[2], n̂[3]), digits=5), -1.0, 1.0))
end

"""
    get_environmental_descriptor(h, V, strc, basis, conf::Config; apply_params=false, rcut=get_ml_rcut(conf))

Computes the environmental descriptor for a given structure, basis, and configuration object.

# Arguments
- `h`: The geometry tensor for the given structure.
- `V`: A vector of interaction parameters.
- `strc`: The structure containing lattice and atomic positions.
- `basis`: The basis set defining the system's orbitals.
- `conf::Config`: Configuration object.

# Keyword Arguments
- `apply_params`: If `true`, uses `V` as given; otherwise, is set to ones.
- `rcut`: Cut-off radius for interactions, defaults to `get_ml_rcut(conf)`.

# Returns
- `env`: A vector representing the environmental descriptor.
"""
function get_environmental_descriptor(h, V, strc, basis, conf::Config; apply_params=false, rcut=get_ml_rcut(conf))
    Vapp = apply_params ? V : ones(length(V))
    Nε = length(basis); Norb = size(basis)

    Hr = get_hr(h, Vapp, Sparse())
    env = zeros(Nε)

    R0 = findR0(strc.Rs)
    Ts = frac_to_cart(strc.Rs, strc.lattice)
    # with rcut_pair_selection = "frame", weight the entries by the distorted distances (as the pair set of h)
    rs_ion = get_ion_positions(strc.ions, apply_distortion=get_rcut_pair_selection(conf) == "frame")
    index_map = get_index_to_ion_orb_map(Norb)
    @views for (R, H) in enumerate(Hr)
        for (i, j, Hval) in zip(findnz(H)...)
            iion, _ = index_map[i]
            jion, _ = index_map[j]
            Δr = normdiff(rs_ion[iion], rs_ion[jion], Ts[:, R])
            if (iion ≠ jion && R == R0) || (R ≠ R0)
                @inbounds env[i] += Hval * fcut(Δr, rcut)
            end
        end
    end
    return env
end

"""
    sample_structure_descriptors(descriptors; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random")

Selects a subset of descriptor vectors using K-Means clustering, weighted by cluster size and spread.

# Arguments
- `descriptors`: A matrix where each column represents a descriptor vector.
- `Ncluster::Int=1`: The number of clusters for K-Means.
- `Npoints::Int=1`: The total number of descriptor vectors to select.
- `alpha::Float64=0.5`: A weighting factor (0 ≤ α ≤ 1) that balances selection between cluster size (α → 1) and spread (α → 0).
- `ml_sampling::String`: Determines how points are selected from each cluster. Defaults to random.

# Returns
- A matrix of selected descriptor vectors with `Npoints` columns.
"""
function sample_structure_descriptors(descriptors; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random")
    lowercase(ml_sampling) ∈ ("random", "farthest", "r", "f") ||
        error("Unknown ML sampling '$ml_sampling'. Valid options are random and farthest.")
    result = Clustering.kmeans(descriptors, Ncluster)
    indices = result.assignments
    centroids = result.centers
        
    cluster_sizes = [count(x -> x == c, indices) for c in 1:Ncluster]
    cluster_variances = [mean([normdiff(descriptors[:, i], centroids[:, c]) for i in findall(x -> x == c, indices)]) for c in 1:Ncluster]

    # Filter empty clusters
    nonzero_clusters = findall(s -> s ≠ 0, cluster_sizes)
    cluster_sizes = cluster_sizes[nonzero_clusters]
    cluster_variances = cluster_variances[nonzero_clusters]

    # Compute weights
    size_weights = cluster_sizes ./ sum(cluster_sizes)
    spread_weights = cluster_variances ./ sum(cluster_variances)
    final_weights = alpha .* size_weights + (1 - alpha) .* spread_weights
    final_weights ./= sum(final_weights)  # Normalize

    points_per_cluster = round.(Int, final_weights .* Npoints)
    points_per_cluster .= max.(1, points_per_cluster)

    # Adjust to ensure the exact number of `Npoints` is selected
    diff = Npoints - sum(points_per_cluster)
    if diff != 0
        sorted_clusters = sortperm(final_weights, rev=true)
        for i in 1:abs(diff)
            points_per_cluster[sorted_clusters[i]] += sign(diff)
        end
    end

    selected_indices = Int64[]
    for c in eachindex(cluster_sizes)
        cluster_indices = findall(x -> x == c, indices)
        num_to_take = min(points_per_cluster[c], length(cluster_indices))
        
        selected = Int64[]
        if lowercase(ml_sampling)[1] == 'r'
            selected = sample(cluster_indices, num_to_take, replace=false)
        elseif lowercase(ml_sampling)[1] == 'f'
            selected = farthest_point_sampling(descriptors, cluster_indices, num_to_take)
        end
        append!(selected_indices, selected)
    end
    summary = (nz_clusters = length(cluster_sizes), cluster_sizes = cluster_sizes, points_per_cluster = points_per_cluster, cluster_variances = cluster_variances)

    return SVector{size(descriptors, 1), Float64}[SVector{size(descriptors, 1)}(descriptors[:, index]) for index in selected_indices]
end

function get_descriptor_weights(Np_per_strc, weight_factor = -1.0)
    f = weight_factor

    # --- Weight construction ---
    counts  = [Int(x) for x in Np_per_strc]
    offsets = cumsum(counts)
    N_total = offsets[end]
    w_strc  = Vector{Float64}(undef, N_total)

    tforeach(eachindex(w_strc)) do j
        k = searchsortedfirst(offsets, j)
        w_strc[j] = Float64(Np_per_strc[k])^f
    end
    w_strc ./= mean(w_strc)
    return w_strc
end

"""Distribute `total` across weighted `weights`, respecting per-key `caps`.
Excess from capped keys is redistributed to uncapped keys in proportion
to their weights, iterated until stable."""
function water_fill_capped(total::Real, weights::Vector{Float64}, caps::Vector{<:Real})
    n = length(weights)
    alloc = zeros(Float64, n)
    remaining_idx = collect(1:n)
    remaining_total = float(total)
    remaining_weight = sum(weights)

    while !isempty(remaining_idx) && remaining_weight > 0
        for i in remaining_idx
            alloc[i] = remaining_total * weights[i] / remaining_weight
        end
        over_cap = [i for i in remaining_idx if alloc[i] > caps[i]]
        isempty(over_cap) && break
        for i in over_cap
            alloc[i] = caps[i]
            remaining_total -= caps[i]
            remaining_weight -= weights[i]
        end
        remaining_idx = setdiff(remaining_idx, over_cap)
    end
    return alloc
end

"""Distribute `total` across weighted `weights`, respecting per-key `caps`
and `floors` (each key gets at least `floors[i]`, at most `caps[i]`).
Floors are guaranteed first; remaining budget is water-filled by weight
into the headroom (`caps .- floors`) above each floor."""
function water_fill(total::Real, weights::Vector{Float64}, caps::Vector{<:Real},
                     floors::Vector{<:Real} = zeros(length(weights)))
    @assert all(floors .<= caps) "each floor must be <= its cap"

    baseline = float.(floors)
    surplus_total = float(total) - sum(baseline)
    surplus_caps = float.(caps) .- baseline

    if surplus_total <= 0
        if surplus_total < 0
            @warn "Total ($total) insufficient to cover floor sum ($(sum(baseline))); returning floors, caps may be violated relative to total"
        end
        return baseline
    end

    surplus_alloc = water_fill_capped(surplus_total, weights, surplus_caps)
    return baseline .+ surplus_alloc
end

function calc_npoint_ncluster(descr_dict, Npoints, Ncluster, conf; alpha = get_ml_alpha(conf), Nc_min = get_ml_nc_min(conf), Nc_max = get_ml_nc_max(conf), N_ratio = get_ml_n_ratio(conf))
    verbosity = get_verbosity(conf)
    keys_list = collect(keys(descr_dict))
    N_key = length(keys_list)
    key_dims = get_ml_key_dims(conf)
    nkeys = max(length(key_dims), 1)
    KeyT = NTuple{nkeys,Int}

    keyfun = if isempty(key_dims)
        p -> (0,)
    else
        p -> ntuple(j -> round(Int, p[key_dims[j]]), nkeys)
    end

    descr_weights = zeros(Float64, N_key)
    tforeach(eachindex(keys_list)) do n
        weights = fweights(descr_dict[keys_list[n]][end, :])
        descr = descr_dict[keys_list[n]][1:end-1,:]
        descr_weights[n] = sum([var(descr[i, :], weights) for i in 1:size(descr, 1)]) * alpha + sum(weights) * (1 - alpha)
    end
    descr_weights ./= sum(descr_weights)

    Nc_vec = zeros(Int, N_key)
    Np_vec = zeros(Int, N_key)
    N_ratio = N_ratio < 1 ? Npoints / Ncluster : N_ratio

    Nc_caps = Nc_max > 0 ? fill(Float64(Nc_max), N_key) : fill(Inf, N_key)
    Nc_floors = Nc_min > 0 ? fill(Float64(Nc_min), N_key) : zeros(Float64, N_key)
    Nc_vec .= ceil.(Int, water_fill(Float64(Ncluster), descr_weights, Nc_caps, Nc_floors))

    #Np_caps = Float64.(Nc_vec .* 10)
    #Np_vec .= ceil.(Int, water_fill(Float64(Npoints), descr_weights, Np_caps))
    Np_vec .=  ceil.(Int, Nc_vec .* N_ratio)

    np_nc_dict = Dict{KeyT, Tuple{Int, Int}}()
    Np_total = 0
    Ncluster_total = 0
    for n in eachindex(keys_list)
        key_tuple = keys_list[n]
        # overlap type 0 (overlap_scale = 0): all orbital pairs in one key
        if key_dims == [1, 2, 3] && key_tuple[1] == 0
            label = "$(elements[key_tuple[2]].symbol)-$(elements[key_tuple[3]].symbol)-all orbitals"
        elseif key_dims == [1, 2, 3]
            key_overlap, key_Z1, key_Z2 = key_tuple[1], key_tuple[2], key_tuple[3]
            N_overlap_ids = length(orbital_pairs)
            same_ion = key_overlap > N_overlap_ids
            true_key_overlap = same_ion ? key_overlap - N_overlap_ids - 1 : key_overlap
            element_label_1 = elements[key_Z1].symbol
            element_label_2 = elements[key_Z2].symbol
            overlap_label = orbital_id_to_pairs[true_key_overlap]
            same_ion_label = same_ion ? "DI" : "NN"
            label = "$element_label_1-$element_label_2-$(overlap_label[1])-$(overlap_label[2])-$same_ion_label"
        else
            label = "key: $(key_tuple)"
        end

        Nc = Nc_vec[n]
        Np = Np_vec[n]
        N_descr = size(descr_dict[keys_list[n]], 2)
        if verbosity>1; @info "Overlap: $label, N_descr: $N_descr, Nc : $Nc" ; end
        @assert Np >= Nc
        if keys_list[n] == (0,)
            Np_total += Npoints
            Ncluster_total += Ncluster
            np_nc_dict[keys_list[n]] = (Npoints, Ncluster)
        else
            Np_total += Np
            Ncluster_total += Nc
            np_nc_dict[keys_list[n]] = (Np, Nc)
        end
    end
    @info "Total Np requested: $Np_total, Total Ncluster requested: $Ncluster_total, Total number of keys: $N_key"
    return np_nc_dict
end

function compute_norm_params(X::AbstractMatrix)
    μ = mean(X, dims=2) |> vec
    σ = std(X,  dims=2) |> vec
    return μ, σ
end

function norm_apply(X, μ, σ)
    return (X .- μ) ./ σ
end

function norm_invert(X_norm, μ, σ)
    return X_norm .* σ .+ μ
end

"""
    sample_key_descriptors(descriptors_w; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random", dim_weights=nothing,
                           kernel_strat="Sampling", sample_norm=false)

Data points of one descriptor key (`sample_strat = split`): k-means (`kernel_strat`) of the descriptors (columns of
`descriptors_w`, their weights in the last row) with the dimension weights `dim_weights`, then `Npoints` points drawn from
the clusters as in `sample_structure_descriptors`. Deterministic (seed 1234), the random numbers of the caller are
unchanged.
"""
function sample_key_descriptors(descriptors_w; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random", dim_weights=nothing, kernel_strat = "Sampling", sample_norm = false)
    #d × n
    # Deterministic sampling (seed 1234) that leaves the random numbers of the caller unchanged (seed tag)
    rng_state = copy(Random.default_rng())
    Random.seed!(1234)
    weights = descriptors_w[end, :]
    unique_descriptors = descriptors_w[1:end-1, :]
    valid = vec(all(isfinite, unique_descriptors; dims=1)) .& isfinite.(weights)
    unique_descriptors = unique_descriptors[:, valid]
    w_strc = weights[valid]
    Np = size(unique_descriptors, 2)
    dw = dim_weights === nothing ? ones(9) : dim_weights
    if sample_norm
        μ, σ = compute_norm_params(unique_descriptors)
        X_scaled = norm_apply(unique_descriptors, μ, σ)
    end
    if kernel_strat != "Sampling" && sample_norm != true
        X_scaled = unique_descriptors .* dw
    else 
        X_scaled = unique_descriptors
    end
    nthreads = kernel_strat != "Sampling" ? Threads.nthreads() : 1
    if Npoints < Np
        #w_strc = descriptors_w[end, :]
        result = Logging.with_logger(NullLogger()) do
            if kernel_strat == "Sampling"
                Clustering.kmeans(X_scaled, Ncluster; weights=w_strc, distance=WeightedSqEuclidean(dw.^2), maxiter=50, init=:kmpp)
            elseif kernel_strat == "Coreset"
                ParallelKMeans.kmeans(
                    Coreset(),
                    X_scaled,
                    Ncluster;
                    n_threads=nthreads,
                    max_iters=50,
                    verbose=false
                )
            elseif kernel_strat == "Lloyd"
                ParallelKMeans.kmeans(
                    Lloyd(),
                    X_scaled,
                    Ncluster;
                    n_threads=nthreads,
                    max_iters=50,
                    verbose=false
                )
            elseif kernel_strat == "Elkan"
                ParallelKMeans.kmeans(
                    Elkan(),
                    X_scaled,
                    Ncluster;
                    n_threads=nthreads,
                    max_iters=50,
                    verbose=false
                )
            elseif kernel_strat == "Hamerly"
                ParallelKMeans.kmeans(
                    Hamerly(),
                    X_scaled,
                    Ncluster;
                    n_threads=nthreads,
                    max_iters=50,
                    verbose=false
                )
            else
                error("Unknown kernel_strat: $kernel_strat")
            end
        end
        indices = result.assignments
        centroids = result.centers
        cluster_sizes = zeros(Float64, Ncluster)
        for i in eachindex(indices)
            #cluster_sizes[indices[i]] += w_strc[i]
            cluster_sizes[indices[i]] += 1
        end
        cluster_sizes = ceil.(cluster_sizes)
        cluster_variances = [
            let vals = [normdiff(X_scaled[:, i], centroids[:, c]) for i in findall(x -> x == c, indices)]
                isempty(vals) ? 0.0 : mean(vals)
            end
            for c in 1:Ncluster
        ]
        nonzero_clusters = findall(s -> s != 0, cluster_sizes)
        cluster_ids = nonzero_clusters
        cluster_sizes = cluster_sizes[cluster_ids]
        cluster_variances = cluster_variances[cluster_ids]

        size_weights = cluster_sizes ./ sum(cluster_sizes)

        total_variance = sum(cluster_variances)
        spread_weights = total_variance > 0 ? cluster_variances ./ total_variance : fill(1.0 / length(cluster_variances), length(cluster_variances))

        final_weights = alpha .* size_weights + (1 - alpha) .* spread_weights
        final_weights ./= sum(final_weights)

        points_per_cluster = round.(Int, final_weights .* Npoints)
        points_per_cluster .= max.(1, points_per_cluster)
        points_per_cluster .= min.(cluster_sizes, points_per_cluster)
        diff = Npoints - sum(points_per_cluster)
        if diff != 0
            sorted_clusters = sortperm(final_weights, rev=true)
            for i in 1:abs(diff)
                idx = sorted_clusters[mod1(i, length(sorted_clusters))]
                points_per_cluster[idx] += sign(diff)
            end
        end
        selected_indices = Int64[]
        for (i, cid) in enumerate(cluster_ids)
            cluster_indices = findall(x -> x == cid, indices)
            num_to_take = min(points_per_cluster[i], length(cluster_indices))
            selected = Int64[]
            if ml_sampling[1] == 'r'
                selected = sample(cluster_indices, num_to_take, replace=false)
            elseif ml_sampling[1] == 'f'
                selected = farthest_point_sampling(X_scaled, cluster_indices, num_to_take)
            end
            append!(selected_indices, selected)
        end
        selected_indices = unique(selected_indices)
    end
    selected_indices = Npoints >= Np ? collect(1:Np) : selected_indices
    copy!(Random.default_rng(), rng_state)
    return SVector{size(unique_descriptors, 1), Float64}[SVector{size(unique_descriptors, 1)}(unique_descriptors[:, index]) for index in selected_indices]
end

function sample_structure_descriptors_random(descriptors; Npoints=1)
    # Deterministic sampling (seed 1234) that leaves the random numbers of the caller unchanged (seed tag)
    rng_state = copy(Random.default_rng())
    Random.seed!(1234)

    total_points = size(descriptors, 2)
    Npoints = min(Npoints, total_points)

    selected_indices = sample(1:total_points, Npoints; replace=false)

    copy!(Random.default_rng(), rng_state)

    return SVector{size(descriptors, 1), Float64}[
        SVector{size(descriptors, 1)}(descriptors[:, i]) 
        for i in selected_indices
    ]
end

"""
    farthest_point_sampling(descriptors, cluster_indices, num_to_take)

Selects `num_to_take` diverse points from a subset of data specified by `cluster_indices` using
greedy farthest-point sampling based on Euclidean distance.

# Arguments
- `descriptors::AbstractMatrix{<:Real}`: A matrix of feature vectors where each column corresponds to a data point.
- `cluster_indices::Vector{Int}`: Indices of the points in `descriptors` that belong to the cluster to sample from.
- `num_to_take::Int`: Number of points to select.

# Returns
- `selected::Vector{Int}`: Indices of the selected points (subset of `cluster_indices`) representing a diverse subset.
"""
function farthest_point_sampling(descriptors, cluster_indices, num_to_take)
    cluster_size = length(cluster_indices)
    selected = Int[]
    if cluster_size > 0 && num_to_take > 0
        dists = fill(Inf, cluster_size)
        push!(selected, rand(cluster_indices))

        while length(selected) < num_to_take
            last = selected[end]

            # --- Parallel distance update ---
            foreach(eachindex(cluster_indices)) do i
                d = normdiff(descriptors[:, cluster_indices[i]], descriptors[:, last])
                dists[i] = min(dists[i], d)
            end

            # --- Serial selection of farthest unselected point ---
            sorted_inds = sortperm(dists, rev=true)
            next = findfirst(i -> cluster_indices[i] ∉ selected, sorted_inds)
            push!(selected, cluster_indices[sorted_inds[next]])
        end
    end
    return selected
end