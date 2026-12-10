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
    if !iszero(overlap_scale) && any(orb -> !haskey(lm_to_orbital_category, (orb.type.l, orb.type.m)), Iterators.flatten(basis.orbitals))
        error("The overlap type of the ML descriptor (overlap_scale ≠ 0) is only defined for s, p and d orbitals, not for " *
              "hybrid orbitals (sp3, sp3dr2): set overlap_scale = 0 in the ML block.")
    end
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
                overlap_id = overlap_type(orb_i, orb_j, same_ion)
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
    overlap_type(orb_i, orb_j, same_ion) -> Int64

The overlap type of a pair of orbitals in the ML descriptor (before `overlap_scale`): the ID of the pair of orbital
categories (`orbital_pairs_to_id`, 1-6 for s, p and d), plus `length(orbital_pairs) + 1` for an on-site pair
(`same_ion`, 8-13). 0 for pairs with a hybrid orbital (sp3, sp3dr2), which have no category; they are only allowed with
`overlap_scale = 0` (see `get_tb_descriptor`).
"""
function overlap_type(orb_i, orb_j, same_ion)
    a = get(lm_to_orbital_category, (orb_i.type.l, orb_i.type.m), nothing)
    b = get(lm_to_orbital_category, (orb_j.type.l, orb_j.type.m), nothing)
    (isnothing(a) || isnothing(b)) && return 0
    id = orbital_pairs_to_id[canonical_pair(a, b)]
    return same_ion ? id + length(orbital_pairs) + 1 : id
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

"""
    build_submatrices(X, conf; key_dims=get_ml_key_dims(conf)) -> Dict{NTuple, Matrix}

The columns of the descriptor matrix `X` (descriptors with their weights in the last row, see
`reshape_structure_descriptors`) grouped by their key (the rounded entries `key_dims`; one key `(0,)` without keys),
in the order of `X` within every key, such that the sampling does not depend on the number of threads.
"""
function build_submatrices(X::AbstractMatrix, conf; key_dims=get_ml_key_dims(conf))
    d, n = size(X)
    nkeys = max(length(key_dims), 1)
    KeyT = NTuple{nkeys,Int}
    keyfun = isempty(key_dims) ? (p -> (0,)) : (p -> ntuple(j -> round(Int, p[key_dims[j]]), nkeys))
    column_keys = Vector{KeyT}(undef, n)
    tforeach(1:n) do i
        column_keys[i] = keyfun(@view X[:, i])
    end
    columns = Dict{KeyT,Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], columns, column_keys[i]), i)
    end
    submatrices = Dict{KeyT,Matrix{eltype(X)}}(key => Matrix{eltype(X)}(undef, d, length(cols)) for (key, cols) in columns)
    tforeach(collect(keys(columns))) do key
        submatrices[key] .= @view X[:, columns[key]]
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
        
    members = cluster_members(indices, Ncluster)
    cluster_sizes = length.(members)
    cluster_variances = [mean([normdiff(descriptors[:, i], centroids[:, c]) for i in members[c]]) for c in 1:Ncluster]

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
        cluster_indices = members[c]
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

"""
    get_descriptor_weights(Np_per_strc, weight_factor=-1.0) -> Vector{Float64}

Weights of the descriptors of all structures, in the order of `reshape_structure_descriptors`: every descriptor of a
structure with ``N`` descriptors (`Np_per_strc`) gets ``N^f`` (`weight_factor` = ``f``), normalized to mean 1. With
``f = -1`` every structure has the same total weight; with ``f = 0`` every descriptor has weight 1.
"""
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

"""
    calc_npoint_ncluster(descr_dict, Npoints, Ncluster, conf; alpha, Nc_min, Nc_max, N_ratio, verbosity) -> Dict

Numbers of data points and clusters `(Np, Nc)` of every key of `descr_dict` (descriptor matrices per key with the weights
in the last row, see `build_submatrices`; `sample_strat = split`): the `Ncluster` clusters are distributed over the keys
by the weight `alpha` · variance + (1 - alpha) · summed weight of their descriptors (`water_fill`, at least `nc_min` and
at most `nc_max` per key), with `n_ratio` data points per cluster (`Npoints / Ncluster` for `n_ratio < 1`). Without keys
(key `(0,)`), all `Npoints` and `Ncluster` go to the one key.
"""
function calc_npoint_ncluster(descr_dict, Npoints, Ncluster, conf; alpha = get_ml_alpha(conf), Nc_min = get_ml_nc_min(conf), Nc_max = get_ml_nc_max(conf), N_ratio = get_ml_n_ratio(conf), verbosity = get_verbosity(conf))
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
    verbosity > 0 && @info "Total Np requested: $Np_total, Total Ncluster requested: $Ncluster_total, Total number of keys: $N_key"
    return np_nc_dict
end

"""
    compute_norm_params(X) -> (μ, σ)

Mean `μ` and standard deviation `σ` of every row (descriptor dimension) of `X`, for `norm_apply`; dimensions without
spread (e.g. the atomic numbers within a key) get `σ = 1`.
"""
function compute_norm_params(X::AbstractMatrix)
    μ = vec(mean(X, dims=2))
    σ = vec(std(X, dims=2))
    σ[.!(σ .> 0)] .= 1.0
    return μ, σ
end

"""
    norm_apply(X, μ, σ)

The descriptors `X` (columns) standardized with the mean `μ` and standard deviation `σ` of `compute_norm_params`.
"""
norm_apply(X, μ, σ) = (X .- μ) ./ σ

"""
    cluster_members(assignments, Ncluster) -> Vector{Vector{Int}}

The indices of the points of every cluster `1:Ncluster` (in ascending order, as `findall(==(c), assignments)`).
"""
function cluster_members(assignments, Ncluster)
    members = [Int[] for _ in 1:Ncluster]
    for (i, c) in enumerate(assignments)
        push!(members[c], i)
    end
    return members
end

const ML_SAMPLING_VALUES = ("random", "farthest", "r", "f")

"""
    sample_key_descriptors(descriptors_w; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random", dim_weights=nothing,
                           kernel_strat="Sampling", sample_norm=false, seed=1234)

Data points of one descriptor key (`sample_strat = split`): k-means (`kernel_strat`) of the descriptors (columns of
`descriptors_w`, their weights in the last row; non-finite descriptors are dropped), then `Npoints` points drawn from the
clusters as in `sample_structure_descriptors` (at most the cluster size, without duplicates). The clustering uses the
dimension weights `dim_weights` (as distance weights of `Sampling`, as factors of the descriptors for the other
`kernel_strat`) and, with `sample_norm`, the standardized descriptors (`compute_norm_params`). With `Npoints` at least
the number of descriptors, all are taken. Deterministic with the random seed `seed` (the `seed` tag, default 1234); the
random numbers of the caller are unchanged.
"""
function sample_key_descriptors(descriptors_w; Ncluster=1, Npoints=1, alpha=0.5, ml_sampling="random", dim_weights=nothing,
                                kernel_strat="Sampling", sample_norm=false, seed=1234)
    ml_sampling = lowercase(ml_sampling)
    ml_sampling ∈ ML_SAMPLING_VALUES || error("Unknown ML sampling '$ml_sampling'. Valid options are random and farthest.")
    kernel_strat ∈ ("Sampling", "Coreset", "Lloyd", "Elkan", "Hamerly") || error("Unknown kernel_strat: $kernel_strat")
    weights = descriptors_w[end, :]
    unique_descriptors = descriptors_w[1:end-1, :]
    valid = vec(all(isfinite, unique_descriptors; dims=1)) .& isfinite.(weights)
    unique_descriptors = unique_descriptors[:, valid]
    w_strc = weights[valid]
    Np = size(unique_descriptors, 2)
    D = size(unique_descriptors, 1)
    point(index) = SVector{D, Float64}(unique_descriptors[:, index])
    Npoints >= Np && return [point(index) for index in 1:Np]

    # The random numbers of the caller are restored at the end
    rng_state = copy(Random.default_rng())
    Random.seed!(seed)
    dw = dim_weights === nothing ? ones(D) : dim_weights
    X_scaled = sample_norm ? norm_apply(unique_descriptors, compute_norm_params(unique_descriptors)...) : unique_descriptors
    # ParallelKMeans has no distance weights: the dimension weights scale the descriptors
    kernel_strat != "Sampling" && (X_scaled = X_scaled .* dw)
    nthreads = kernel_strat != "Sampling" ? Threads.nthreads() : 1
    result = Logging.with_logger(NullLogger()) do
        if kernel_strat == "Sampling"
            Clustering.kmeans(X_scaled, Ncluster; weights=w_strc, distance=WeightedSqEuclidean(dw.^2), maxiter=50, init=:kmpp)
        else
            algorithm = Dict("Coreset" => Coreset(), "Lloyd" => Lloyd(), "Elkan" => Elkan(), "Hamerly" => Hamerly())[kernel_strat]
            ParallelKMeans.kmeans(algorithm, X_scaled, Ncluster; n_threads=nthreads, max_iters=50, verbose=false)
        end
    end
    indices = result.assignments
    centroids = result.centers
    members = cluster_members(indices, Ncluster)
    cluster_sizes = Float64.(length.(members))
    cluster_variances = [isempty(members[c]) ? 0.0 : mean([normdiff(X_scaled[:, i], centroids[:, c]) for i in members[c]])
                         for c in 1:Ncluster]
    cluster_ids = findall(s -> s != 0, cluster_sizes)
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
        cluster_indices = members[cid]
        num_to_take = min(points_per_cluster[i], length(cluster_indices))
        selected = ml_sampling[1] == 'r' ? sample(cluster_indices, num_to_take, replace=false) :
                                           farthest_point_sampling(X_scaled, cluster_indices, num_to_take)
        append!(selected_indices, selected)
    end
    copy!(Random.default_rng(), rng_state)
    return [point(index) for index in unique(selected_indices)]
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
        taken = falses(cluster_size)
        first_point = rand(cluster_indices)
        push!(selected, first_point)
        taken[findfirst(==(first_point), cluster_indices)] = true
        while length(selected) < min(num_to_take, cluster_size)
            last_point = @view descriptors[:, selected[end]]
            for i in eachindex(cluster_indices)
                dists[i] = min(dists[i], normdiff(@view(descriptors[:, cluster_indices[i]]), last_point))
            end
            # The farthest point not selected yet (the first of equally far points, as the stable sortperm of main)
            next, next_dist = 0, -Inf
            for i in eachindex(cluster_indices)
                !taken[i] && dists[i] > next_dist && ((next, next_dist) = (i, dists[i]))
            end
            taken[next] = true
            push!(selected, cluster_indices[next])
        end
    end
    return selected
end