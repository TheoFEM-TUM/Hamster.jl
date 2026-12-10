# ====================
# ML defaults
# ====================
@configtag model Bool haskey(conf,"ML") "whether ML model is used." "ML" category="model" default_doc="true if an ML block is present"
@configtag update Bool decide_ml_update(conf) "optimization of ML parameters" "ML" category="model" default_doc="true in a fit (Optimizer and ML blocks), else false"
@configtag init_params String "zeros" "initialization of ML parameters." "ML" category="parameters"
@configtag filename String "ml_params" "name of ML parameter file." "ML" category="parameters"
@configtag scaled_data_points Bool false "write the data points of the ML parameter file scaled as the descriptor (apply_distortion_scaling: distance / rcut · strc_scale, angles / 2π · strc_scale, environment · env_scale; as main) instead of unscaled (Å, radians, environment). The header of the file records it (scaled_data_points); files without it (main, earlier versions) are read as scaled." "ML" category="parameters" see_also=["apply_distortion_scaling", "filename"]
@configtag mode String ifelse(get_ml_update(conf),"refit","eval") "ml training mode (eval=evaluation, refit=retrain from scratch, expand=expand on existing)" "ML" category="model" default_doc="refit if update = true, else eval" values=["eval", "refit", "expand"]
@configtag rcut Float64 get_rcut(conf) "ml cutoff radius. Defaults to same as TB." "ML" category="descriptor" default_doc="same as rcut of the Options block"
@configtag npoints Int64 1 "number of kernel support points." "ML" category="data points" see_also=["ncluster", "sampling"]
@configtag ncluster Int64 1 "number of cluster used in kmeans clustering." "ML" category="data points" see_also=["npoints"]
@configtag env_scale Float64 1.0 "scaling factor for environment features." "ML" category="descriptor"
@configtag strc_scale Float64 1.0 "scaling factor for structural features." "ML" category="descriptor"
@configtag sim_params Float64 0.1 "similarity parameter for kernel model." "ML" category="model"
@configtag sampling String "random" "sampling method for each cluster of descriptors: random or farthest (farthest-point sampling); r and f for short." "ML" category="data points" values=["random", "farthest", "r", "f"]
@configtag apply_distortion Bool false "whether distortions are considered in descriptor." "ML" category="descriptor"
@configtag apply_distance_distortion Bool false "whether distortions (distance only) are considered in descriptor." "ML" category="descriptor"
@configtag apply_distortion_scaling Bool true "scale the descriptor as main: with apply_distortion or apply_distance_distortion, the distance as Δr / rcut · strc_scale and the angles as angle / 2π · strc_scale; the environment entries always with env_scale (strc_scale and env_scale are then not used as weights in the clustering of the data points). false: distances in Å, angles in radians and the environment unscaled, strc_scale and env_scale only weight the clustering (ML_features_GPU; fits of that branch are read with false)." "ML" category="descriptor" see_also=["apply_distortion", "apply_distance_distortion", "strc_scale", "env_scale"]
@configtag apply_orthogonality Bool false "enforce orthogonality of atomic orbitals of different l, m (r=0)" "ML" category="descriptor"
@configtag sim_mat Bool length(get_systems(conf)) > 1 "precalculate the similarity matrices of the ML descriptors to the data points of the same key (HamiltonianKernelPrecalced, entries below sim_tol dropped); false: the similarities to all data points are evaluated on the fly (HamiltonianKernel), which needs less memory but more time. Default: true with more than one system (universal structure file, as the fits of ML_features_GPU), false otherwise (as main)." "ML" category="precomputed similarities" see_also=["sim_tol", "key_dims"] default_doc="true with more than one system, false otherwise"
@configtag sim_tol Float64 0.01 "cutoff tolerance for similarity matrix." "ML" category="precomputed similarities"
@configtag key_dims Vector{Int64} Int64[] "descriptor dimensions that form the key of a descriptor (only discrete dimensions: 1 overlap type, 2 and 3 the atomic numbers); with sim_mat only descriptors and data points of the same key are compared, with sample_strat = split the data points are sampled per key. Default (or 0): no keys, as main; 1 2 3: one key per orbital-pair type and element pair (ML_features_GPU)." "ML" getter=:custom value=(conf -> get_ml_key_dims(conf)) category="descriptor" default_doc="none"

"""
    key_dims=none

The `key_dims` tag sets the descriptor dimensions that form the key of a descriptor (1: overlap type of the orbital pair,
2 and 3: atomic numbers). Only use discrete dimensions. By default (or with `key_dims = 0`) there are no keys, as in
earlier versions: all descriptors are compared with all data points. `key_dims = 1 2 3` gives one key per orbital-pair
type and element pair (the default of ML_features_GPU). With `overlap_scale = 0` (default), the overlap type is 0 for all
matrix elements, so dimension 1 does not split the keys. The dimensions are
counted in the 9-dimensional descriptor: `key_dims` of earlier versions with the 8-dimensional descriptor (without the
overlap type) shift by one, e.g. `1 2` (atomic numbers) becomes `2 3`.
"""
function get_ml_key_dims(conf::Config)::Vector{Int64}
    key_dims = conf("key_dims", "ML")
    if key_dims == "default" || key_dims == 0 || key_dims == "0"
        return Int64[]
    elseif key_dims isa Vector
        return key_dims
    else
        return [Int64(key_dims)]
    end
end

function decide_ml_update(conf::Config)::Bool
    if haskey(conf, "Optimizer") && haskey(conf, "ML")
        return true
    else
        return false
    end
end

# ====================
# Descriptor scales and data point sampling (per descriptor key)
# ====================
@configtag Z_scale Float64 1.0 "weight of the atomic numbers in the clustering of the data points (sample_strat = split)." "ML" category="descriptor" see_also=["R_scale", "overlap_scale"]
@configtag R_scale Float64 1.0 "weight of the distance in the clustering of the data points (sample_strat = split)." "ML" category="descriptor"
@configtag overlap_scale Float64 0.0 "scaling factor of the overlap type (orbital pair; first descriptor dimension). 0: no overlap type, i.e. matrix elements of all orbital pairs share the data points, as with the 8-dimensional descriptor of earlier versions (whose ml_params.dat files can then be read); 1: separate data points for every orbital pair and for on-site and neighbor elements. Also the weight of the overlap type in the clustering of sample_strat = split." "ML" category="descriptor" see_also=["key_dims"]
@configtag sample_strat String "cluster" "strategy for sampling the data points: cluster (as main: k-means with ncluster clusters of the descriptors of every rank, npoints / nranks points per rank) or split (per descriptor key with the clusters shared out by variance and number of descriptors, the keys distributed over the ranks, weighted k-means, identical data points merged)." "ML" category="data points" values=["cluster", "split"] see_also=["npoints", "ncluster", "key_dims"]
@configtag kernel_strat String "Sampling" "clustering of the descriptors of a key before the data points are drawn (sample_strat = split): Sampling (weighted k-means of Clustering.jl, the keys of a rank in parallel threads), Coreset, Lloyd, Elkan, Hamerly (k-means variants of ParallelKMeans.jl, threaded within a key)." "ML" category="data points" values=["Sampling", "Coreset", "Lloyd", "Elkan", "Hamerly"]
@configtag sample_norm Bool false "standardize the descriptors (zero mean, unit variance per dimension) before clustering and sampling (sample_strat = split)." "ML" category="data points"
@configtag weight_factor Float64 -1.0 "exponent f of the weight N_strc^f of the descriptors of a structure with N_strc descriptors in the sampling (sample_strat = split; −1: every structure contributes equally)." "ML" category="data points"
@configtag alpha Float64 0.5 "share of the variance of the descriptors of a key (vs. their number) that sets the number of clusters of the key (sample_strat = split)." "ML" category="data points" see_also=["nc_min", "nc_max", "n_ratio"]
@configtag nc_min Float64 -1 "minimum number of clusters per descriptor key (sample_strat = split; ≤ 0: none)." "ML" category="data points"
@configtag nc_max Float64 -1 "maximum number of clusters per descriptor key (sample_strat = split; ≤ 0: none)." "ML" category="data points"
@configtag n_ratio Float64 0 "data points per cluster of a key (sample_strat = split); < 1: npoints / ncluster." "ML" category="data points"
@configtag zero_params Bool false "set the ML parameters read from init_params to zero (keep only the data points)." "ML" category="parameters"

"""
    ML_DESCRIPTOR_DIM

Number of entries of an ML descriptor vector: overlap type, the two atomic numbers, distance, the angle between the
orbital axes, the two angles of the orbitals to the bond and the two environment entries.
"""
const ML_DESCRIPTOR_DIM = 9

"""
    get_dim_weights(conf) -> Vector{Float64}

Weights of the 9 descriptor dimensions (overlap type, Z₁, Z₂, distance, φ, θ₁, θ₂ and the two environment entries) in
the clustering of the data points with `sample_strat = split`.
"""
function get_dim_weights(conf::Config)::Vector{Float64}
    # Weights of the clustering of sample_strat = split. With apply_distortion_scaling, strc_scale and env_scale are
    # applied in the descriptor (as main), not again here
    strc_scale, env_scale = get_ml_apply_distortion_scaling(conf) ? (1.0, 1.0) : (get_ml_strc_scale(conf), get_ml_env_scale(conf))
    return [get_ml_overlap_scale(conf), get_ml_Z_scale(conf), get_ml_Z_scale(conf), get_ml_R_scale(conf),
            strc_scale, strc_scale, strc_scale, env_scale, env_scale]
end
