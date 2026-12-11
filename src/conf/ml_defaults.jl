# ====================
# ML defaults
# ====================
@configtag model Bool haskey(conf,"ML") "whether ML model is used." "ML" category="model" default_doc="true if an ML block is present"
@configtag update Bool decide_ml_update(conf) "optimization of ML parameters" "ML" category="model" default_doc="true in a fit (Optimizer and ML blocks), else false"
@configtag init_params String "zeros" "initialization of ML parameters." "ML" category="parameters"
@configtag filename String "ml_params" "name of ML parameter file." "ML" category="parameters"
@configtag mode String ifelse(get_ml_update(conf),"refit","eval") "ml training mode (eval=evaluation, refit=retrain from scratch, expand=expand on existing)" "ML" category="model" default_doc="refit if update = true, else eval" values=["eval", "refit", "expand"]
@configtag rcut Float64 get_rcut(conf) "ml cutoff radius. Defaults to same as TB." "ML" category="descriptor" default_doc="same as rcut of the Options block"
@configtag npoints Int64 1 "number of kernel support points." "ML" category="data points" see_also=["ncluster", "sampling"]
@configtag ncluster Int64 1 "number of cluster used in kmeans clustering (kernel model: of the data points; envsk: of the kernel points of every species pair)." "ML" category="data points" see_also=["npoints"]
@configtag env_scale Float64 1.0 "scaling factor for environment features." "ML" category="descriptor"
@configtag strc_scale Float64 1.0 "scaling factor for structural features." "ML" category="descriptor"
@configtag sim_params Float64 0.1 "similarity parameter for kernel model." "ML" category="model"
@configtag sampling String ifelse(get_ml_method(conf) == "envsk", "farthest", "random") "sampling method for each cluster of descriptors: random or farthest (farthest-point sampling); r and f for short." "ML" category="data points" default_doc="farthest for method = envsk, else random" values=["random", "farthest", "r", "f"]
@configtag apply_distortion Bool false "whether distortions are considered in descriptor." "ML" category="descriptor"
@configtag apply_distance_distortion Bool false "whether distortions (distance only) are considered in descriptor." "ML" category="descriptor"
@configtag apply_orthogonality Bool false "enforce orthogonality of atomic orbitals of different l, m (r=0)" "ML" category="descriptor"
@configtag sim_mat Bool false "precalc similarity matrix of ML descriptors." "ML" category="precomputed similarities" see_also=["sim_tol"]
@configtag sim_tol Float64 0.01 "cutoff tolerance for similarity matrix." "ML" category="precomputed similarities"
@configtag key_dims Vector{Int64} Int64[] "Which descriptor dimensions to be used as descriptor keys. Only use discrete dimensions!" "ML" category="descriptor"
@configtag method String "kernel" "ML model: kernel (kernel model of the matrix elements) or envsk (environment-dependent Slater-Koster model: covariant corrections of the TB parameters of every bond, linear in features of the environment (coordination numbers, bond length, bond angles and kernels of the bond environment), and an onsite crystal field)." "ML" category="model" values=["kernel", "envsk"] see_also=["envsk_radial", "envsk_angular", "envsk_kernel", "envsk_cf_nradial"]
@configtag envsk_radial Int64 6 "envsk: number of cubic B-splines of the bond length as features (corrections of the distance dependence of every TB parameter; at least 4)." "ML" category="environment-dependent SK"
@configtag envsk_angular Int64 4 "envsk: maximum degree lmax of the bond-centred angular features Σ_k g(r_ik) P_l(cos θ_jik), l = 1 … lmax, per species of the neighbors k, at both atoms of a bond (bond angles such as octahedral tilts; at least 1)." "ML" category="environment-dependent SK"
@configtag envsk_kernel Int64 20 "envsk: number of kernel points per species pair: Gaussian kernel features of the bond descriptor (coordination numbers, angular sums and length), chosen by farthest-point sampling from the training bonds (at least 1)." "ML" category="environment-dependent SK" see_also=["envsk_kernel_sigma"]
@configtag envsk_kernel_sigma Float64 1.0 "envsk: width of the kernel features, exp(-|ψ - ψ_m|² / (2 σ² dim ψ)), with the descriptor ψ in units of its standard deviation over the training bonds." "ML" category="environment-dependent SK"
@configtag envsk_cf_nradial Int64 2 "envsk: number of radial functions (1 - r/rcut)^(2+m) of the onsite crystal field of the s and p orbitals (s-p mixing, p-p splitting and shifts of the s and p levels by the neighbors; at least 1)." "ML" category="environment-dependent SK"
@configtag envsk_ewald Bool false "envsk (experimental): electrostatic features from the effective charges of the Ewald block: the change of the potential of both atoms of a bond from the reference structure and the field along the bond, and a crystal field of the local electric field (s-p mixing and p-p splitting)." "ML" category="environment-dependent SK"

function decide_ml_update(conf::Config)::Bool
    if haskey(conf, "Optimizer") && haskey(conf, "ML")
        return true
    else
        return false
    end
end