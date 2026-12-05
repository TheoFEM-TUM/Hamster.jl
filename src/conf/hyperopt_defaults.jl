# ====================
# HyperOpt defaults
# ====================
@configtag params Vector{String} String[] "hyperparameters to be optimized: tag (Options block or a tag of only one block), Block_tag (e.g. ML_rcut) or Element_tag (e.g. Ga_alpha)." "HyperOpt" category="search"
@configtag lowerbounds Vector{Float64} [0.] "lower bounds of the search space." "HyperOpt" category="search"
@configtag upperbounds Vector{Float64} [0.] "upper bounds of the search space." "HyperOpt" category="search"
@configtag stepsizes Vector{Float64} ones(length(get_hyperopt_params(conf)))*1e-5 "minimum difference between two hyperparameter samples" "HyperOpt" category="search" default_doc="1e-5 for each parameter"
@configtag niter Int64 1 "number of candidates of random search and TPE (grid search evaluates all grid points)." "HyperOpt" category="search"
@configtag mode String "random" "hyperparameter optimization strategy (random=random search, grid=grid search, tpe=tree-structured Parzen Estimator)" "HyperOpt" category="search" values=["random", "grid", "tpe"]
"""
    log_modes=uni

The `log_modes` tag sets the scale of the search space of each hyperparameter (one value per entry of `params`): with
`log`, `lowerbounds`, `upperbounds` and `stepsizes` are decimal logarithms and the parameter is set to `10^x` (e.g. bounds
-3 and -1 for values between 0.001 and 0.1); `uni` (default) uses the values themselves.
"""
function get_hyperopt_log_modes(conf::Config)::Vector{String}
    Nparams = length(get_hyperopt_params(conf))
    modes = conf("log_modes", "HyperOpt") == "default" ? fill("uni", Nparams) : string.(get(conf, "log_modes", "HyperOpt", String[]))
    length(modes) == Nparams || error("log_modes (HyperOpt block) has $(length(modes)) entries, but there are $Nparams params.")
    all(m -> lowercase(m) ∈ ("log", "uni"), modes) || error("log_modes (HyperOpt block): use log or uni for each parameter.")
    return lowercase.(modes)
end
@configtag log_modes Vector{String} String[] "scale of the search space of each hyperparameter (one entry per params): log (lowerbounds, upperbounds and stepsizes are decimal logarithms, the value is 10^x) or uni (the values themselves)" "HyperOpt" getter=:custom value=(conf -> get_hyperopt_log_modes(conf)) default_doc="uni for all parameters" category="search" see_also=["params"]
@configtag metric String "loss" "objective of the hyperparameter optimization, on the validation set if validate is true, else on the training set: loss (the loss function of the fit), mae (mean absolute error of the eigenvalues) or bg (band gap error)." "HyperOpt" category="search" values=["loss", "mae", "bg"]
