const loss_to_n = Dict{String, Int64}("MAE" => 1, "MSE" => 2)

"""
    mutable struct Loss

A (weighted) loss function for the eigenvalues of one structure, or of all structures with the same weights. The loss
is calculated based on a given norm, with optional weights applied to the errors along the bands and k-points.

# Fields
- `wE::Vector{Float64}`: Weights of the bands.
- `wk::Vector{Float64}`: Weights of the k-points.
- `N::Float64`: Normalization factor, the product of the sums of `wE` and `wk`.
- `wStr::Float64`: Weight of the structure (the loss is divided by it).
- `n::Int64`: The order of the norm used for the loss function (1 for MAE, 2 for MSE).
- `offset::Float64`: Energy offset (TB minus reference) that is subtracted from the errors if `offset_flag` is true.
- `offset_flag::Bool`: Whether `offset` is subtracted (see the `offset` tag).
- `pc_weight::Float64`: Weight of the structure in the total loss (primitive-cell systems, see `pc_weight`).
- `system::String`: Group of structures that share the offset (see `offset_mode`); `"individual"`: every evaluation
  subtracts the offset of the structure.
- `N_VBM::Int64`: Index of the valence band maximum among the fitted bands. With `0 < N_VBM < Nε`, the band edges can
  get extra weights (`gap_weight`, `auto_kpoint_weights`); otherwise (e.g. eigenvalue data without `N_VBM`), the loss
  only uses the band and k-point weights, as in a single-loss fit.
- `min_delta::Float64`: Added to the absolute errors before the relative error weights (`ls_weight`).
- `gap_weight::Float64`: Extra weight of the two band-gap eigenvalues.
- `weighted_offset::Bool`: Whether the offset is averaged with the band and k-point weights.
- `ls_weight::Bool`: Whether the gradient of every error is weighted by its size relative to the mean error of its band
  (see `error_weights`; the reported loss is not reweighted).
- `data_weights::Bool`: Whether the weights of the data (`weights` dataset of an HDF5 eigenvalue file, see `EigData`)
  multiply the errors.
- `auto_kpoint_weights::Bool`: Whether the k-points of the band edges get weight 5 and the others 1 instead of `wk`
  (`auto_kpoint_weights` tag, needs `N_VBM`).
"""
mutable struct Loss
    wE :: Vector{Float64}
    wk :: Vector{Float64}
    N :: Float64
    wStr :: Float64
    n :: Int64
    offset :: Float64
    offset_flag :: Bool
    pc_weight :: Float64
    system :: String
    N_VBM :: Int64
    min_delta :: Float64
    gap_weight :: Float64
    weighted_offset :: Bool
    ls_weight :: Bool
    data_weights :: Bool
    auto_kpoint_weights :: Bool
end

Loss(wE, wk, N, wStr, n, offset, offset_flag, pc_weight, system, N_VBM, min_delta, gap_weight, weighted_offset, ls_weight, data_weights=true) =
    Loss(wE, wk, N, wStr, n, offset, offset_flag, pc_weight, system, N_VBM, min_delta, gap_weight, weighted_offset, ls_weight, data_weights, false)

"""
    Loss(wE::Vector{Float64}, wk::Vector{Float64}, n::Int64)
    Loss(n::Int64)

Loss with the band weights `wE` and k-point weights `wk` (normalized by `Σ wE ⋅ Σ wk`), or the plain mean of the errors
(`Loss(n)`), without offsets, band-edge weights and relative error weights.
"""
Loss(wE::Vector{Float64}, wk::Vector{Float64}, n::Int64, offset::Float64, offset_flag::Bool, pc_weight::Float64, system::String,
     N_VBM::Int64, min_delta::Float64, gap_weight::Float64; weighted_offset::Bool=true, ls_weight::Bool=false,
     auto_kpoint_weights::Bool=false) =
    Loss(wE, wk, sum(wE)*sum(wk), 1., n, offset, offset_flag, pc_weight, system, N_VBM, min_delta, gap_weight, weighted_offset, ls_weight, true,
         auto_kpoint_weights)
Loss(wE::Vector{Float64}, wk::Vector{Float64}, n::Int64) = Loss(wE, wk, sum(wE)*sum(wk), 1., n, 0., false, 1., "default_system", 0, 0., 1., true, false, true, false)
Loss(n::Int64) = Loss(Float64[], Float64[], 0, 1., n, 0., false, 1., "default_system", 0, 0., 1., true, false, true, false)

"""
    without_data_weights(l::Loss) -> Loss

The loss `l` without the weights of the data (e.g. for validation with `val_weights = false`).
"""
function without_data_weights(l::Loss)
    l_new = deepcopy(l)
    l_new.data_weights = false
    return l_new
end

"""
    Loss(Nε, Nk, conf=get_empty_config(); loss=get_loss(conf), wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk))

Create a `Loss` object with band weights, k-point weights, and loss norm based on a given configuration (the weights
`wE`, `wk`, `wE_<n>` and `wk_<n>` of the `Optimizer` block), without offsets, band-edge weights and relative error weights.

# Arguments
- `Nε::Int64`: Number of energy bands (dimension of `wE`).
- `Nk::Int64`: Number of k-points (dimension of `wk`).
- `conf`: Configuration object (default: `get_empty_config()`). This is used to retrieve parameters for customizing the loss function.
- `loss`: A string that specifies the type of loss function. The default value is obtained from `get_loss(conf)`.
- `wE`: Vector of weights for the energy bands, defaulted to `get_band_weights(conf, Nε)`.
- `wk`: Vector of weights for the k-points, defaulted to `get_kpoint_weights(conf, Nk)`.

# Returns
- A `Loss` object initialized with the appropriate band weights (`wE`), k-point weights (`wk`), normalization factor, and loss norm (`n`).
"""
function Loss(Nε, Nk, conf=get_empty_config(); loss=get_loss(conf), wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk))
    haskey(loss_to_n, uppercase(loss)) || error("Unknown loss '$loss'. Valid options are MAE and MSE.")
    n = loss_to_n[uppercase(loss)]
    wE, wk = config_weights(conf, Nε, Nk, wE=wE, wk=wk)
    return Loss(wE, wk, n)
end

Loss(conf::Config) = Loss(loss_to_n[uppercase(get_loss(conf))])

"""
    config_weights(conf, Nε, Nk; wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk)) -> (wE, wk)

The band and k-point weights of the `Optimizer` block (`wE`, `wk`, and single weights or ranges `wE_<n>`, `wk_<n>`)
for data with `Nε` bands and `Nk` k-points. Throws an error if the weights do not fit the data.
"""
function config_weights(conf, Nε, Nk; wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk))
    wE = Float64.(copy(wE)); wk = Float64.(copy(wk))
    length(wE) == Nε || error("wE has $(length(wE)) entries, but the training data has $Nε bands.")
    length(wk) == Nk || error("wk has $(length(wk)) entries, but the training data has $Nk k-points.")
    haskey(conf.blocks, "Optimizer") || return wE, wk
    # Ranges (wE_5-8) first, such that single indices (wE_5) override them, independent of the order in the config
    for key in sort(collect(keys(conf.blocks["Optimizer"])), by=key -> !occursin('-', key))
        if occursin("wk_", key)
            index_range = get_weight_index_from_key(key)
            index_range ⊆ 1:Nk || error("$key: k-point indices out of range (the training data has $Nk k-points).")
            wk[index_range] .= conf(key, "Optimizer")
        elseif occursin("we_", key)
            index_range = get_weight_index_from_key(key)
            index_range ⊆ 1:Nε || error("$key: band indices out of range (the training data has $Nε bands).")
            wE[index_range] .= conf(key, "Optimizer")
        end
    end
    return wE, wk
end

"""
    config_weights_or_ones(conf, Nε, Nk) -> (wE, wk)

`config_weights` if the weights of the `Optimizer` block fit a structure with `Nε` bands and `Nk` k-points, otherwise
weights of one (the weights are then ignored for this structure, see `weight_warning`).
"""
function config_weights_or_ones(conf, Nε, Nk)
    try
        return config_weights(conf, Nε, Nk)
    catch err
        err isa ErrorException || rethrow()
        return ones(Nε), ones(Nk)
    end
end

(l::Loss)(y, ŷ) = forward(l, y, ŷ)

"""
    get_weight_index_from_key(key::String) -> UnitRange{Int64}

Parses a weight key string and returns a range of indices.

# Arguments
- `key::String`: A string representing a weight index, either as a single value (e.g., `"key_1"`) or as a range (e.g., `"key_1-3"`).

# Returns
- A `UnitRange{Int64}` representing the parsed index or index range.
"""
function get_weight_index_from_key(key)
    if occursin('-', key)
        key_split = split(key, '-')
        return parse(Int64, key_split[1][4:end]):parse(Int64, key_split[2])
    else
        index = parse(Int64, key[4:end])
        return index:index
    end
end

"""
    calc_offset(l::Loss, data_Es, Es)

Energy offset (TB minus reference) of one structure. If `l.weighted_offset` is true, the differences are averaged with
the band weights `wE` and k-point weights `wk`; otherwise it is the plain mean difference.
"""
function calc_offset(l::Loss, data_Es, Es)
    (l.weighted_offset && !isempty(l.wE) && !isempty(l.wk)) || return mean(Es - data_Es)
    return 1/(sum(l.wE) * sum(l.wk)) * (l.wE' * (Es - data_Es) * l.wk)
end

"""
    has_band_edges(l::Loss, ŷ) -> Bool

Whether the valence band maximum `l.N_VBM` and the conduction band minimum `l.N_VBM + 1` are among the bands of `ŷ`.
"""
has_band_edges(l::Loss, ŷ) = 0 < l.N_VBM < size(ŷ, 1)

"""
    shifted_errors(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag)

The errors `y - ŷ` minus the energy offset if `offset_flag` (the `offset` tag): the offset of the structure itself
for `l.system = "individual"` (`offset_mode = individual`), otherwise `offset`. Without `offset_flag`, the errors are
returned unchanged.
"""
function shifted_errors(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag)
    Δy = y - ŷ
    offset_flag || return Δy
    return l.system == "individual" ? Δy .- calc_offset(l, ŷ, y) : Δy .- offset
end

"""
    error_weights(l::Loss, y_mod)

Weights of the eigenvalue errors `y_mod = |Δε| + min_delta` (bands × k-points): each error relative to the mean error of
its band over the k-points if `l.ls_weight` is true, otherwise ones. Bands without error get weight zero.
"""
function error_weights(l::Loss, y_mod)
    l.ls_weight || return ones(size(y_mod))
    band_means = vec(mean(y_mod, dims = 2))
    return y_mod ./ ifelse.(band_means .> 0, band_means, 1.0)
end

"""
    loss_weights!(l::Loss, Δy, ŷ; min_delta=l.min_delta, gap_weight=l.gap_weight)

Weights of the errors `Δy` of the reference eigenvalues `ŷ`: the relative error weights (`error_weights`, only with
`ls_weight = true` and `error_weighting`) and, with band edges (`has_band_edges`), `gap_weight` for the eigenvalues of
the valence band maximum and the conduction band minimum. With `l.auto_kpoint_weights`, the k-points of the band edges
get weight 5 and the others 1 (`l.wk` and `l.N` are updated).
"""
function loss_weights!(l::Loss, Δy, ŷ; min_delta=l.min_delta, gap_weight=l.gap_weight, error_weighting=true)
    w = error_weighting ? error_weights(l, abs.(Δy) .+ min_delta) : ones(size(Δy))
    if has_band_edges(l, ŷ)
        k_VBM = argmax(ŷ[l.N_VBM, :])
        k_CBM = argmin(ŷ[l.N_VBM+1, :])
        if l.auto_kpoint_weights
            wk2 = ones(length(l.wk))
            wk2[k_VBM] = 5
            wk2[k_CBM] = 5
            l.wk = wk2
        end
        w[l.N_VBM, k_VBM] *= gap_weight
        w[l.N_VBM+1, k_CBM] *= gap_weight
    end
    l.N = sum(l.wE)*sum(l.wk)
    return w
end

"""
    forward(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag, min_delta=l.min_delta, gap_weight=l.gap_weight, data_w=nothing, error_weighting=true)

Compute the loss of the eigenvalues `y` (bands × k-points) with respect to the reference eigenvalues `ŷ`. The errors are
shifted by the energy offset (`shifted_errors`) and weighted with the band and k-point weights, the weights of
`loss_weights!` and the weights of the data `data_w` (if given). With `error_weighting = false`, the relative error
weights of `ls_weight` are left out: this is the loss that a fit reports, while the gradient (`backward`) uses them.

# Returns
-`L::Float64`: The loss between `y` and `ŷ`.
"""
function forward(l::Loss, y, ŷ; offset = l.offset, offset_flag = l.offset_flag, min_delta = l.min_delta, gap_weight = l.gap_weight, data_w = nothing,
                 error_weighting = true)
    Δy = shifted_errors(l, y, ŷ, offset=offset, offset_flag=offset_flag)
    L = @. abs(Δy)^l.n
    if isempty(l.wE) && isempty(l.wk)
        isnothing(data_w) && return mean(L)
        return sum(L .* data_w) / length(L)
    end
    w = loss_weights!(l, Δy, ŷ, min_delta=min_delta, gap_weight=gap_weight, error_weighting=error_weighting)
    isnothing(data_w) || (w .*= data_w)
    return 1/l.N * 1/l.wStr * (l.wE' * (L .* w) * l.wk)
end

"""
    forward_MAE(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag)

Mean absolute error of the eigenvalues `y` with respect to `ŷ` after the offset is subtracted (unweighted).
"""
function forward_MAE(l::Loss, y, ŷ; offset = l.offset, offset_flag = l.offset_flag)
    return mean(abs.(shifted_errors(l, y, ŷ, offset=offset, offset_flag=offset_flag)))
end

"""
    forward_BG(l::Loss, y, ŷ)

Absolute error of the band gap (conduction band minimum minus valence band maximum, at the k-points of the reference
band edges). `NaN` if the band edges are unknown (`has_band_edges`).
"""
function forward_BG(l::Loss, y, ŷ)
    has_band_edges(l, ŷ) || return NaN
    k_VBM = argmax(ŷ[l.N_VBM, :])
    k_CBM = argmin(ŷ[l.N_VBM+1, :])
    bg_hat = ŷ[l.N_VBM+1,k_CBM] - ŷ[l.N_VBM, k_VBM]
    bg = y[l.N_VBM+1,k_CBM] - y[l.N_VBM, k_VBM]
    return abs(bg - bg_hat)
end

function forward(l::Loss, Hr::Vector{<:AbstractMatrix}, Ĥrs::Vector{<:AbstractMatrix})
    total_loss = mean([mean(@. abs(H - Ĥ)^l.n) for (H, Ĥ) in zip(Hr, Ĥrs)])
    return total_loss
end

"""
    backward(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag, min_delta=l.min_delta, data_w=nothing)

Compute the gradient of the loss function with respect to the eigenvalues `y` (the error weights and the offset are
treated as constants).

# Returns
- `dL::AbstractArray`: The gradient of the loss with respect to the predicted values `y`.
"""
function backward(l::Loss, y, ŷ; offset = l.offset, offset_flag = l.offset_flag, min_delta = l.min_delta, data_w = nothing)
    Δy = shifted_errors(l, y, ŷ, offset=offset, offset_flag=offset_flag)
    if isempty(l.wE) && isempty(l.wk)
        N = length(y)
        dL = @. 1/N * sign(Δy) * l.n * abs(Δy)^(l.n - 1)
        isnothing(data_w) || (dL .*= data_w)
        return dL
    end
    w = loss_weights!(l, Δy, ŷ, min_delta=min_delta)
    isnothing(data_w) || (w .*= data_w)
    return @. 1/l.N * 1/l.wStr * sign(Δy) * l.wk' * l.wE * l.n * abs(Δy)^(l.n - 1) * w
end

function backward(l::Loss, Hr::Vector{<:AbstractMatrix}, Ĥrs::Vector{<:AbstractMatrix})
    N = sum([length(H) for H in Hr])
    dL = map(zip(Hr, Ĥrs)) do (H, Ĥ)
        @. 1/N * sign(H - Ĥ) * l.n * abs(H - Ĥ)^(l.n - 1)
    end
    return dL
end

"""
    forward(l::Loss, y, data::EigData; kwargs...)
    backward(l::Loss, y, data::EigData; kwargs...)

Loss and its gradient with respect to the eigenvalues `y` for the reference eigenvalues of `data`. If `data` has
weights (`data.w`, from the `weights` dataset of the data file) and `l.data_weights`, every error |yᵢ - ŷᵢ|ⁿ is
multiplied by its weight, with the same normalization as without them: weights of one give the unweighted loss.
"""
forward(l::Loss, y, data::EigData; kwargs...) = forward(l, y, data.Es; data_w=use_data_weights(l, data) ? data.w : nothing, kwargs...)
backward(l::Loss, y, data::EigData; kwargs...) = backward(l, y, data.Es; data_w=use_data_weights(l, data) ? data.w : nothing, kwargs...)

"""
    use_data_weights(l::Loss, data::EigData) -> Bool

Whether the loss `l` applies the weights of `data` (`l.data_weights` and `data` has weights).
"""
use_data_weights(l::Loss, data::EigData) = l.data_weights && !isempty(data.w)

"""
    struct Regularization

A data structure that defines the regularization parameters used to penalize model complexity during optimization. Regularization is used to penalize large model parameters to avoid overfitting.

# Fields
- `b::Float64`: The barrier for the regularization term. Regularization is only applied if parameter values surpass this barrier.
- `λ::Float64`: The regularization coefficient (lambda), which controls the intensity of regularization. A higher value leads to stronger regularization.
- `n::Int64`: The norm type used for the regularization term, typically corresponding to L1 (`n=1`), L2 (`n=2`), or other norm types.
"""
struct Regularization
    b :: Float64
    λ :: Float64
    n :: Int64
end

"""
    Regularization([conf]; lambda=get_lambda(conf), barrier=get_barrier(conf), lreg=get_lreg(conf)) -> Regularization

Create a `Regularization` struct using configuration parameters from the provided configuration or default values.

# Arguments
- `conf`: A configuration object (optional). Default values are used if not provided.

# Returns
- A `Regularization` struct initialized with the provided or default configuration values for `barrier`, `lambda`, and `lreg`.
"""
function Regularization(conf=get_empty_config(); lambda=get_lambda(conf), barrier=get_barrier(conf), lreg=get_lreg(conf))
    return Regularization(barrier, lambda, lreg)
end

(R::Regularization)(x) = forward(R, x)

"""
    forward(R::Regularization, x::AbstractVector) -> Float64

Compute the regularization penalty for the given input `x` using the regularization parameters
defined in the `Regularization` struct.

# Arguments
- `R::Regularization`: A `Regularization` object.
- `x::AbstractVector`: The input (parameter) vector over which the regularization penalty is applied.

# Returns
- `Float64`: The total regularization penalty
"""
forward(R::Regularization, x) = R.λ * mapreduce(y -> abs(y) > R.b ? (abs(y)-R.b)^R.n : 0., +, x; init=0.)

"""
    backward(R::Regularization, x::AbstractVector) -> AbstractVector

Compute the gradient of the regularization penalty with respect to the input (parameter) vector `x`.

# Arguments
- `R::Regularization`: A `Regularization` object.
- `x::AbstractVector`: The input (parameter) vector for which the gradient of the regularization penalty is computed.

# Returns
- `AbstractVector`: A vector of the same size as `x`, where each element is the gradient of the penalty
  with respect to the corresponding element in `x`.
"""
backward(R::Regularization, x) = R.λ .* map(y -> abs(y) > R.b ? sign(y) * R.n * (abs(y)-R.b)^(R.n-1) : 0., x)

"""
    Losses(Nε_all, Nk_all, N_VBM_all, N_core_all, N_weight_all, systems, conf=get_empty_config(); weights=false, data_weights=true, kwargs...) -> Vector{Loss}

One `Loss` per structure with `Nε_all[i]` bands and `Nk_all[i]` k-points.

By default, every loss is the band and k-point weighted mean of |Δε|ⁿ with the weights `wE` and `wk` of the
`Optimizer` block (if they fit the structure, else ones), as in a single-loss fit. With the valence band maximum
`N_VBM_all[i]` of the eigenvalue data (`0 < N_VBM < Nε`), the options of the per-structure losses apply:

- `auto_band_weights`: band weights from the band edges instead of `wE` (1 up to a few bands above the gap, 0.1 above
  and for the `N_core_all[i]` lowest bands, the core bands);
- `band_edge_weight`: factor of the weights of the valence band maximum and conduction band minimum bands;
- `auto_kpoint_weights`: k-point weight 5 for the k-points of the band edges, 1 for the others (see `loss_weights!`);
- `gap_weight`: factor of the weights of the two band-gap eigenvalues.

`N_weight_all[i]` is the weight of the structure (`pc_weight` for primitive-cell systems; 1 for all structures with
`pc_only`), `systems[i]` its system, which sets the group of the energy offset (`offset_mode`). `weights` sets whether
`wE` and `wk` are used (else ones), `data_weights` whether the weights of the data are used (see `without_data_weights`).
"""
function Losses(Nε_all, Nk_all, N_VBM_all, N_core_all, N_weight_all, systems, conf=get_empty_config(); weights = false, data_weights = true,
                loss=get_loss(conf), offset_flag = get_offset(conf), offset_mode = get_offset_mode(conf), min_delta = get_min_delta(conf),
                gap_weight = get_gap_weight(conf), pc_only = get_pc_only(conf), weighted_offset = get_weighted_offset(conf),
                ls_weight = get_ls_weight(conf), auto_band_weights = get_auto_band_weights(conf),
                auto_kpoint_weights = get_auto_kpoint_weights(conf))
    N_strc = length(Nk_all)
    haskey(loss_to_n, uppercase(loss)) || error("Unknown loss '$loss'. Valid options are MAE and MSE.")
    n = loss_to_n[uppercase(loss)]
    Loss_vec = Vector{Loss}(undef, N_strc)
    for i in 1:N_strc
        Nε = Nε_all[i]
        Nk = Nk_all[i]
        pc_weight = pc_only ? 1.0 : Float64(N_weight_all[i])
        system = decide_system(systems[i], offset_mode)
        N_VBM = N_VBM_all[i]
        wE, wk = weights ? config_weights_or_ones(conf, Nε, Nk) : (ones(Nε), ones(Nk))
        band_edges = 0 < N_VBM < Nε
        if band_edges && auto_band_weights
            gap_width = ceil(Int, N_VBM/5)
            wE = fill(0.1, Nε)
            wE[1:min(N_VBM + 1 + gap_width, Nε)] .= 1
            N_core_all[i] > 0 && (wE[1:min(N_core_all[i], Nε)] .= 0.1)
        end
        if band_edges
            wE[N_VBM:N_VBM+1] .*= get_band_edge_weight(conf, wE)    # valence band maximum and conduction band minimum
            auto_kpoint_weights && (wk = ones(Nk))
        end
        Loss_vec[i] = Loss(wE, wk, sum(wE)*sum(wk), 1., n, 0., offset_flag, pc_weight, system, N_VBM, min_delta, gap_weight,
                           weighted_offset, ls_weight, data_weights, band_edges && auto_kpoint_weights)
    end
    return Loss_vec
end

"""
    decide_system(system, offset_mode)

Group of a structure of `system` that shares an energy offset: the system (`offset_mode = system`; a primitive-cell
system `<name>_PC` belongs to `<name>`), one group for all (`one`), or every structure itself (`individual`).
"""
function decide_system(system, offset_mode)
    if startswith(offset_mode, "s")
        result = is_pc_system(system) ? system[1:end-3] : system
    elseif startswith(offset_mode, "o")
        result = "one_system"
    elseif startswith(offset_mode, "i")
        result = "individual"
    else
        result = system
    end
    return result
end
