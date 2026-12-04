const loss_to_n = Dict{String, Int64}("MAE" => 1, "MSE" => 2)

"""
    struct Loss

A structure representing a (weighted) loss function for evaluating the difference between predicted and true values. The loss is calculated based on a given norm, with optional weights applied to the errors along the prediction and observation dimensions.

# Fields
- `wE::Vector{Float64}`: A vector of weights applied to the error terms along the `y` dimension (true values).
- `wk::Vector{Float64}`: A vector of weights applied to the error terms along the `ŷ` dimension (predicted values).
- `N::Float64`: Normalization factor, typically the product of the sums of `wE` and `wk`.
- `n::Int64`: The order of the norm used for the loss function (e.g., 1 for L1 norm, 2 for L2 norm, etc.).
- `data_weights::Bool`: whether the weights of the data (`weights` dataset of an HDF5 eigenvalue file, see `EigData`)
  multiply the errors.
- `offset::Float64`: default energy offset subtracted from the eigenvalue errors in `forward`/`backward` (the offsets
  fitted during an optimization are stored per system in `offsets`).
- `offset_flag::Bool`: whether an energy offset is subtracted from the eigenvalue errors at all (`offset` tag).
- `weighted_offset::Bool`: whether the offset of a structure is averaged with the band and k-point weights
  (`weighted_offset` tag).
- `offset_mode::String`: granularity of the offset (`offset_mode` tag: `system`, `one` or `individual`).
- `offsets::Dict{String, Float64}`: the fitted energy offsets per system (keys from [`decide_system`](@ref)).
"""
mutable struct Loss
    wE :: Vector{Float64}
    wk :: Vector{Float64}
    N :: Float64
    n :: Int64
    data_weights :: Bool
    offset :: Float64
    offset_flag :: Bool
    weighted_offset :: Bool
    offset_mode :: String
    offsets :: Dict{String, Float64}
end

function Loss(wE::Vector{Float64}, wk::Vector{Float64}, N, n::Int64, data_weights::Bool;
              offset::Float64=0.0, offset_flag::Bool=false, weighted_offset::Bool=true,
              offset_mode::String="system", offsets::Dict{String, Float64}=Dict{String, Float64}())
    return Loss(wE, wk, N, n, data_weights, offset, offset_flag, weighted_offset, offset_mode, offsets)
end

Loss(wE, wk, N, n; kwargs...) = Loss(wE, wk, N, n, true; kwargs...)
Loss(wE::Vector{Float64}, wk::Vector{Float64}, n::Int64; kwargs...) = Loss(wE, wk, sum(wE)*sum(wk), n; kwargs...)
Loss(n::Int64; kwargs...) = Loss(Float64[], Float64[], 0, n; kwargs...)

"""
    without_data_weights(l::Loss) -> Loss

The loss `l` without the weights of the data (e.g. for validation with `val_weights = false`), with its own (empty)
energy offsets: the validation offsets are refitted on the validation data.
"""
function without_data_weights(l::Loss)
    return Loss(l.wE, l.wk, l.N, l.n, false; offset=l.offset, offset_flag=l.offset_flag,
                weighted_offset=l.weighted_offset, offset_mode=l.offset_mode)
end

"""
    Loss(Nε, Nk; conf=get_empty_config(), loss=get_loss(conf), wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk))

Create a `Loss` object with band weights, k-point weights, and loss norm based on a given configuration.

# Arguments
- `Nε::Int64`: Number of energy bands (dimension of `wE`).
- `Nk::Int64`: Number of k-points (dimension of `wk`).
- `conf`: Configuration object (default: `get_empty_config()`). This is used to retrieve parameters for customizing the loss function.
- `loss`: A string that specifies the type of loss function. The default value is obtained from `get_loss(conf)`.
- `wE`: Vector of weights for the energy bands, defaulted to `get_band_weights(conf, Nε)`.
- `wk`: Vector of weights for the k-points, defaulted to `get_kpoint_weights(conf, Nk)`.

# Keyword Arguments
- `wE`: The band weights, used to scale the errors over energy bands (default provided by configuration).
- `wk`: The k-point weights, used to scale the errors over k-points (default provided by configuration).

# Returns
- A `Loss` object initialized with the appropriate band weights (`wE`), k-point weights (`wk`), normalization factor, and loss norm (`n`).
"""
function Loss(Nε, Nk, conf=get_empty_config(); loss=get_loss(conf), wE=get_band_weights(conf, Nε), wk=get_kpoint_weights(conf, Nk),
              offset_flag=get_offset(conf), weighted_offset=get_weighted_offset(conf), offset_mode=get_offset_mode(conf))
    haskey(loss_to_n, uppercase(loss)) || error("Unknown loss '$loss'. Valid options are MAE and MSE.")
    n = loss_to_n[uppercase(loss)]
    length(wE) == Nε || error("wE has $(length(wE)) entries, but the training data has $Nε bands.")
    length(wk) == Nk || error("wk has $(length(wk)) entries, but the training data has $Nk k-points.")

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
    return Loss(wE, wk, n; offset_flag=offset_flag, weighted_offset=weighted_offset, offset_mode=offset_mode)
end

Loss(conf=get_empty_config()) = Loss(loss_to_n[get_loss(conf)]; offset_flag=get_offset(conf),
                                     weighted_offset=get_weighted_offset(conf), offset_mode=get_offset_mode(conf))

(l::Loss)(y, ŷ; kwargs...) = forward(l, y, ŷ; kwargs...)

"""
    decide_system(system, offset_mode) -> String

The key under which the energy offset of a structure of `system` is stored for the `offset_mode`: with `system`, the
system name (a trailing `_PC` of a primitive-cell system is stripped, so that it shares the offset of its
supercells); with `one`, the single key `"one_system"` for all structures; with `individual`, `"individual"` (the
offset is then computed per structure on the fly, see [`calc_offset`](@ref)).
"""
function decide_system(system, offset_mode)
    if startswith(offset_mode, "s")
        result = endswith(system, "_PC") ? system[1:end-3] : system
    elseif startswith(offset_mode, "o")
        result = "one_system"
    elseif startswith(offset_mode, "i")
        result = "individual"
    else
        result = system
    end
    return result
end

"""
    individual_offset(l::Loss) -> Bool

Whether `l` computes the energy offset of every structure on the fly (`offset_mode = individual`).
"""
individual_offset(l::Loss) = startswith(l.offset_mode, "i")

"""
    calc_offset(l::Loss, data_Es, Es)

Energy offset (model minus reference) of one structure with reference eigenvalues `data_Es` and model eigenvalues
`Es`. If `l.weighted_offset` is true, the differences are averaged with the band weights `wE` and k-point weights
`wk`; otherwise it is the plain mean difference (also when the loss has no band or k-point weights).
"""
function calc_offset(l::Loss, data_Es, Es)
    (l.weighted_offset && !isempty(l.wE) && !isempty(l.wk)) || return mean(Es - data_Es)
    return 1/l.N * (l.wE' * (Es - data_Es) * l.wk)
end

"""
    offset_scalar(offset) -> Float64

An energy offset as a scalar `Float64`: the weighted [`calc_offset`](@ref) returns a 1×1 array (on a device a device
array), the unweighted one already a scalar.
"""
offset_scalar(offset::Number) = offset
offset_scalar(offset::AbstractArray) = Float64(only(vec(Array(offset))))

"""
    apply_offset(l::Loss, Δy, ŷ, y, offset, offset_flag)

The eigenvalue errors `Δy = y - ŷ` with the energy offset removed: without `offset_flag` (the `offset` tag), `Δy` is
returned unchanged. Otherwise, if the `offset_mode` of `l` is `individual`, the offset of the structure is computed
on the fly with [`calc_offset`](@ref); with `system` or `one`, the stored `offset` is subtracted.
"""
function apply_offset(l::Loss, Δy, ŷ, y, offset, offset_flag)
    offset_flag || return Δy
    if individual_offset(l)
        return Δy .- calc_offset(l, ŷ, y)
    end
    return Δy .- offset
end

"""
    structure_offset(l::Loss, system) -> Float64

The energy offset stored in `l.offsets` for the structures of `system` (key from [`decide_system`](@ref)), 0 if none is
stored yet; 0 if `l.offset_flag` is false. With `offset_mode = individual` the offset is computed per structure on the
fly and this value is not used.
"""
structure_offset(l::Loss, system) = l.offset_flag ? get(l.offsets, decide_system(system, l.offset_mode), 0.0) : 0.0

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
    forward(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag)

Compute the forward pass of the loss function given the true values `y` and the predicted values `ŷ`. With
`offset_flag` (the `offset` tag), a constant energy offset is subtracted from the errors first (see
[`apply_offset`](@ref)): the `offset` given here (per system, see [`structure_offset`](@ref)), or the offset computed
on the fly with `offset_mode = individual`.

# Arguments
- `l::Loss`: A `Loss` object which specifies how the loss is calculated.
- `y::AbstractArray`: The predicted for each band and k-point.
- `ŷ::AbstractArray`: The true values (ground truth) for each band and k-point.

# Returns
-`L::Float64`: The loss between `y` and `ŷ`.
"""
function forward(l::Loss, y, ŷ; offset = l.offset, offset_flag = l.offset_flag)
    Δy = apply_offset(l, y - ŷ, ŷ, y, offset, offset_flag)
    if isempty(l.wE) && isempty(l.wk)
        return mean(@. abs(Δy)^l.n)
    else
        L = @. abs(Δy)^l.n
        return 1/l.N * (l.wE' * L * l.wk)
    end
end

function forward(l::Loss, Hr::Vector{<:AbstractMatrix}, Ĥrs::Vector{<:AbstractMatrix})
    total_loss = mean([mean(@. abs(H - Ĥ)^l.n) for (H, Ĥ) in zip(Hr, Ĥrs)])
    return total_loss 
end

"""
    backward(l::Loss, y, ŷ; offset=l.offset, offset_flag=l.offset_flag)

Compute the gradient of the loss function with respect to the predicted values `ŷ`. The energy offset (see
[`forward`](@ref)) enters as a constant: with `offset_mode = system` or `one` it is the stored, frozen offset; with
`offset_mode = individual` it is refitted in every forward pass but not differentiated here. For `loss = MSE` this
is exact also in the individual mode (the weighted mean is an orthogonal projection), for MAE, or when the data have
weights (`weights` dataset), it is an approximation.

# Arguments
- `l::Loss`: A `Loss` object which specifies how the loss is calculated.
- `y::AbstractVector`: The predicted for each band and k-point.
- `ŷ::AbstractVector`: The true values (ground truth) for each band and k-point.

# Returns
- `dL::AbstractArray`: The gradient of the loss with respect to the predicted values `y`.
"""
function backward(l::Loss, y, ŷ; offset = l.offset, offset_flag = l.offset_flag)
    Δy = apply_offset(l, y - ŷ, ŷ, y, offset, offset_flag)
    if isempty(l.wE) && isempty(l.wk)
        N = length(y)
        return @. 1/N * sign(Δy) * l.n * abs(Δy)^(l.n - 1)
    else
        return @. 1/l.N * sign(Δy) * l.wk' * l.wE * l.n * abs(Δy)^(l.n - 1)
    end
end

function backward(l::Loss, Hr::Vector{<:AbstractMatrix}, Ĥrs::Vector{<:AbstractMatrix})
    N = sum([length(H) for H in Hr])
    dL = map(zip(Hr, Ĥrs)) do (H, Ĥ)
        @. 1/N * sign(H - Ĥ) * l.n * abs(H - Ĥ)^(l.n - 1)
    end
    return dL
end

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
    forward(l::Loss, y, data::EigData; offset=l.offset, offset_flag=l.offset_flag)
    backward(l::Loss, y, data::EigData; offset=l.offset, offset_flag=l.offset_flag)

Loss and its gradient with respect to the eigenvalues `y` for the reference eigenvalues of `data`. If `data` has
weights (`data.w`, from the `weights` dataset of the data file) and `l.data_weights`, every error |yᵢ - ŷᵢ|ⁿ is
multiplied by its weight, with the same normalization as without them (the number of eigenvalues, or Σ wE ⋅ Σ wk with
band and k-point weights): weights of one give the unweighted loss. With `offset_flag` (the `offset` tag), a constant
energy offset is subtracted from the errors first (see [`apply_offset`](@ref)).
"""
function forward(l::Loss, y, data::EigData; offset = l.offset, offset_flag = l.offset_flag)
    use_data_weights(l, data) || return forward(l, y, data.Es; offset=offset, offset_flag=offset_flag)
    Δy = apply_offset(l, y - data.Es, data.Es, y, offset, offset_flag)
    L = @. abs(Δy)^l.n * data.w
    return isempty(l.wE) && isempty(l.wk) ? sum(L) / length(L) : 1/l.N * (l.wE' * L * l.wk)
end

function backward(l::Loss, y, data::EigData; offset = l.offset, offset_flag = l.offset_flag)
    dL = backward(l, y, data.Es; offset=offset, offset_flag=offset_flag)
    use_data_weights(l, data) && (dL .*= data.w)
    return dL
end

"""
    use_data_weights(l::Loss, data::EigData) -> Bool

Whether the loss `l` applies the weights of `data` (`l.data_weights` and `data` has weights).
"""
use_data_weights(l::Loss, data::EigData) = l.data_weights && !isempty(data.w)
