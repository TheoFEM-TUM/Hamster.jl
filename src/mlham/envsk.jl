# Environment-dependent Slater-Koster model (EnvSK, `method = envsk` in the ML block): a covariant correction of the TB
# model that is linear in its parameters.
#
# Every TB parameter v of a bond p = (i, j, R) of the geometry tensor gets an environment-dependent correction,
#   H_p → H_p + Σ_v h_vp ΔV_vp,    ΔV_vp = Σ_n u[n, v] φ_n(p),
# with the angular parts h_vp of the geometry tensor (so the correction transforms like the TB matrix elements) and
# features φ that are invariant under rotations and symmetric under the exchange of the two atoms (H stays Hermitian).
# u = V w is the absolute form of the relative scaling V_v (1 + Σ_n w[n, v] φ_n); it keeps the model independent of the
# TB parameters. The feature blocks:
#   coordination: deviations x_i = (D_i - D_i^ref) / D̄ of the smooth coordination numbers D_i^X = Σ_(k ∈ X) g(r_ik),
#     g(r) = (1 - (r/rc)²)², of both atoms from the reference structure, as S_X = x_P + x_Q, x_P - x_Q (pairs of
#     different types; P is the atom of lower type), A_X = (x_P - x_Q)² and S_X S_Y;
#   radial: cubic B-splines of the bond length (corrections of the distance dependence of every TB parameter);
#   angular: bond-centred sums T_i^(l,X) = Σ_(k ∈ X, k ≠ j) g(r_ik) P_l(cos θ_jik) at both atoms (bond angles such as
#     octahedral tilts), as T_P + T_Q and T_P - T_Q;
#   kernel: Gaussian kernels exp(-|ψ_p - ψ_m|² / (2σ² dim ψ)) of the pair descriptor ψ = (D_P, D_Q, T_P, T_Q, r) / scale
#     against reference environments ψ_m of the same species pair (farthest-point sampling of the training bonds).
# The crystal field (envsk_cf) adds onsite blocks of every atom from the arrangement of its neighbors j (radial functions
# R_m(r) = (1 - r/rc)^(2+m)): s-p mixing Σ_j V_ij (u ⋅ d̂) (dipole), p-p splitting Σ_j Q_ij ((u ⋅ d̂)(u' ⋅ d̂) - u ⋅ u'/3)
# (quadrupole) and, with envsk_cf_monopole, shifts of the s and p levels Σ_j M_ij, each linear in coefficients per
# radial function and species pair. The structures of a Hamster run are fixed, so all features are computed once.

"""
    EnvSKSettings

Settings of the EnvSK model from the ML block: cutoff `rc` of the environment, feature blocks (`coord`, `nrad` radial
B-splines, `nang` maximum angular degree, `nkern` kernel points per species pair and their width `ksigma`) and the
crystal field (`cf`, `cf_nradial` radial functions, `cf_monopole`).
"""
struct EnvSKSettings
    rc :: Float64
    coord :: Bool
    nrad :: Int64
    nang :: Int64
    nkern :: Int64
    ksigma :: Float64
    cf :: Bool
    cf_nradial :: Int64
    cf_monopole :: Bool
end

EnvSKSettings(conf::Config) = EnvSKSettings(get_ml_rcut(conf), get_ml_envsk_coordination(conf), get_ml_envsk_radial(conf),
    get_ml_envsk_angular(conf), get_ml_envsk_kernel(conf), get_ml_envsk_kernel_sigma(conf), get_ml_envsk_cf(conf),
    get_ml_envsk_cf_nradial(conf), get_ml_envsk_cf_monopole(conf))

"""
    EnvSKBasis

The part of an EnvSK model that the validation set and evaluation runs take from the training (or loaded) model: the
atom types `species`, the range `rlo` … `rhi` of the radial B-splines and the kernel points (scaled descriptors
`kpoints`, their species pairs `ktypes` with the lower type first, the scale `kscale` of the descriptor and the width
`ksigma`).
"""
struct EnvSKBasis
    species :: Vector{UInt8}
    rlo :: Float64
    rhi :: Float64
    kpoints :: Matrix{Float64}
    ktypes :: Matrix{UInt8}
    kscale :: Vector{Float64}
    ksigma :: Float64
end

"""
    EnvSKStructure

Precomputed data of one structure: the bond of every nonzero of the geometry tensor `bonds[v, R]` (0 for onsite
entries), the number of bonds, their features `Φ` (features × bonds), the crystal-field entries of the onsite block
(`cf_i`, `cf_j`, coefficient `cf_c`, value `cf_val`) and the index `R0` of the zero lattice vector.
"""
struct EnvSKStructure
    bonds :: Matrix{Vector{Int32}}
    nbonds :: Int64
    Φ :: Matrix{Float64}
    cf_i :: Vector{Int32}
    cf_j :: Vector{Int32}
    cf_c :: Vector{Int32}
    cf_val :: Vector{Float64}
    R0 :: Int64
end

"""
    EnvSKModel

Environment-dependent Slater-Koster model (`method = envsk` in the ML block), see the docs page of the model.

# Fields
- `params`: weights `u` (features × TB parameters, column-major) followed by the crystal-field coefficients.
- `layout`: number of features of the coordination, radial, angular and kernel blocks.
- `tb`: the TB model (geometry tensor and parameter labels).
- `basis`: species, radial range and kernel points ([`EnvSKBasis`](@ref Hamster.EnvSKBasis)).
- `settings`: settings of the ML block ([`EnvSKSettings`](@ref Hamster.EnvSKSettings)).
- `strcs`: precomputed data of every structure ([`EnvSKStructure`](@ref Hamster.EnvSKStructure)).
- `update`: whether the parameters are fitted.
"""
mutable struct EnvSKModel{T}
    params :: Vector{Float64}
    layout :: Vector{Int64}
    tb :: T
    basis :: EnvSKBasis
    settings :: EnvSKSettings
    strcs :: Vector{EnvSKStructure}
    update :: Bool
end

envsk_nfeatures(m::EnvSKModel) = sum(m.layout)
envsk_ntb(m::EnvSKModel) = length(m.tb.params)
envsk_nweights(m::EnvSKModel) = envsk_nfeatures(m) * envsk_ntb(m)
envsk_weights(m::EnvSKModel) = reshape(view(m.params, 1:envsk_nweights(m)), envsk_nfeatures(m), envsk_ntb(m))
envsk_cf_params(m::EnvSKModel) = view(m.params, envsk_nweights(m)+1:length(m.params))

envsk_ncoord(nsp) = 3nsp + nsp * (nsp + 1) ÷ 2
envsk_ndesc(nsp, nang) = 2nsp + 2nang * nsp + 1
envsk_ncf(nsp, st::EnvSKSettings) = st.cf ? 2 * (st.cf_nradial + (st.cf_monopole ? st.cf_nradial : 0)) * nsp^2 : 0

"""
    envsk_layout(nsp, settings, nkernel)

Number of features of the coordination, radial, angular and kernel blocks for `nsp` species and `nkernel` kernel points.
"""
envsk_layout(nsp, st::EnvSKSettings, nkernel) = [st.coord ? envsk_ncoord(nsp) : 0, st.nrad, 2st.nang * nsp, nkernel]

"""
    envsk_g(r, rc)

Smooth cutoff `g(r) = (1 - (r/rc)²)²` of the coordination numbers and angular sums.
"""
envsk_g(r, rc) = r ≥ rc ? 0.0 : (1 - (r / rc)^2)^2

"""
    envsk_bspline3(t)

Uniform cubic B-spline on the knots 0, 1, 2, 3, 4.
"""
function envsk_bspline3(t)
    t < 0 && return 0.0
    t < 1 && return t^3 / 6
    t < 2 && return (-3t^3 + 12t^2 - 12t + 4) / 6
    t < 3 && return (3t^3 - 24t^2 + 60t - 44) / 6
    t < 4 && return (4 - t)^3 / 6
    return 0.0
end

"""
    envsk_neighbors(positions, lattice, rc)

Neighbors of every atom closer than `rc` at the `positions` (vectors of all atoms): a vector (per atom) of
(neighbor, bond vector) pairs. The translations and the point grid are built for these positions (not those of the
structure, which are built for the reference positions and the cutoff of the TB model), so that no neighbor is missed
in distorted structures.
"""
function envsk_neighbors(positions, lattice, rc)
    X = reduce(hcat, positions)
    Rs = get_translation_vectors(X, lattice, rcut=rc)
    Ts = frac_to_cart(Rs, lattice)
    TRs = [SVector{3, Float64}(T) for T in eachcol(Ts)]
    R0 = findR0(Rs)
    grid = PointGrid(X, Ts, grid_size=rc)
    nbrs = [Tuple{Int32, SVector{3, Float64}}[] for _ in positions]
    tforeach(grid_cell_chunks(grid)) do chunk
        for (grid_point, inds) in chunk, iion in inds, nn_grid_point in nn_grid_points(grid_point, grid.dictR),
            (jion, R) in grid.dictR[nn_grid_point]
            iion == jion && R == R0 && continue
            d = apply_pbc(positions[jion], TRs[R]) - positions[iion]
            norm(d) < rc && push!(nbrs[iion], (Int32(jion), d))
        end
    end
    return nbrs
end

# coordination numbers D[X, i] from the neighbor lists
function envsk_coordination(nbrs, species, nsp, rc)
    D = zeros(nsp, length(nbrs))
    for (i, list) in enumerate(nbrs), (k, d) in list
        D[species[k], i] += envsk_g(norm(d), rc)
    end
    return D
end

# angular sums T[(l-1) nsp + X] at an atom with neighbors `list` around its bond `d1` (without the partner of the bond)
function envsk_angular_sums!(T, list, d1, species, nsp, nang, rc)
    fill!(T, 0)
    u1 = d1 / norm(d1)
    for (k, d2) in list
        norm(d2 - d1) < 1e-6 && continue
        r2 = norm(d2)
        g = envsk_g(r2, rc)
        g == 0 && continue
        c = dot(u1, d2) / r2
        X = species[k]
        p0, p1 = 1.0, c
        for l in 1:nang
            l > 1 && ((p0, p1) = (p1, ((2l - 1) * c * p1 - (l - 1) * p0) / l))
            T[(l-1)*nsp+X] += g * p1
        end
    end
    return T
end

"""
    EnvSKGeometry

Geometry of the bonds of one structure, from which the features follow: bonds (atoms `bi`, `bj`, lengths `r`), the map
from the nonzeros of the geometry tensor to the bonds, coordination numbers `D` and their deviations `x` from the
reference structure, angular sums `T` (at both atoms of every bond), the neighbor lists and the atom types.
"""
struct EnvSKGeometry
    bi :: Vector{Int32}
    bj :: Vector{Int32}
    r :: Vector{Float64}
    bonds :: Matrix{Vector{Int32}}
    D :: Matrix{Float64}
    x :: Matrix{Float64}
    T :: Array{Float64, 3}
    nbrs :: Vector{Vector{Tuple{Int32, SVector{3, Float64}}}}
    types :: Vector{UInt8}
    species :: Vector{Int64}
end

"""
    envsk_geometry(strc, basis, hs, species_types, st)

Bonds of the geometry tensor `hs` of the structure `strc` (onsite entries excluded) and the environment of their atoms
(distorted positions `pos - dist`; reference coordination from `pos`).
"""
function envsk_geometry(strc::Structure, basis::Basis, hs, species_types, st::EnvSKSettings)
    nsp = length(species_types)
    types = get_ion_types(strc.ions)
    species = map(types) do t
        X = findfirst(==(t), species_types)
        isnothing(X) && error("EnvSK model: no parameters for $(number_to_element(t)) (species of the fit: " *
                              "$(join(number_to_element.(species_types), ", "))).")
        X
    end
    x_ref = [SVector{3, Float64}(ion.pos) for ion in strc.ions]
    x_dist = [SVector{3, Float64}(ion.pos - ion.dist) for ion in strc.ions]
    nbrs = envsk_neighbors(x_dist, strc.lattice, st.rc)
    D = envsk_coordination(nbrs, species, nsp, st.rc)
    Dref = envsk_coordination(envsk_neighbors(x_ref, strc.lattice, st.rc), species, nsp, st.rc)
    Dscale = [max(1.0, sum(view(Dref, X, :)) / length(types)) for X in 1:nsp]
    x = (D .- Dref) ./ Dscale

    ion_of_orbital = Int32[iion for iion in eachindex(basis.orbitals) for _ in basis.orbitals[iion]]
    R0 = findR0(strc.Rs)
    lookup = Dict{NTuple{3, Int32}, Int32}()
    bi = Int32[]; bj = Int32[]; bR = Int32[]
    bonds = Matrix{Vector{Int32}}(undef, size(hs))
    for R in axes(hs, 2), v in axes(hs, 1)
        h = hs[v, R]
        b = zeros(Int32, nnz(h))
        rows = rowvals(h)
        for col in axes(h, 2), k in nzrange(h, col)
            i, j = ion_of_orbital[rows[k]], ion_of_orbital[col]
            i == j && R == R0 && continue
            b[k] = get!(lookup, (i, j, Int32(R))) do
                push!(bi, i); push!(bj, j); push!(bR, R)
                Int32(length(bi))
            end
        end
        bonds[v, R] = b
    end
    Ts = frac_to_cart(strc.Rs, strc.lattice)
    dvec = [apply_pbc(x_dist[bj[b]], SVector{3, Float64}(view(Ts, :, bR[b]))) - x_dist[bi[b]] for b in eachindex(bi)]
    T = zeros(st.nang * nsp, 2, length(bi))
    if st.nang > 0
        tforeach(eachindex(bi)) do b
            envsk_angular_sums!(view(T, :, 1, b), nbrs[bi[b]], dvec[b], species, nsp, st.nang, st.rc)
            envsk_angular_sums!(view(T, :, 2, b), nbrs[bj[b]], -dvec[b], species, nsp, st.nang, st.rc)
        end
    end
    return EnvSKGeometry(bi, bj, norm.(dvec), bonds, D, x, T, nbrs, types, species)
end

"""
    envsk_descriptor!(ψ, geo, b, i_first)

Unscaled kernel descriptor `(D_A, D_B, T_A, T_B, r)` of bond `b`, with `A` the first atom of the bond (`i_first`) or the
second.
"""
function envsk_descriptor!(ψ, geo::EnvSKGeometry, b, i_first::Bool)
    nsp = size(geo.D, 1); na = size(geo.T, 1)
    A, B = i_first ? (geo.bi[b], geo.bj[b]) : (geo.bj[b], geo.bi[b])
    sA, sB = i_first ? (1, 2) : (2, 1)
    for X in 1:nsp
        ψ[X] = geo.D[X, A]; ψ[nsp+X] = geo.D[X, B]
    end
    for n in 1:na
        ψ[2nsp+n] = geo.T[n, sA, b]; ψ[2nsp+na+n] = geo.T[n, sB, b]
    end
    ψ[end] = geo.r[b]
    return ψ
end

# species pair (lower type first) of bond b
envsk_pair(geo::EnvSKGeometry, b) = (t = (geo.types[geo.bi[b]], geo.types[geo.bj[b]]); (min(t...), max(t...)))

"""
    envsk_features(geo, basis, st, layout)

Features (features × bonds) of the bonds of `geo`: coordination, radial, angular and kernel blocks (see `layout`).
"""
function envsk_features(geo::EnvSKGeometry, basis::EnvSKBasis, st::EnvSKSettings, layout)
    nsp = length(basis.species); na = size(geo.T, 1)
    nb = length(geo.bi)
    Φ = zeros(sum(layout), nb)
    o_rad, o_ang, o_kern = layout[1], layout[1] + layout[2], layout[1] + layout[2] + layout[3]
    h = st.nrad > 3 ? (basis.rhi - basis.rlo) / (st.nrad - 3) : 1.0
    classes = [(basis.ktypes[1, m], basis.ktypes[2, m]) for m in axes(basis.ktypes, 2)]
    nd = envsk_ndesc(nsp, st.nang); γ = 1 / (2 * basis.ksigma^2 * nd)
    tforeach(chunks(1:nb, n=4 * Threads.nthreads())) do bs
        ψa = zeros(nd); ψb = zeros(nd)
        for b in bs
            i, j = geo.bi[b], geo.bj[b]
            ti, tj = geo.types[i], geo.types[j]
            i_first = ti ≤ tj; hetero = ti ≠ tj
            P, Q = i_first ? (i, j) : (j, i)
            if st.coord
                n = 0
                for X in 1:nsp
                    n += 1; Φ[n, b] = geo.x[X, P] + geo.x[X, Q]
                end
                for X in 1:nsp
                    n += 1; Φ[n, b] = hetero ? geo.x[X, P] - geo.x[X, Q] : 0.0
                end
                for X in 1:nsp
                    n += 1; Φ[n, b] = (geo.x[X, P] - geo.x[X, Q])^2
                end
                for X in 1:nsp, Y in X:nsp
                    n += 1; Φ[n, b] = (geo.x[X, P] + geo.x[X, Q]) * (geo.x[Y, P] + geo.x[Y, Q])
                end
            end
            for k in 1:st.nrad
                Φ[o_rad+k, b] = envsk_bspline3((geo.r[b] - basis.rlo) / h + 4 - k)
            end
            sP, sQ = i_first ? (1, 2) : (2, 1)
            for n in 1:na
                Φ[o_ang+n, b] = geo.T[n, sP, b] + geo.T[n, sQ, b]
                Φ[o_ang+na+n, b] = hetero ? geo.T[n, sP, b] - geo.T[n, sQ, b] : 0.0
            end
            layout[4] == 0 && continue
            c = envsk_pair(geo, b)
            envsk_descriptor!(ψa, geo, b, i_first); ψa ./= basis.kscale
            hetero || (envsk_descriptor!(ψb, geo, b, !i_first); ψb ./= basis.kscale)
            for m in eachindex(classes)
                classes[m] == c || continue
                Pm = view(basis.kpoints, :, m)
                k = exp(-γ * sum(abs2, ψa - Pm))
                hetero || (k = (k + exp(-γ * sum(abs2, ψb - Pm))) / 2)
                Φ[o_kern+m, b] = k
            end
        end
    end
    return Φ
end

"""
    envsk_select_kernel_points(geos, nsp, st, comm)

Kernel points of the training structures `geos` (all MPI ranks of `comm`): the scale of every descriptor component (its
standard deviation over all bonds) and up to `nkern` points per species pair by farthest-point sampling, first on every
rank, then over the points of all ranks. Returns the scaled points, their species pairs and the scale.
"""
function envsk_select_kernel_points(geos, nsp, st::EnvSKSettings, comm)
    nd = envsk_ndesc(nsp, st.nang)
    cands = Dict{Tuple{UInt8, UInt8}, Vector{Vector{Float64}}}()
    for geo in geos, b in eachindex(geo.bi)
        c = envsk_pair(geo, b)
        i_first = geo.types[geo.bi[b]] ≤ geo.types[geo.bj[b]]
        push!(get!(cands, c, Vector{Float64}[]), envsk_descriptor!(zeros(nd), geo, b, i_first))
    end
    n = sum(length, values(cands), init=0)
    s1 = sum((ψ for list in values(cands) for ψ in list), init=zeros(nd))
    s2 = sum((ψ .^ 2 for list in values(cands) for ψ in list), init=zeros(nd))
    n = MPI.Allreduce(n, +, comm); s1 = MPI.Allreduce(s1, +, comm); s2 = MPI.Allreduce(s2, +, comm)
    n > 0 || error("EnvSK model: no bonds for the kernel points (envsk_kernel).")
    σ = sqrt.(max.(s2 ./ n .- (s1 ./ n) .^ 2, 0.0))
    scale = [s > 1e-8 ? s : 1.0 for s in σ]
    local_points = Dict(c => envsk_farthest_points([ψ ./ scale for ψ in list], st.nkern) for (c, list) in cands)
    all_points = MPI.gather(local_points, comm, root=0)
    selected = nothing
    if MPI.Comm_rank(comm) == 0
        merged = Dict{Tuple{UInt8, UInt8}, Vector{Vector{Float64}}}()
        for pts in all_points, (c, list) in pts
            append!(get!(merged, c, Vector{Float64}[]), list)
        end
        points = Vector{Float64}[]; types = Vector{UInt8}[]
        for c in sort(collect(keys(merged)))
            for ψ in envsk_farthest_points(merged[c], st.nkern)
                push!(points, ψ); push!(types, [c[1], c[2]])
            end
        end
        selected = (reduce(hcat, points), reduce(hcat, types))
    end
    points, types = MPI.bcast(selected, 0, comm)
    return points, types, scale
end

"""
    envsk_farthest_points(points, M)

Up to `M` of the `points` by farthest-point sampling, starting at the point nearest to their mean.
"""
function envsk_farthest_points(points, M)
    isempty(points) && return points
    μ = sum(points) / length(points)
    dmin = [sum(abs2, p - μ) for p in points]
    k = argmin(dmin)
    fill!(dmin, Inf)
    selected = Vector{Float64}[]
    for _ in 1:M
        push!(selected, points[k])
        for q in eachindex(points)
            dmin[q] = min(dmin[q], sum(abs2, points[q] - points[k]))
        end
        k = argmax(dmin)
        dmin[k] < 1e-12 && break
    end
    return selected
end

"""
    envsk_cf_entries(geo, basis_orbitals, nsp, st)

Crystal-field entries of the onsite blocks: rows, columns, coefficients and values of `Σ_c θ_c A_c` (coefficients in the
layout dipole, quadrupole, s monopole, p monopole, each radial function × neighbor species × center species).
"""
function envsk_cf_entries(geo::EnvSKGeometry, orbitals, nsp, st::EnvSKSettings)
    ci = Int32[]; cj = Int32[]; cc = Int32[]; cv = Float64[]
    st.cf || return ci, cj, cc, cv
    nr = st.cf_nradial; nm = st.cf_monopole ? nr : 0
    o_q, o_ms, o_mp = nr * nsp^2, 2nr * nsp^2, (2nr + nm) * nsp^2
    index(o, n1, m, sj, si) = o + m + 1 + n1 * ((sj - 1) + nsp * (si - 1))
    offset = 0
    for (i, orbs) in enumerate(orbitals)
        S = [k for (k, o) in enumerate(orbs) if o.type isa s]
        P = [k for (k, o) in enumerate(orbs) if o.type.l == 1]
        for k in P
            (orbs[k].type isa Union{px, py, pz} && orbs[k].axis ≈ SVector(0.0, 0.0, 1.0)) ||
                error("envsk_cf needs p orbitals px, py and pz with the default axes.")
        end
        ax = [get_sym_axis(orbs[k].type) for k in P]
        entries = Dict{NTuple{3, Int32}, Float64}()
        add!(a, b, c, val) = (key = (Int32(offset + a), Int32(offset + b), Int32(c)); entries[key] = get(entries, key, 0.0) + val)
        si = geo.species[i]
        for (j, d) in geo.nbrs[i]
            r = norm(d); n̂ = d / r; sj = geo.species[j]
            for m in 0:nr-1
                Rm = (1 - r / st.rc)^(2 + m)
                for (ku, pu) in enumerate(P)
                    cu = dot(ax[ku], n̂)
                    for sx in S
                        add!(sx, pu, index(0, nr, m, sj, si), Rm * cu); add!(pu, sx, index(0, nr, m, sj, si), Rm * cu)
                    end
                    for (kv, pv) in enumerate(P)
                        add!(pu, pv, index(o_q, nr, m, sj, si), Rm * (cu * dot(ax[kv], n̂) - dot(ax[ku], ax[kv]) / 3))
                    end
                end
                m < nm || continue
                for sx in S
                    add!(sx, sx, index(o_ms, nm, m, sj, si), Rm)
                end
                for pu in P
                    add!(pu, pu, index(o_mp, nm, m, sj, si), Rm)
                end
            end
        end
        for ((a, b, c), val) in entries
            val == 0 && continue
            push!(ci, a); push!(cj, b); push!(cc, c); push!(cv, val)
        end
        offset += length(orbs)
    end
    return ci, cj, cc, cv
end

"""
    EnvSKModel(strcs, bases, tb, comm, conf; basis=nothing, update=get_ml_update(conf), rank=0, nranks=1, label="",
               write_summary=true)

Build the EnvSK model of the structures `strcs` for the TB model `tb`. `basis` ([`EnvSKBasis`](@ref Hamster.EnvSKBasis))
is that of another model, e.g. of the training set for the validation set; otherwise it is read from the parameter file
(`init_params` of the ML block, or the model file with `load_model`) or built from the structures (species of all MPI
ranks, radial range from the shortest bond, kernel points by farthest-point sampling). The parameters are zero or read
from the parameter file.
"""
function EnvSKModel(strcs::Vector{<:Structure}, bases::Vector{<:Basis}, tb, comm, conf=get_empty_config();
                    basis=nothing, update=get_ml_update(conf), rank=0, nranks=1, label="", write_summary=true)
    check_envsk_settings(conf)
    st = EnvSKSettings(conf)
    file = envsk_parameter_file(conf)
    stored = isnothing(file) ? nothing : read_envsk_params(file...)
    isnothing(basis) && !isnothing(stored) && (basis = stored.basis)

    species = if isnothing(basis)
        local_types = unique(UInt8[t for strc in strcs for t in get_ion_types(strc.ions)])
        all_types = MPI.gather(local_types, comm, root=0)
        MPI.bcast(MPI.Comm_rank(comm) == 0 ? sort(unique(reduce(vcat, all_types))) : nothing, 0, comm)
    else
        basis.species
    end
    nsp = length(species)
    geos = [envsk_geometry(strcs[n], bases[n], tb.hs[n], species, st) for n in eachindex(strcs)]

    if isnothing(basis)
        rmin = MPI.Allreduce(minimum((minimum(g.r, init=Inf) for g in geos), init=Inf), min, comm)
        rlo = isfinite(rmin) ? max(0.0, floor(10 * (rmin - 0.3)) / 10) : 0.0
        rhi = get_rcut(conf) + max(get_rcut_tol(conf), 0.0)
        nd = envsk_ndesc(nsp, st.nang)
        kpoints, ktypes, kscale = st.nkern > 0 ? envsk_select_kernel_points(geos, nsp, st, comm) :
                                                 (zeros(nd, 0), zeros(UInt8, 2, 0), ones(nd))
        basis = EnvSKBasis(species, rlo, rhi, kpoints, UInt8.(ktypes), kscale, st.ksigma)
    end
    st.nkern > 0 || size(basis.kpoints, 2) == 0 ||
        error("The EnvSK parameters contain kernel points: set envsk_kernel > 0 in the ML block.")
    layout = envsk_layout(nsp, st, size(basis.kpoints, 2))

    data = map(eachindex(geos)) do n
        Φ = envsk_features(geos[n], basis, st, layout)
        ci, cj, cc, cv = envsk_cf_entries(geos[n], bases[n].orbitals, nsp, st)
        EnvSKStructure(geos[n].bonds, length(geos[n].bi), Φ, ci, cj, cc, cv, findR0(strcs[n].Rs))
    end
    params = zeros(sum(layout) * length(tb.params) + envsk_ncf(nsp, st))
    model = EnvSKModel(params, layout, tb, basis, st, data, update)
    isnothing(stored) || set_envsk_params!(model, stored)
    write_summary && write_model_summary(model, strcs, comm, conf, rank=rank, label=label)
    return model
end

"""
    check_envsk_settings(conf)

Throw an error for settings of the ML block that the EnvSK model can not use, and warn about kernel-model tags, which it
ignores.
"""
function check_envsk_settings(conf)
    get_ml_mode(conf) == "expand" && error("mode = expand is not available for method = envsk.")
    get_ml_sim_mat(conf) && error("sim_mat is a setting of the kernel model, not of method = envsk.")
    get_ml_envsk_radial(conf) == 0 || get_ml_envsk_radial(conf) ≥ 4 || error("envsk_radial needs at least 4 B-splines.")
    st = EnvSKSettings(conf)
    (st.coord || st.nrad > 0 || st.nang > 0 || st.nkern > 0 || st.cf) ||
        error("The EnvSK model has no features: set envsk_coordination, envsk_radial, envsk_angular, envsk_kernel or envsk_cf.")
    ignored = [tag for tag in ENVSK_IGNORED_TAGS if conf(tag, "ML") ≠ "default"]
    isempty(ignored) || @warn "method = envsk ignores the kernel-model tags $(join(ignored, ", ")) of the ML block."
    return nothing
end

"""
    ENVSK_IGNORED_TAGS

Tags of the ML block that only apply to the kernel model (`method = kernel`).
"""
const ENVSK_IGNORED_TAGS = ["npoints", "ncluster", "sampling", "env_scale", "strc_scale", "sim_params", "apply_distortion",
                            "apply_distance_distortion", "apply_orthogonality", "key_dims", "sim_tol"]

"""
    ENVSK_HEADER_TAGS

Tags of the ML block that define an EnvSK model, stored in its parameter file (see [`apply_envsk_settings!`](@ref)).
"""
const ENVSK_HEADER_TAGS = ["rcut", "envsk_coordination", "envsk_radial", "envsk_angular", "envsk_kernel",
                           "envsk_kernel_sigma", "envsk_cf", "envsk_cf_nradial", "envsk_cf_monopole"]

"""
    envsk_parameter_file(conf)

The file and HDF5 group of stored EnvSK parameters: the model file with `load_model`, the file `init_params` of the ML
block (with or without `.h5`), or `nothing`.
"""
function envsk_parameter_file(conf)
    get_load_model(conf) && return (get_model_file(conf), "model/envsk")
    initas = get_ml_init_params(conf)
    value = lowercase(strip(initas))
    value ∈ ("zeros", "zero", "z") && return nothing
    value ∈ ("ones", "one", "o", "rand", "random", "r") &&
        error("init_params = $initas: the EnvSK model starts at zero (zeros) or from a parameter file.")
    isfile(initas) && return (initas, "/")
    isfile(initas * ".h5") && return (initas * ".h5", "/")
    error("init_params = $initas: no such EnvSK parameter file.")
end

"""
    apply_envsk_settings!(conf)

Use a fitted EnvSK model with the settings it was fitted with: the settings of `ENVSK_HEADER_TAGS` stored in the
parameter file `init_params` that are not set in the ML block are taken from the file; settings that are set and differ
raise an error.
"""
function apply_envsk_settings!(conf)
    get_load_model(conf) && return nothing
    file = envsk_parameter_file(conf)
    isnothing(file) && return nothing
    settings = h5open(file[1], "r") do f
        g = (file[2] == "/" ? f : f[file[2]])["settings"]
        Dict(key => read(g[key]) for key in keys(g))
    end
    for key in ENVSK_HEADER_TAGS
        haskey(settings, key) || continue
        if conf(key, "ML") == "default"
            set_value!(conf, key, "ML", settings[key])
        else
            value = getfield(@__MODULE__, Symbol("get_ml_", key))(conf)
            same_ml_setting(value, settings[key]) ||
                error("The EnvSK model in $(file[1]) was fitted with $key = $(settings[key]), but $key = $value in the " *
                      "ML block. Remove $key from the ML block to use the value of the file.")
        end
    end
    return nothing
end

"""
    envsk_setting_values(st)

Values of the settings `st` in the order of `ENVSK_HEADER_TAGS`.
"""
envsk_setting_values(st::EnvSKSettings) = [st.rc, st.coord, st.nrad, st.nang, st.nkern, st.ksigma, st.cf, st.cf_nradial,
                                           st.cf_monopole]

"""
    write_envsk_params(group, model)

Write the parameters of the EnvSK `model` to the HDF5 `group`: weights with the labels of their TB parameters, feature
layout, crystal-field coefficients, basis ([`EnvSKBasis`](@ref Hamster.EnvSKBasis)) and the settings of
`ENVSK_HEADER_TAGS`.
"""
function write_envsk_params(group, model::EnvSKModel)
    group["u"] = Matrix(envsk_weights(model))
    group["tb_labels"] = string.(model.tb.param_labels)
    group["layout"] = model.layout
    group["cf"] = Vector(envsk_cf_params(model))
    b = model.basis
    group["species"] = Int.(b.species)
    group["rlo"] = b.rlo; group["rhi"] = b.rhi
    group["kernel_scale"] = b.kscale; group["kernel_sigma"] = b.ksigma
    if size(b.kpoints, 2) > 0
        group["kernel_points"] = b.kpoints; group["kernel_types"] = Int.(b.ktypes)
    end
    for (key, value) in zip(ENVSK_HEADER_TAGS, envsk_setting_values(model.settings))
        group["settings/$key"] = string(value)
    end
    return nothing
end

"""
    read_envsk_params(filename, path="/")

Read the EnvSK parameters written by [`write_envsk_params`](@ref) from the group `path` of `filename`: a named tuple of
the basis, weights, TB labels, layout and crystal-field coefficients.
"""
function read_envsk_params(filename, path="/")
    h5open(filename, "r") do f
        g = path == "/" ? f : f[path]
        scale = read(g["kernel_scale"])
        kpoints = haskey(g, "kernel_points") ? read(g["kernel_points"]) : zeros(length(scale), 0)
        ktypes = haskey(g, "kernel_types") ? UInt8.(read(g["kernel_types"])) : zeros(UInt8, 2, 0)
        basis = EnvSKBasis(UInt8.(read(g["species"])), read(g["rlo"]), read(g["rhi"]), kpoints, ktypes, scale,
                           read(g["kernel_sigma"]))
        (basis=basis, u=read(g["u"]), labels=read(g["tb_labels"]), layout=Int64.(read(g["layout"])), cf=read(g["cf"]),
         filename=filename)
    end
end

"""
    set_envsk_params!(model, stored)

Set the parameters of `model` from stored ones ([`read_envsk_params`](@ref)): the weights by the labels of their TB
parameters (TB parameters without stored weights keep zero), and the crystal-field coefficients.
"""
function set_envsk_params!(model::EnvSKModel, stored)
    stored.layout == model.layout ||
        error("$(stored.filename): EnvSK features $(stored.layout) (coordination, radial, angular, kernel), but " *
              "$(model.layout) with the settings of the ML block.")
    length(stored.cf) == length(envsk_cf_params(model)) ||
        error("$(stored.filename): $(length(stored.cf)) crystal-field coefficients, but $(length(envsk_cf_params(model))) " *
              "with the settings of the ML block (envsk_cf, envsk_cf_nradial, envsk_cf_monopole).")
    u = envsk_weights(model)
    labels = string.(model.tb.param_labels)
    for (k, label) in enumerate(stored.labels)
        v = findfirst(==(label), labels)
        isnothing(v) || (u[:, v] .= stored.u[:, k])
    end
    envsk_cf_params(model) .= stored.cf
    return model
end

"""
    write_params(model::EnvSKModel, conf=get_empty_config(); filename=get_ml_filename(conf))

Write the parameters of the EnvSK model to `filename.h5` (see [`write_envsk_params`](@ref)).
"""
function write_params(model::EnvSKModel, conf=get_empty_config(); filename=get_ml_filename(conf))
    endswith(filename, ".h5") || (filename *= ".h5")
    h5open(f -> write_envsk_params(f, model), filename, "w")
    return nothing
end

get_params(model::EnvSKModel) = model.params

"""
    set_params!(model::EnvSKModel, params)

Set the parameters (weights and crystal-field coefficients) of the EnvSK model.
"""
function set_params!(model::EnvSKModel, params)
    length(params) == length(model.params) ||
        error("Parameter vector is not of correct size ($(length(model.params)) ≠ $(length(params)))!")
    model.params .= params
    return model
end

"""
    update!(model::EnvSKModel, opt, grad)

Update the parameters of the EnvSK model with the optimizer `opt`.
"""
update!(model::EnvSKModel, opt, grad) = update!(opt, model.params, grad)

"""
    copy_params!(receiving_model::EnvSKModel, sending_model::EnvSKModel)

Copy the parameters of one EnvSK model to another of the same basis, the weights by the labels of their TB parameters.
"""
function copy_params!(receiving_model::EnvSKModel, sending_model::EnvSKModel)
    receiving_model.layout == sending_model.layout || error("EnvSK models with different features.")
    set_envsk_params!(receiving_model, (u=envsk_weights(sending_model), labels=string.(sending_model.tb.param_labels),
                                        layout=sending_model.layout, cf=envsk_cf_params(sending_model), filename=""))
    return nothing
end

"""
    envsk_bond_values(model, index)

Corrections `ΔV[v, b]` of the TB parameters `v` of structure `index` (in the order of its geometry tensor) for every
bond `b`.
"""
function envsk_bond_values(model::EnvSKModel, index)
    u = envsk_weights(model)[:, model.tb.params_per_strc[index]]
    return transpose(u) * model.strcs[index].Φ
end

"""
    structure_param_values(model::EnvSKModel, index)

Parameters of the linear map of structure `index` (see `linear_terms`): `vec(ΔV)` of [`envsk_bond_values`](@ref) and
the crystal-field coefficients.
"""
structure_param_values(model::EnvSKModel, index) = vcat(vec(envsk_bond_values(model, index)), envsk_cf_params(model))

"""
    structure_param_gradient(model::EnvSKModel, index, g)

Gradient with respect to the parameters of the model from the gradient `g` with respect to the parameters of the linear
map of structure `index` ([`structure_param_values`](@ref)).
"""
function structure_param_gradient(model::EnvSKModel, index, g)
    data = model.strcs[index]
    cols = model.tb.params_per_strc[index]
    nv = length(cols); nb = data.nbonds
    gu = zeros(envsk_nfeatures(model), envsk_ntb(model))
    gu[:, cols] .+= data.Φ * transpose(reshape(view(g, 1:nv*nb), nv, nb))
    return vcat(vec(gu), g[nv*nb+1:end])
end

"""
    get_hr(model::EnvSKModel, mode, index; apply_soc=false)

Real-space Hamiltonian of the EnvSK correction of structure `index` (dense or sparse, see `mode`).
"""
function get_hr(model::EnvSKModel, mode, index; apply_soc=false)
    hs = model.tb.hs[index]; data = model.strcs[index]
    N = size(hs[1, 1], 1); NR = size(hs, 2)
    if all(iszero, model.params)
        Hr = get_empty_complex_hamiltonians(N, NR, mode)
        return apply_soc ? apply_spin_basis.(Hr) : Hr
    end
    ΔV = envsk_bond_values(model, index)
    θ = envsk_cf_params(model)
    Hr = get_empty_complex_hamiltonians(N, NR, mode)
    tforeach(1:NR) do R
        Is = Int64[]; Js = Int64[]; Vs = ComplexF64[]
        for v in axes(hs, 1)
            h = hs[v, R]; bonds = data.bonds[v, R]
            rows = rowvals(h); vals = nonzeros(h)
            for col in axes(h, 2), k in nzrange(h, col)
                b = bonds[k]
                b == 0 && continue
                push!(Is, rows[k]); push!(Js, col); push!(Vs, vals[k] * ΔV[v, b])
            end
        end
        if R == data.R0
            for t in eachindex(data.cf_c)
                push!(Is, data.cf_i[t]); push!(Js, data.cf_j[t]); push!(Vs, data.cf_val[t] * θ[data.cf_c[t]])
            end
        end
        H = sparse(Is, Js, Vs, N, N)
        Hr[R] = mode isa Sparse ? H : Matrix(H)
    end
    return apply_soc ? apply_spin_basis.(Hr) : Hr
end

"""
    envsk_local_gradient(model, index, G)

Gradient with respect to the parameters of the linear map of structure `index` ([`structure_param_values`](@ref)) for
the real gradient `G[R]` with respect to the real-space Hamiltonian (spin-free basis).
"""
function envsk_local_gradient(model::EnvSKModel, index, G)
    hs = model.tb.hs[index]; data = model.strcs[index]
    nv = size(hs, 1)
    Gv = zeros(nv, data.nbonds)
    tforeach(1:nv) do v
        for R in axes(hs, 2)
            h = hs[v, R]; bonds = data.bonds[v, R]; GR = G[R]
            rows = rowvals(h); vals = nonzeros(h)
            for col in axes(h, 2), k in nzrange(h, col)
                b = bonds[k]
                b == 0 && continue
                Gv[v, b] += vals[k] * GR[rows[k], col]
            end
        end
    end
    gcf = zeros(length(envsk_cf_params(model)))
    for t in eachindex(data.cf_c)
        gcf[data.cf_c[t]] += data.cf_val[t] * G[data.R0][data.cf_i[t], data.cf_j[t]]
    end
    return vcat(vec(Gv), gcf)
end

"""
    get_model_gradient(model::EnvSKModel, indices, reg, dL_dHr; soc=false)

Gradient of the loss with respect to the parameters of the EnvSK model for the gradients `dL_dHr` of the structures
`indices` with respect to their real-space Hamiltonians, plus the regularization `reg`.
"""
function get_model_gradient(model::EnvSKModel, indices, reg, dL_dHr; soc=false)
    model.update || return zeros(length(model.params))
    grad = zeros(length(model.params))
    for (n, index) in enumerate(indices)
        G = [soc ? gradient_apply_spin_basis(real.(dL_dHr[n][R])) : real.(dL_dHr[n][R]) for R in eachindex(dL_dHr[n])]
        grad .+= structure_param_gradient(model, index, envsk_local_gradient(model, index, G))
    end
    return grad .+ backward(reg, model.params)
end
