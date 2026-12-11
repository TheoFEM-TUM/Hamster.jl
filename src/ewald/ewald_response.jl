# Charge response of the electrostatic on-site model (`charge_response` of the Ewald block): the operator shared by the
# split-charge equilibration (sqe, `ewald_sqe.jl`) and the self-consistent charges of the electrons (scc, `ewald_scc.jl`),
# both together with the self-consistent induced dipoles of the polarizable species, for periodic cells, slabs and clusters
# and for the Ewald, Wolf and Zahn sums.
#
# `ResponseOperator` gives the potential and field at the atoms of point charges q and point dipoles μ for one structure,
# with all geometry-dependent parts cached (neighbour pairs with their radial factors, PME Green function and real FFT
# plans, slab heights and the kernel of the plane-averaged slab term, cluster dipole term):
#
#   φ_i = ke Σ_j [q_j k(r) + f(r)/r μ_j⋅d]  + β (PME + self term) + slab + cluster
#   E_i = ke Σ_j [q_j f(r)/r d + C(r) (μ_j⋅d) d − B(r) μ_j]  + β (PME + self term) + slab + cluster,   d = r_i − r_j
#
# with the real-space kernel k of the method, its field f = −k′ and the dipole tensor B = f/r, C = (f/r − f′)/r², so that
# the potential of the dipoles and the field of the charges are adjoint (the response matrices are symmetric). Response
# charges δq are Gaussians of width σ: their pair kernel is reduced by ke erfc(r/γ)/r, γ = √(2(σᵢ² + σⱼ²)), and an atom
# interacts with its own charge with the hardness ke/(σ√π). The cost of every application is linear in the number of
# atoms (PME: N log N).
# ======================================================================================================================
# Real-space kernels
# ======================================================================================================================

"""
    _ewald_F(r, α)

Field `-d/dr` of the real-space Ewald kernel `erfc(αr)/r`.
"""
_ewald_F(r, α) = erfc(α * r) / r^2 + 2α / √π * exp(-(α * r)^2) / r
"""
    _ewald_dF(r, α)

Derivative of `_ewald_F` with respect to `r`.
"""
_ewald_dF(r, α) = -2erfc(α * r) / r^3 - 2α / √π * exp(-(α * r)^2) * (2 / r^2 + 2α^2)

"""
    response_kernels(method, r, α, rcut) -> (k, f, f′)

Real-space potential kernel `k(r)` of the charges (as `ewald_real!`), its field `f = −k′` and `f′` for `ewald`, `wolf`
(shifted potential, same field as ewald) and `zahn` (damped shifted force: potential and field vanish at `rcut`).
"""
function response_kernels(method, r, α, rcut)
    k = erfc(α * r) / r
    method == "wolf" && return (k - erfc(α * rcut) / rcut, _ewald_F(r, α), _ewald_dF(r, α))
    method == "zahn" && return (zahn_kernel(r, α, rcut), _ewald_F(r, α) - _ewald_F(rcut, α), _ewald_dF(r, α))
    return (k, _ewald_F(r, α), _ewald_dF(r, α))
end

"""
    ResponsePair(j, d, r, k, fr, B, C)

One real-space neighbour of an atom in a `ResponseOperator`: atom `j` (one periodic image), `d = r_i − r_j`, distance
`r`, potential kernel `k`, field kernel over distance `fr = f/r` and the dipole tensor factors `B`, `C`.
"""
struct ResponsePair
    j :: Int32
    d :: SVector{3, Float64}
    r :: Float64
    k :: Float64
    fr :: Float64
    B :: Float64
    C :: Float64
end

"""
    ResponsePME

Cached particle-mesh Ewald data of a `ResponseOperator`: the half spectra (real FFTs) of the Green function and of the
reciprocal vectors (`pme_green`), real-to-complex FFT plans (threaded for meshes of at least 64³ points) and work arrays.
"""
struct ResponsePME
    green :: Array{Float64, 3}
    Gc :: Vector{Array{Float64, 3}}
    P :: Array{Float64, 3}
    out :: Array{Float64, 3}
    rho :: Array{ComplexF64, 3}
    tmp :: Array{ComplexF64, 3}
    pf :: Any
    pb :: Any
end

const FFTW_PLAN_LOCK = ReentrantLock()

function ResponsePME(lattice_inv, α, mesh; kappa=0.0)
    green, Gc = pme_green(lattice_inv, α, mesh; kappa=kappa)
    Nx = mesh[1]; h = Nx ÷ 2 + 1
    P = zeros(mesh...); rho = zeros(ComplexF64, h, mesh[2], mesh[3])
    nt = prod(mesh) ≥ 64^3 ? Threads.nthreads() : 1   # threaded FFTs only where they pay off
    pf, pb = lock(FFTW_PLAN_LOCK) do                  # FFTW planning is not thread-safe
        (FFTW.plan_rfft(P; num_threads=nt), FFTW.plan_irfft(copy(rho), Nx; num_threads=nt))
    end
    return ResponsePME(green[1:h, :, :], [g[1:h, :, :] for g in Gc], P, similar(P), rho, similar(rho), pf, pb)
end

"""
    ResponseSlab

Cached slab term of a `ResponseOperator` (`slab_axis`): heights `z` of the atoms (from the vacuum) and their mean, the unit
normal `n`, area `A`, volume `V`, the factor `scale` (`slab_scale`) and, for Wolf and Zahn, the plane-averaged kernels on
a grid of heights (`ResponseSlabGrid`), for Ewald `nothing` (dipole correction).
"""
struct ResponseSlab{G}
    z :: Vector{Float64}
    zmean :: Float64
    n :: SVector{3, Float64}
    A :: Float64
    V :: Float64
    scale :: Float64
    grid :: G
end

"""
    ResponseSlabGrid

Plane-averaged long-range kernels of Wolf and Zahn slabs on a grid of heights with spacing `h` (charges and dipoles are
assigned to the two nearest grid points, linear in the height; the convolutions with the kernel tables are real FFTs of
length `L`): potential of charge sheets `g`, potential of dipole sheets = field of charge sheets `e`, field of dipole
sheets `s` (see the header of `ewald_slab.jl`). The cost is linear in the number of atoms plus `L log L`.
"""
struct ResponseSlabGrid
    z0 :: Float64
    h :: Float64
    nb :: Int64
    L :: Int64
    kg :: Vector{ComplexF64}
    ke_ :: Vector{ComplexF64}
    ks :: Vector{ComplexF64}
    pf :: Any
    pb :: Any
end

"""
    ResponseCluster

Cached cluster term of a `ResponseOperator` (`cluster`): unwrapped positions relative to the centre of the cluster and
the volume of the box.
"""
struct ResponseCluster
    r :: Vector{SVector{3, Float64}}
    V :: Float64
end

"""
    ResponseOperator(pos, lattice; method, rcut, alpha, long_range_scale=1, kappa=0, mesh_spacing=0.5, slab_axis=0, slab_scale=1,
                     cluster=false, Rs=nothing, point_grid=nothing)

Potential and field at the atoms of point charges and point dipoles in one structure (see the header of
`ewald_response.jl`), with all geometry-dependent data cached: neighbour pairs within `rcut` on the neighbour grid, the PME
data for `method = ewald` (reciprocal parts and self terms × `long_range_scale`, long-range filter `kappa`), the slab term (`slab_axis`, × `slab_scale`)
and the cluster term (× `long_range_scale`). Apply with `response_fields!`.
"""
struct ResponseOperator{S, C}
    pos :: Vector{SVector{3, Float64}}
    lattice :: Matrix{Float64}
    lattice_inv :: Matrix{Float64}
    method :: String
    α :: Float64
    rcut :: Float64
    β :: Float64
    κ :: Float64
    pairs :: Vector{Vector{ResponsePair}}
    pme :: Union{Nothing, ResponsePME}
    slab :: S
    cluster :: C
end

function ResponseOperator(pos, lattice; method, rcut, alpha, long_range_scale=1.0, kappa=0.0, mesh_spacing=0.5, slab_axis=0,
                          slab_scale=1.0, cluster=false, Rs=nothing, point_grid=nothing)
    method = lowercase(method)
    rs = [SVector{3, Float64}(r) for r in pos]
    posv = [Vector{Float64}(r) for r in pos]
    isnothing(Rs) && (Rs = ewald_translation_vectors(posv, lattice, rcut))
    isnothing(point_grid) && (point_grid = PointGrid(reduce(hcat, posv), frac_to_cart(Rs, lattice), grid_size=rcut))
    Ts = [SVector{3, Float64}(T) for T in eachcol(frac_to_cart(Rs, lattice))]
    R0 = [iszero(R) for R in eachcol(Rs)]
    pairs = [ResponsePair[] for _ in rs]
    cells = collect(point_grid.dict0)
    tforeach(cells) do (grid_point, inds)              # every atom is in one cell: tasks write disjoint pairs[i]
        for nn in nn_grid_points(grid_point, point_grid.dictR), (j, R) in point_grid.dictR[nn], i in inds
            (i == j && R0[R]) && continue
            d = rs[i] - SVector{3, Float64}(apply_pbc(rs[j], Ts[R]))
            r = norm(d)
            (r < rcut && r > 1e-14) || continue
            k, f, df = response_kernels(method, r, alpha, rcut)
            push!(pairs[i], ResponsePair(j, d, r, k, f / r, f / r, (f / r - df) / r^2))
        end
    end
    lattice_inv = inv(lattice)
    pme = method == "ewald" && long_range_scale ≠ 0 ? ResponsePME(lattice_inv, alpha, mesh_from_spacing(lattice, mesh_spacing); kappa=kappa) : nothing
    slab = slab_axis > 0 ? response_slab(rs, lattice, slab_axis, method, alpha, slab_scale) : nothing
    cl = nothing
    if cluster
        rc = cluster_positions(posv, lattice); c = sum(rc) / length(rc)
        cl = ResponseCluster([SVector{3, Float64}(r .- c) for r in rc], abs(det(lattice)))
    end
    return ResponseOperator(rs, Matrix{Float64}(lattice), lattice_inv, method, Float64(alpha), Float64(rcut),
                            method == "ewald" ? Float64(long_range_scale) : 0.0, Float64(kappa), pairs, pme, slab, cl)
end

"""
    natoms(op::ResponseOperator)

Number of atoms of the structure of a `ResponseOperator`.
"""
natoms(op::ResponseOperator) = length(op.pos)

"""
    response_slab(rs, lattice, axis, method, α, scale)

The `ResponseSlab` of the atoms at `rs` with vacuum along the lattice vector `axis`: heights, normal, area, volume and,
for Wolf and Zahn, the plane-averaged kernels (`response_slab_grid`).
"""
function response_slab(rs, lattice, axis, method, α, scale)
    (1 ≤ axis ≤ 3) || error("slab_axis = $axis: the lattice vector across the vacuum is 1, 2 or 3 (0: no slab).")
    z, A, _ = slab_heights(rs, lattice, axis)
    a, b = [i for i in 1:3 if i ≠ axis]
    n = normalize(cross(lattice[:, a], lattice[:, b]))
    dot(n, lattice[:, axis]) < 0 && (n = -n)
    V = abs(det(lattice))
    grid = method == "ewald" ? nothing : response_slab_grid(z, A, α)
    return ResponseSlab(z, sum(z) / length(z), SVector{3, Float64}(n), A, V, Float64(scale), grid)
end

"""
    response_slab_grid(z, A, α; h=0.005)

The `ResponseSlabGrid` of the heights `z` (area `A` of the cell, damping `α`): kernel tables of the plane-averaged
potential and field of charge and dipole sheets on a grid of spacing `h` (Å), Fourier transformed for the convolutions.
"""
function response_slab_grid(z, A, α; h=0.005)
    z0 = minimum(z) - h; nb = ceil(Int, (maximum(z) - z0) / h) + 2
    L = nextprod((2, 3, 5), 2nb)
    u(m) = (m ≤ nb ? m : m - L) * h                 # circular offsets: 0…nb, then negative
    c = 2π / A * ke
    tab_g = [-c * (u(m) * erf(α * u(m)) + exp(-(α * u(m))^2) / (α * √π)) for m in 0:L-1]
    tab_e = [c * erf(α * u(m)) for m in 0:L-1]
    tab_s = [-c * 2α / √π * exp(-(α * u(m))^2) for m in 0:L-1]
    pf, pb = lock(FFTW_PLAN_LOCK) do
        (FFTW.plan_rfft(zeros(L)), FFTW.plan_irfft(zeros(ComplexF64, L ÷ 2 + 1), L))
    end
    return ResponseSlabGrid(z0, h, nb, L, pf * tab_g, pf * tab_e, pf * tab_s, pf, pb)
end

# ======================================================================================================================
# Application of the operator
# ======================================================================================================================

"""
    response_fields!(φ, E, op, q, μ; field=true, gauss=nothing, qslab=q)

Potential `φ` (V) and, with `field`, field `E` (V/Å) at all atoms of the point charges `q` (e) and point dipoles `μ`
(e Å, `nothing`: none) with the operator `op` (all parts: real space, PME, slab, cluster). With `gauss = (qg, σ)`, the
charges `qg` (part of `q`) are Gaussians of the widths `σ` (per atom, 0: point): their short-range correction and self
term are added to `φ`. The slab term uses the charges `qslab` (e.g. with charge compensation). Returns `φ, E`.
"""
function response_fields!(φ, E, op::ResponseOperator, q, μ; field=true, gauss=nothing, qslab=q)
    N = natoms(op)
    hasq, hasμ = !isnothing(q), !isnothing(μ)
    tforeach(1:N) do i
        φi = 0.0; Ei = zero(SVector{3, Float64})
        @inbounds for p in op.pairs[i]
            j = p.j
            if hasq
                φi += q[j] * p.k
                field && (Ei += q[j] * p.fr * p.d)
            end
            if hasμ
                μd = dot(μ[j], p.d)
                φi += p.fr * μd
                field && (Ei += p.C * μd * p.d - p.B * μ[j])
            end
        end
        φ[i] = ke * φi
        field && (E[i] = ke * Ei)
    end
    isnothing(op.pme) || add_response_pme!(φ, E, op, q, μ, field)
    isnothing(op.slab) || add_response_slab!(φ, E, op, op.slab, hasq ? qslab : nothing, μ, field)
    isnothing(op.cluster) || add_response_cluster!(φ, E, op, op.cluster, q, μ, field)
    isnothing(gauss) || add_gaussian_correction!(φ, op, gauss...)
    return φ, E
end

"""
    add_response_pme!(φ, E, op, q, μ, field)

Add the reciprocal-space potential (and, with `field`, field) of the charges `q` and dipoles `μ` and the Ewald self
terms, all × `op.β`, with one PME pass (real FFTs of `op.pme`).
"""
function add_response_pme!(φ, E, op, q, μ, field)
    w = op.pme; β = op.β; α = op.α
    fill!(w.rho, 0)
    if !isnothing(q)
        _spread_bspline4!(w.P, op.pos, q, op.lattice, op.lattice_inv)
        mul!(w.tmp, w.pf, w.P); w.rho .+= w.tmp
    end
    if !isnothing(μ)
        for c in 1:3                                  # ρ(G) = -i G ⋅ P(G)
            _spread_bspline4!(w.P, op.pos, [m[c] for m in μ], op.lattice, op.lattice_inv)
            mul!(w.tmp, w.pf, w.P)
            @. w.rho -= im * w.Gc[c] * w.tmp
        end
    end
    w.rho .*= w.green
    copyto!(w.tmp, w.rho); mul!(w.out, w.pb, w.tmp)   # the complex-to-real transform destroys its input
    φ .+= (ke * β) .* _gather_bspline4(w.out, op.pos, op.lattice_inv)
    isnothing(q) || (φ .-= (ke * β * ewald_self_potential(α, op.κ)) .* q)
    if field
        Ec = map(1:3) do c
            @. w.tmp = -im * w.Gc[c] * w.rho
            mul!(w.out, w.pb, w.tmp)
            _gather_bspline4(w.out, op.pos, op.lattice_inv)
        end
        for i in eachindex(E)
            E[i] += ke * β * SVector{3, Float64}(Ec[1][i], Ec[2][i], Ec[3][i])
        end
        isnothing(μ) || (E .+= (ke * β * ewald_self_dipole_field(α, op.κ)) .* μ)
    end
    return φ, E
end

"""
    add_response_slab!(φ, E, op, slab, q, μ, field)

Add the slab term (× `slab.scale`) of the charges `q` (neutralized) and dipoles `μ`: for Ewald the dipole correction of the
total moment along the normal, for Wolf and Zahn the plane-averaged long range on the height grid (its mean removed, so
that the term is symmetric for neutral charges).
"""
function add_response_slab!(φ, E, op, s::ResponseSlab{Nothing}, q, μ, field)
    # Ewald: dipole correction of the total moment along the normal (charges neutralized by a uniform background)
    M = 0.0
    isnothing(q) || (qm = sum(q) / length(q); M += sum((q[i] - qm) * s.z[i] for i in eachindex(q)))
    isnothing(μ) || (M += sum(dot(m, s.n) for m in μ))
    c = s.scale * ke * 4π / s.V
    φ .+= c * M .* (s.z .- s.zmean)
    field && (E .-= Ref(c * M * s.n))
    return φ, E
end

function add_response_slab!(φ, E, op, s::ResponseSlab{ResponseSlabGrid}, q, μ, field)
    g = s.grid
    N = length(s.z)
    gridval(x) = (t = (x - g.z0) / g.h; m = floor(Int, t); (m, t - m))
    spread(v) = begin
        a = zeros(g.L)
        for i in 1:N
            m, t = gridval(s.z[i]); a[m+1] += (1 - t) * v[i]; a[m+2] += t * v[i]
        end
        a
    end
    gather(a) = [(mt = gridval(s.z[i]); (1 - mt[2]) * a[mt[1]+1] + mt[2] * a[mt[1]+2]) for i in 1:N]
    conv(fa, kern) = g.pb * (fa .* kern)
    qn = isnothing(q) ? nothing : q .- sum(q) / length(q)
    μz = isnothing(μ) ? nothing : [dot(m, s.n) for m in μ]
    fq = isnothing(qn) ? nothing : g.pf * spread(qn)
    fμ = isnothing(μz) ? nothing : g.pf * spread(μz)
    pot = zeros(g.L)
    isnothing(fq) || (pot .+= conv(fq, g.kg))
    isnothing(fμ) || (pot .+= conv(fμ, g.ke_))
    φs = gather(pot)
    φ .+= s.scale .* (φs .- sum(φs) / N)             # P K P (neutral charges): symmetric with the field below
    if field                                          # E_z = −dφ/dz: charges −g′ → e(u) = erf, dipoles s(u)
        ez = zeros(g.L)
        isnothing(fq) || (ez .+= conv(fq, g.ke_))
        isnothing(fμ) || (ez .+= conv(fμ, g.ks))
        e = gather(ez)
        for i in 1:N; E[i] += s.scale * e[i] * s.n; end
    end
    return φ, E
end

"""
    add_response_cluster!(φ, E, op, cluster, q, μ, field)

Add the cluster term (vacuum boundary, × `op.β`) of the charges `q` (neutralized) and dipoles `μ`.
"""
function add_response_cluster!(φ, E, op, c::ResponseCluster, q, μ, field)
    M = zero(SVector{3, Float64})
    isnothing(q) || (qm = sum(q) / length(q); M += sum((q[i] - qm) * c.r[i] for i in eachindex(q)))
    isnothing(μ) || (M += sum(μ))
    f = op.β * ke * 4π / (3c.V)
    φ .+= [f * dot(M, r) for r in c.r]
    field && (E .-= Ref(f * M))
    return φ, E
end

"""
    add_gaussian_correction!(φ, op, qg, σ)

Add the potential of the Gaussian shape of the charges `qg` (widths `σ`, 0: point) to `φ`: `-ke qⱼ erfc(r/γ)/r` for the
neighbours within `rcut` and the self term `ke qᵢ / (σᵢ √π)`.
"""
function add_gaussian_correction!(φ, op, qg, σ)
    tforeach(eachindex(φ)) do i
        σ[i] > 0 || return
        acc = 0.0
        @inbounds for p in op.pairs[i]
            j = p.j
            (σ[j] > 0 && qg[j] ≠ 0) || continue
            acc += qg[j] * erfc(p.r / sqrt(2 * (σ[i]^2 + σ[j]^2))) / p.r
        end
        φ[i] += ke * (qg[i] / (σ[i] * √π) - acc)
    end
    return φ
end

# ======================================================================================================================
# Preconditioned conjugate gradients
# ======================================================================================================================

"""
    response_pcg!(x, A!, b, dinv; tol, maxiter, what="charge response")

Solve the symmetric positive definite system `A x = b` (matrix-free product `A!(y, x)`) with conjugate gradients and the
Jacobi preconditioner `dinv`, from the start `x` (overwritten), to the relative residual `tol`. Returns the number of
iterations; errors if the matrix is not positive definite or `maxiter` is reached.
"""
function response_pcg!(x, A!, b, dinv; tol, maxiter, what="charge response")
    nb = norm(b)
    nb == 0 && (fill!(x, 0); return 0)
    r = b .- A!(similar(b), x)
    z = dinv .* r; d = copy(z); rz = dot(r, z); Ad = similar(b)
    it = 0
    while norm(r) > tol * nb
        it ≥ maxiter && error("The $what did not converge in $maxiter iterations (relative residual $(norm(r) / nb) > $tol): " *
                              "increase dipole_maxiter or check the hardness and polarizabilities.")
        A!(Ad, d)
        dAd = dot(d, Ad)
        dAd > 0 || error("The $what is not positive definite (polarization catastrophe or too small bond hardness / " *
                         "charge widths): use smaller polarizabilities, larger bond_hardness or smaller charge_width.")
        γ = rz / dAd
        x .+= γ .* d; r .-= γ .* Ad
        z .= dinv .* r
        rz_new = dot(r, z)
        d .= z .+ (rz_new / rz) .* d
        rz = rz_new; it += 1
    end
    return it
end

# ======================================================================================================================
# Response charges and dipoles of a structure
# ======================================================================================================================

"""
    ResponseBond(i, j, hardness, drive, d)

One split-charge bond: charge `p` moves from atom `j` to atom `i` (δq_i += p, δq_j −= p) with the hardness `κ/w(r)`
(eV/e²), the driving term `χ′ (r − r⁰)` (eV/e) and `d = r_i − r_j`.
"""
struct ResponseBond
    i :: Int32
    j :: Int32
    hardness :: Float64
    drive :: Float64
    d :: SVector{3, Float64}
end

"""
    ChargeResponse

The response of one structure: operator, Gaussian widths `σ` (per atom, 0: no response charge), polarizabilities `p`
(per atom, Å³), bonds (sqe), and the dipoles of the last solution (start of the next one).
"""
mutable struct ChargeResponse
    op :: ResponseOperator
    σ :: Vector{Float64}
    p :: Vector{Float64}
    bonds :: Vector{ResponseBond}
    pol :: Vector{Int}
    μ :: Vector{SVector{3, Float64}}
    tol :: Float64
    maxiter :: Int64
end

function ChargeResponse(op, σ, p, bonds; tol=1e-8, maxiter=200)
    pol = findall(>(0), p)
    return ChargeResponse(op, σ, p, bonds, pol, zeros(SVector{3, Float64}, natoms(op)), tol, maxiter)
end

"""
    charge_potential!(cr, δq) -> x

Potential at all atoms of the Gaussian charges `δq` (widths `cr.σ`) and of the dipoles they induce (self-consistent,
started from the last solution): `J_G δq + φ_μ`. Linear in `δq`.
"""
function charge_potential!(cr::ChargeResponse, δq)
    op = cr.op; N = natoms(op)
    φ = zeros(N); E = zeros(SVector{3, Float64}, N)
    hasμ = !isempty(cr.pol)
    response_fields!(φ, E, op, δq, nothing; field=hasμ, gauss=(δq, cr.σ))
    hasμ || return φ
    E0 = copy(E)
    μ = zeros(SVector{3, Float64}, N); φμ = zeros(N); Eμ = zeros(SVector{3, Float64}, N)
    function A!(y, v)
        for (k, i) in enumerate(cr.pol); μ[i] = SVector{3, Float64}(v[3k-2], v[3k-1], v[3k]); end
        response_fields!(φμ, Eμ, op, nothing, μ; field=true)
        for (k, i) in enumerate(cr.pol)
            r = ke / cr.p[i] * μ[i] - Eμ[i]
            y[3k-2], y[3k-1], y[3k] = r[1], r[2], r[3]
        end
        return y
    end
    n = 3length(cr.pol)
    b = zeros(n); dinv = zeros(n); x = zeros(n)
    for (k, i) in enumerate(cr.pol)
        b[3k-2:3k] .= E0[i]; dinv[3k-2:3k] .= cr.p[i] / ke; x[3k-2:3k] .= cr.μ[i]
    end
    all(iszero, cr.μ) && (x .= dinv .* b)
    response_pcg!(x, A!, b, dinv; tol=cr.tol, maxiter=cr.maxiter, what="dipole response of the self-consistent charges")
    fill!(μ, zero(SVector{3, Float64}))
    for (k, i) in enumerate(cr.pol); μ[i] = SVector{3, Float64}(x[3k-2], x[3k-1], x[3k]); end
    cr.μ .= μ
    response_fields!(φμ, Eμ, op, nothing, μ; field=false)
    return φ .+ φμ
end

# ======================================================================================================================
# Static potentials of a structure with charge response
# ======================================================================================================================

"""
    response_potentials(strc, conf, pos, charges, slab_charges, φ0, pol_labels, polarizabilities; settings...) -> (φ, cr, sqe)

Potential at all atoms with `charge_response ≠ none`: the potential `φ0` of the fixed charges (`ewald_sum` with the slab
and cluster terms, as without charge response) plus that of the split charges (`sqe`) and the self-consistent dipoles,
solved with the `ResponseOperator` (also for slabs, clusters, Wolf and Zahn). Returns the potentials, the
`ChargeResponse` of the structure (kept for scc) and a summary `(nbonds, iterations, dq)` of the solution.
"""
function response_potentials(strc, conf, pos, charges, slab_charges, φ0, pol_labels, polarizabilities; method, rcut, alpha,
                             mesh_spacing, epsilon_inf, kappa=0.0, slab_axis, slab_scale, cluster, charge_response, grid=(Rs=nothing, point_grid=nothing),
                             tol=get_ewald_dipole_tol(conf), maxiter=get_ewald_dipole_maxiter(conf))
    types = get_ion_types(strc.ions)
    op = ResponseOperator(pos, strc.lattice; method=method, rcut=rcut, alpha=alpha, long_range_scale=1 / epsilon_inf, kappa=kappa,
                          mesh_spacing=mesh_spacing, slab_axis=slab_axis, slab_scale=slab_scale, cluster=cluster, grid...)
    p = [(k = findfirst(==(t), pol_labels); isnothing(k) ? 0.0 : Float64(polarizabilities[k])) for t in types]
    σ = [get_charge_width(conf, number_to_element(t)) for t in types]
    bonds = charge_response == "sqe" ? response_bonds(op, types, get_bond_types(conf), get_ewald_bond_rcut_tol(conf)) : ResponseBond[]
    charge_response == "sqe" && isempty(bonds) && error("charge_response = sqe: no split-charge bonds in the structure " *
        "(bond_hardness_<A>_<B> and bond_rcut_<A>_<B> in the Ewald block).")
    cr = ChargeResponse(op, σ, p, bonds; tol=tol, maxiter=maxiter)
    any(>(0), p) || charge_response == "sqe" || return φ0, cr, (nbonds=0, iterations=0, dq=0.0)
    E0 = zeros(SVector{3, Float64}, length(pos)); φtmp = zeros(length(pos))
    response_fields!(φtmp, E0, op, charges, nothing; field=true, qslab=slab_charges)
    x, δq, _, it = solve_response!(cr, φ0, E0)
    return φ0 .+ x, cr, (nbonds=length(bonds), iterations=it, dq=isempty(bonds) ? 0.0 : std(δq))
end

