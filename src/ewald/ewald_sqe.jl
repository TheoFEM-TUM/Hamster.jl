# Split-charge equilibration (`charge_response = sqe`; R. A. Nistor, J. G. Polihronov, M. H. Müser and N. J. Mosey,
# J. Chem. Phys. 125, 094108 (2006)):
# charge p_b moves along every bond b = (i, j) of the bond types (bond_hardness_<A>_<B>), δq = B p, and the split charges
# and the self-consistent dipoles minimize
#   E = δq⋅φ⁰ − μ⋅E⁰ + ½ δqᵀ J_G δq + δq⋅φ_μ + ½ μ⋅(ke/p − T)μ + ½ Σ_b κ_b/w(r_b) p_b² + Σ_b χ′_b (r_b − r⁰_b) p_b
# in the potential φ⁰ and field E⁰ of the fixed charges (J_G, φ_μ, T: `ResponseOperator`). This symmetric positive
# definite linear system is solved with preconditioned conjugate gradients, once per structure when the model is built.

"""
    response_bonds(op, types, bond_types, rcut_tol) -> Vector{ResponseBond}

The split-charge bonds of a structure from the neighbour pairs of `op`: every pair of atoms (with its periodic image)
of a bond type of `get_bond_types` within its `rcut`, with the hardness κ/w(r) (w: cosine switch from `rcut − rcut_tol`
to `rcut`) and the bond-length term. Bonds of an atom with its own image carry no charge and are left out.
"""
function response_bonds(op::ResponseOperator, types, bond_types, rcut_tol)
    bonds = ResponseBond[]
    isempty(bond_types) && return bonds
    lookup = Dict((b.za, b.zb) => b for b in bond_types)
    for i in eachindex(op.pairs), p in op.pairs[i]
        j = Int(p.j)
        zi, zj = Int(types[i]), Int(types[j])
        b = get(lookup, (min(zi, zj), max(zi, zj)), nothing)
        isnothing(b) && continue
        (zi < zj || (zi == zj && i < j)) || continue
        p.r < b.rcut || continue
        r1 = b.rcut - rcut_tol
        w = p.r ≤ r1 ? 1.0 : 0.5 * (1 + cos(π * (p.r - r1) / rcut_tol))
        w > 1e-8 || continue
        p.r < op.rcut || error("bond_rcut_$(number_to_element(b.za))_$(number_to_element(b.zb)) = $(b.rcut) is larger than " *
                               "rcut of the Ewald block ($(op.rcut)).")
        push!(bonds, ResponseBond(i, j, b.hardness / w, b.slope * (p.r - b.length), p.d))
    end
    return bonds
end

"""
    nvars(cr::ChargeResponse)

Number of unknowns of the split-charge and dipole system: one per bond and three per polarizable atom.
"""
nvars(cr::ChargeResponse) = length(cr.bonds) + 3length(cr.pol)

"""
    unpack_response!(δq, μ, cr, v)

Charges `δq = B p` and dipoles `μ` of the unknowns `v` (split charges of the bonds, then the dipoles of the polarizable
atoms).
"""
function unpack_response!(δq, μ, cr::ChargeResponse, v)
    fill!(δq, 0)
    nb = length(cr.bonds)
    @inbounds for (k, b) in enumerate(cr.bonds)
        δq[b.i] += v[k]; δq[b.j] -= v[k]
    end
    fill!(μ, zero(SVector{3, Float64}))
    @inbounds for (k, i) in enumerate(cr.pol)
        μ[i] = SVector{3, Float64}(v[nb+3k-2], v[nb+3k-1], v[nb+3k])
    end
    return δq, μ
end

"""
    solve_response!(cr, φ0, E0) -> (x, δq, μ, iterations)

Split charges and dipoles of `cr` in the potential `φ0` and field `E0` of the fixed charges (minimum of the energy in the
header of `ewald_response.jl`), started from the last dipoles. Returns the potential `x` of the response charges and
dipoles at all atoms (Gaussian charges), the charges `δq`, the dipoles and the number of CG iterations.
"""
function solve_response!(cr::ChargeResponse, φ0, E0)
    op = cr.op; N = natoms(op); nb = length(cr.bonds)
    δq = zeros(N); μ = zeros(SVector{3, Float64}, N); φ = zeros(N); E = zeros(SVector{3, Float64}, N)
    hasμ = !isempty(cr.pol)
    function A!(y, v)
        unpack_response!(δq, μ, cr, v)
        response_fields!(φ, E, op, nb > 0 ? δq : nothing, hasμ ? μ : nothing; field=hasμ, gauss=nb > 0 ? (δq, cr.σ) : nothing)
        @inbounds for (k, b) in enumerate(cr.bonds)
            y[k] = φ[b.i] - φ[b.j] + b.hardness * v[k]
        end
        @inbounds for (k, i) in enumerate(cr.pol)
            r = ke / cr.p[i] * SVector{3, Float64}(v[nb+3k-2], v[nb+3k-1], v[nb+3k]) - E[i]
            y[nb+3k-2], y[nb+3k-1], y[nb+3k] = r[1], r[2], r[3]
        end
        return y
    end
    n = nvars(cr)
    n == 0 && return zeros(N), δq, μ, 0
    b = zeros(n); dinv = zeros(n); x = zeros(n)
    for (k, bd) in enumerate(cr.bonds)
        b[k] = -(φ0[bd.i] - φ0[bd.j]) - bd.drive
        σi, σj = cr.σ[bd.i], cr.σ[bd.j]
        h = ke / (σi * √π) + ke / (σj * √π) - 2ke * erf(norm(bd.d) / sqrt(2 * (σi^2 + σj^2))) / norm(bd.d) + bd.hardness
        dinv[k] = 1 / max(h, 0.5)
    end
    for (k, i) in enumerate(cr.pol)
        b[nb+3k-2:nb+3k] .= E0[i]
        dinv[nb+3k-2:nb+3k] .= cr.p[i] / ke
        x[nb+3k-2:nb+3k] .= cr.μ[i]
    end
    all(iszero, cr.μ) && (x .= dinv .* b)              # first-order start
    it = response_pcg!(x, A!, b, dinv; tol=cr.tol, maxiter=cr.maxiter, what="charge response (split charges and dipoles)")
    unpack_response!(δq, μ, cr, x)
    cr.μ .= μ
    response_fields!(φ, E, op, nb > 0 ? δq : nothing, hasμ ? μ : nothing; field=false, gauss=nb > 0 ? (δq, cr.σ) : nothing)
    return φ, δq, μ, it
end

