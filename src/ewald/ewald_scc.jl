# Self-consistent charges of the electrons (`charge_response = scc`): the electrons n_i of the atoms in the Hamiltonian with
# the on-site shift −γ x_i give the charges δq_i = n⁰_i − n_i, whose potential x = c (J_G δq + φ_μ) (with the dipoles they
# induce, `charge_potential!`) is iterated to self-consistency with Anderson mixing (`run_scc!`). The electrons come from
# the diagonalization or from a Chebyshev expansion of the Fermi operator (`atom_electrons`, src/model/populations.jl).

"""
    SCCStructure

Self-consistent charges of one structure: the `ChargeResponse` (operator, Gaussian widths, dipoles), the atoms with
orbitals (`ions`, structure indices; the potentials of the Ewald model are given for these), the atom (position in `ions`)
of every orbital of the Hamiltonian (`oatom`, with spin for SOC), the electrons of the structure, the reference
electrons of the atoms with orbitals, the k-points and weights of the scc grid, the probe vectors of the Chebyshev
expansion (built on demand) and the hash of the model parameters of the last converged solution.
"""
mutable struct SCCStructure
    cr :: ChargeResponse
    ions :: Vector{Int64}
    oatom :: Vector{Int64}
    nelec :: Float64
    nref :: Vector{Float64}
    species :: Vector{UInt8}
    ks :: Matrix{Float64}
    wk :: Vector{Float64}
    probes :: Any
    hash :: UInt64
    niter :: Int64
    positions :: Vector{SVector{3, Float64}}
    lattice :: Matrix{Float64}
end

"""
    scc_kgrid(lattice, klength) -> (ks, weights)

Γ-centred k-point grid with `ceil(klength / |a_i|)` points along each lattice vector `a_i` (fractional coordinates) and
equal weights.
"""
function scc_kgrid(lattice, klength)
    nk = [max(1, ceil(Int, klength / norm(lattice[:, d]))) for d in 1:3]
    ks = reduce(hcat, [[(a - 1) / nk[1], (b - 1) / nk[2], (c - 1) / nk[3]] for a in 1:nk[1] for b in 1:nk[2] for c in 1:nk[3]])
    return ks, fill(1 / size(ks, 2), size(ks, 2))
end

"""
    SCCSettings

Settings of the self-consistent charges (tags `scc_*` of the Ewald block).
"""
struct SCCSettings
    coupling :: Float64
    reference :: String
    tol :: Float64
    maxiter :: Int64
    mixing :: Float64
    history :: Int64
    temperature :: Float64
    solver :: String
    exact_max_orbitals :: Int64
    probe_radius :: Float64
    probe_samples :: Int64
    klength :: Float64
end

SCCSettings(conf::Config) = SCCSettings(get_ewald_scc_coupling(conf), lowercase(get_ewald_scc_reference(conf)), get_ewald_scc_tol(conf),
                                        get_ewald_scc_maxiter(conf), get_ewald_scc_mixing(conf), get_ewald_scc_history(conf),
                                        get_ewald_scc_temperature(conf), lowercase(get_ewald_scc_solver(conf)),
                                        get_ewald_scc_exact_max_orbitals(conf), get_ewald_scc_probe_radius(conf),
                                        get_ewald_scc_probe_samples(conf),
                                        get_ewald_scc_klength(conf))

"""
    SCCStructure(cr, strc, basis, conf, ions; settings, nref_species)

Self-consistent charges of the structure `strc` with the `ChargeResponse` `cr` (see `SCCStructure`). The reference
electrons come from `nref_species` (species => electrons, `scc_reference = fit`; NaN if unknown) or from `nelec` of the
atom blocks (`atoms`).
"""
function SCCStructure(cr, strc, basis, conf, ions; settings, nref_species)
    soc = get_soc(conf)
    _, oatom_strc = orbital_labels(strc, basis, soc=soc)
    pos_in_ions = Dict(a => k for (k, a) in enumerate(ions))
    oatom = [pos_in_ions[a] for a in oatom_strc]
    species = get_ion_types(strc.ions)[ions]
    nref = settings.reference == "atoms" ? [atom_nelec(conf, strc, basis, a) for a in ions] :
                                           [get(nref_species, t, NaN) for t in species]
    ks, wk = scc_kgrid(strc.lattice, settings.klength)
    return SCCStructure(cr, ions, oatom, structure_nelec(conf, strc, basis), nref, species, ks, wk, nothing, UInt64(0), 0,
                        [SVector{3, Float64}(r) for r in get_ion_positions(strc.ions, apply_distortion=true)[ions]],
                        Matrix{Float64}(strc.lattice))
end

"""
    atom_nelec(conf, strc, basis, a)

Electrons of atom `a` of `strc` in the orbitals of its basis (`nelec` of its atom block, as `structure_nelec`).
"""
function atom_nelec(conf, strc, basis, a)
    ls(orbs) = union((o.type.l == -1 ? [0, 1] : o.type.l == -2 ? [0, 1, 2] : [o.type.l] for o in orbs)...)
    return get_nelec(conf, number_to_element(strc.ions[a].type), ls(basis.orbitals[a]))
end

"""
    AndersonMixer(n, history, mixing)

Anderson (Pulay) mixing of a fixed-point iteration x → g(x) with residual r = g(x) − x: the next x minimizes the residual
in the span of the last `history` steps and adds `mixing` times the mixed residual.
"""
mutable struct AndersonMixer
    history :: Int64
    mixing :: Float64
    dx :: Vector{Vector{Float64}}
    dr :: Vector{Vector{Float64}}
    xlast :: Vector{Float64}
    rlast :: Vector{Float64}
end

AndersonMixer(history, mixing) = AndersonMixer(history, mixing, Vector{Float64}[], Vector{Float64}[], Float64[], Float64[])

"""
    mix!(m::AndersonMixer, x, r)

The next point of the fixed-point iteration from the current point `x` and residual `r` (see `AndersonMixer`).
"""
function mix!(m::AndersonMixer, x, r)
    if !isempty(m.xlast) && m.history > 0
        push!(m.dx, x .- m.xlast); push!(m.dr, r .- m.rlast)
        length(m.dx) > m.history && (popfirst!(m.dx); popfirst!(m.dr))
    end
    m.xlast = copy(x); m.rlast = copy(r)
    isempty(m.dx) && return x .+ m.mixing .* r
    R = reduce(hcat, m.dr); X = reduce(hcat, m.dx)
    θ = (R' * R + 1e-12 * tr(R' * R) / size(R, 2) * I) \ (R' * r)
    return x .- X * θ .+ m.mixing .* (r .- R * θ)
end

"""
    scc_model(ham) -> Union{EwaldOnsites, Nothing}

The Ewald model of the effective Hamiltonian `ham` if it has self-consistent charges (`charge_response = scc`).
"""
function scc_model(ham)
    n = findfirst(m -> m isa EwaldOnsites && m.charge_response == "scc", ham.models)
    return isnothing(n) ? nothing : ham.models[n]
end

"""
    orbital_couplings(ewald, index; soc=false)

The coupling γ of every orbital (with spin for SOC) of structure `index`.
"""
function orbital_couplings(ewald, index; soc=false)
    γ = couplings(ewald)[ewald.coupling_per_strc[index]]
    return soc ? repeat(γ, inner=2) : collect(γ)
end

"""
    run_scc!(ham, index; force=false, verbosity=0)

Self-consistent charges of structure `index` of the effective Hamiltonian `ham` (`charge_response = scc`): the potential
`x` of the charges δq = n⁰ − n of the electrons n of the atoms (and of the dipoles they induce) is iterated with Anderson
mixing until it changes by less than `scc_tol`, with the Hamiltonian on the scc k-grid and the on-site shift −γ x (see
the header of `ewald_response.jl`). The result is stored in the Ewald model (`scc_potentials`) and enters every later
Hamiltonian of the structure (also on devices). Skipped if the parameters of all models are unchanged since the last
solution (unless `force`). The last potential is the start of the next iteration.
"""
function run_scc!(ham, index; force=false, verbosity=0)
    ewald = scc_model(ham)
    isnothing(ewald) && return nothing
    sc = ewald.scc[index]; s = ewald.scc_settings
    h = hash(map(get_params, ham.models))
    !force && sc.hash == h && return nothing
    any(isnan, sc.nref) && error("charge_response = scc with scc_reference = fit needs the reference electrons of the species " *
        "(reference_electrons in the atom blocks): they are set by a fit and written to its parameter file and model file; " *
        "use init_params or load_model of a fit, or scc_reference = atoms.")
    γo = orbital_couplings(ewald, index, soc=ham.soc)
    x0 = copy(ewald.scc_potentials[index])
    Hk0 = get_hamiltonian(ham, index, sc.ks; scc=false)
    spin = ham.soc ? 1 : 2
    mixer = AndersonMixer(s.history, s.mixing)
    x = copy(x0); converged = false; res = Inf; it = 0; method = ""
    best = (res=Inf, x=copy(x0))
    δq = zeros(natoms(sc.cr.op))
    for outer it in 1:s.maxiter
        n, _, method = atom_electrons(Hk0, -γo .* (x .- x0)[sc.oatom], sc, s; spin=spin)
        δq[sc.ions] .= sc.nref .- n
        xnew = s.coupling .* charge_potential!(sc.cr, δq)[sc.ions]
        r = xnew .- x
        res = maximum(abs, r; init=0.0)
        if res < s.tol
            x = xnew; converged = true; break
        end
        res < best.res && (best = (res=res, x=copy(x)))
        if res > 3 * best.res                         # charge sloshing: restart from the best point with less mixing
            x = copy(best.x)
            mixer = AndersonMixer(s.history, max(mixer.mixing / 2, 1e-3))
            continue
        end
        x = mix!(mixer, x, r)
    end
    converged || (x = best.x)
    converged || @warn "Self-consistent charges of structure $index not converged in $(s.maxiter) iterations (largest " *
                       "change of the potential $(round(res, sigdigits=3)) V > scc_tol = $(s.tol))." maxlog=10
    verbosity > 1 && @printf("  SCC structure %d: %d iterations (%s), max |δq| %.4f e, max |x| %.4f V\n", index, it, method,
                             maximum(abs, δq; init=0.0), maximum(abs, x; init=0.0))
    ewald.scc_potentials[index] = x
    sc.hash = h; sc.niter = it
    isnothing(ham.device_ctx) || refresh_ewald_block!(ham, index)
    return nothing
end

"""
    refresh_ewald_block!(ham, index)

Write the current potentials of the Ewald model (with the self-consistent charges) of structure `index` into the
coefficients of its block of the device linear map, so that device Hamiltonians and gradients include them. With a charge
response, every diagonal entry has exactly one Ewald coefficient (no first-order dipole columns).
"""
function refresh_ewald_block!(ham, index)
    m = findfirst(model -> model isa EwaldOnsites, ham.models)
    ewald = ham.models[m]
    lmap = ham.device_ctx.maps[index]
    block = only(b for b in lmap.blocks if b isa DeviceSparseBlock && b.model_index == m)
    v = Float64[]
    for (i, ϕ) in enumerate(ewald.potentials[index] .+ ewald.scc_potentials[index]), _ in 1:ewald.norb_per_strc[index][i]
        ham.soc ? append!(v, (-ϕ, -ϕ)) : push!(v, -ϕ)
    end
    rows = to_host(lmap.I)
    rowptr = to_host(block.rowptr); tcol = to_host(block.t_colval)
    nz = zeros(length(block.nzval))
    for e in 1:length(rowptr)-1, k in rowptr[e]:rowptr[e+1]-1
        nz[k] = v[rows[e]]
    end
    copyto!(block.nzval, nz)
    copyto!(block.t_nzval, [v[rows[e]] for e in tcol])
    return nothing
end

"""
    init_scc_reference!(ham, comm, conf; rank=0)

Reference electrons of the self-consistent charges in a fit (`scc_reference = fit`) for the species that have none: the
mean electrons of the atoms of each species in the training structures of `ham` (over all ranks of `comm`) without the
self-consistent charges. They are set in the atom blocks of `conf` (`reference_electrons`), so that the parameter file and
the model file of the fit contain them, and used for all structures.
"""
function init_scc_reference!(ham, comm, conf; rank=0)
    ewald = scc_model(ham)
    (isnothing(ewald) || ewald.scc_settings.reference ≠ "fit") && return nothing
    species = ewald.species
    missing_species = filter(t -> !haskey(ewald.reference_electrons, t), species)
    isempty(missing_species) && return nothing
    sums = zeros(length(species)); counts = zeros(length(species))
    for index in 1:ham.Nstrc
        sc = ewald.scc[index]
        Hk = get_hamiltonian(ham, index, sc.ks; scc=false)
        n, _, _ = atom_electrons(Hk, zeros(hamiltonian_size(Hk)), sc, ewald.scc_settings; spin=ham.soc ? 1 : 2)
        for (a, t) in enumerate(sc.species)
            k = findfirst(==(t), species); sums[k] += n[a]; counts[k] += 1
        end
    end
    sums = MPI.Allreduce(sums, +, comm); counts = MPI.Allreduce(counts, +, comm)
    for (k, t) in enumerate(species)
        haskey(ewald.reference_electrons, t) && continue
        ewald.reference_electrons[t] = sums[k] / max(counts[k], 1)
        set_value!(conf, "reference_electrons", number_to_element(t), ewald.reference_electrons[t])
    end
    for sc in ewald.scc
        sc.nref = [ewald.reference_electrons[t] for t in sc.species]
    end
    if rank == 0 && get_verbosity(conf) > 0
        println("Reference electrons of the self-consistent charges (training structures): ",
                join(["$(number_to_element(t)) $(round(ewald.reference_electrons[t], digits=5))" for t in species], ", "))
    end
    return nothing
end

"""
    get_scc_reference(ham)

The reference electrons per species of the self-consistent charges of `ham` (e.g. of the training set, for the
validation set of a fit); `nothing` without self-consistent charges.
"""
get_scc_reference(ham) = (ewald = scc_model(ham); isnothing(ewald) ? nothing : copy(ewald.reference_electrons))
