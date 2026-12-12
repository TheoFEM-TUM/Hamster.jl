# Electrons of the atoms of a structure (diagonal of the density matrix summed over the orbitals of every atom, in the
# orthogonal basis of the Hamiltonian) at an electronic temperature kT, for the self-consistent charges of the Ewald
# model (`charge_response = scc`):
#
#   exact:      diagonalization of H(k) on a k-grid, Fermi level from the electron count, n_o = Σ_k w_k Σ_n f_nk |v_onk|²
#   chebyshev:  f(H) = Σ_m c_m(μ) T_m(H̃) (Chebyshev expansion of the Fermi function on the rescaled spectrum), applied to
#               probe vectors: the atoms are coloured such that atoms of one colour are farther apart than the probe
#               radius, and one probe vector per colour and orbital slot has ones on that orbital of all atoms of the
#               colour. [T_m(H̃) v]_o is then the diagonal element up to the density matrix beyond the probe radius, which
#               decays exponentially in insulators. The moments of all orbitals are stored, so the Fermi level follows by
#               bisection without further products with H. The cost is linear in the number of atoms.
#
# Both run on the CPU and on devices (`DeviceHk`, sparse products with `block_matvec!`).

"""
    fermi_occupations(Es, wk, nelec, kT, spin) -> (f, μ)

Fermi-Dirac occupations `f` (same shape as the eigenvalues `Es`, states × k-points, including the k-point weights `wk`
and the spin factor `spin`) and the chemical potential `μ` for `nelec` electrons at the temperature `kT` (eV),
by bisection.
"""
function fermi_occupations(Es, wk, nelec, kT, spin)
    count(μ) = spin * sum(wk[k] * fermi_dirac(Es[n, k], μ, kT) for n in axes(Es, 1), k in axes(Es, 2))
    lo, hi = minimum(Es) - 20kT, maximum(Es) + 20kT
    nmax = spin * size(Es, 1)
    nelec ≤ nmax || error("$nelec electrons do not fit into the $(size(Es, 1)) orbitals of the Hamiltonian.")
    for _ in 1:200
        μ = (lo + hi) / 2
        count(μ) < nelec ? (lo = μ) : (hi = μ)
        hi - lo < 1e-12 * max(1, abs(μ)) && break
    end
    μ = (lo + hi) / 2
    return [spin * wk[k] * fermi_dirac(Es[n, k], μ, kT) for n in axes(Es, 1), k in axes(Es, 2)], μ
end

"""
    fermi_dirac(E, μ, kT)

Fermi-Dirac occupation of the energy `E` at the chemical potential `μ` and temperature `kT` (eV).
"""
fermi_dirac(E, μ, kT) = (x = (E - μ) / kT; x > 40 ? 0.0 : x < -40 ? 1.0 : 1 / (1 + exp(x)))

"""
    orbital_electrons(vs, F) -> Vector{Float64}

Electrons of every orbital, `Σ_k Σ_n F[n, k] |vs[o, n, k]|²` for the eigenvectors `vs` (orbitals × states × k-points,
host or device) and the occupations `F` (from `fermi_occupations`).
"""
function orbital_electrons(vs, F)
    n = zeros(size(vs, 1))
    for k in axes(vs, 3)
        nz = findall(>(1e-14), view(F, :, k))       # only the occupied states
        isempty(nz) && continue
        v = view(vs, :, first(nz):last(nz), k)
        n .+= to_host(abs2.(v) * to_device(vs, F[first(nz):last(nz), k]))
    end
    return n
end

"""
    exact_electrons(Hk, shift, wk, nelec, kT, spin) -> (n_orbital, μ)

Electrons of every orbital from the diagonalization of the Hamiltonians `Hk` (vector of host matrices, or `DeviceHk`)
with the diagonal `shift` added (eV per orbital).
"""
function exact_electrons(Hk::AbstractVector{<:AbstractMatrix}, shift, wk, nelec, kT, spin)
    H = [Matrix{ComplexF64}(h) + Diagonal(shift) for h in Hk]
    Es, vs = diagonalize(H)
    F, μ = fermi_occupations(Es, wk, nelec, kT, spin)
    return orbital_electrons(vs, F), μ
end

function exact_electrons(Hk::DeviceHk, shift, wk, nelec, kT, spin)
    Hs = shifted_device_hamiltonian(Hk, shift)
    Es, vs = device_eigen(Hs, Dense(); vectors=true)
    F, μ = fermi_occupations(Es, wk, nelec, kT, spin)
    return orbital_electrons(vs, F), μ
end

"""
    shifted_device_hamiltonian(Hk, shift) -> DeviceHk

Copy of the device Hamiltonians `Hk` with `shift` (host vector, eV per orbital) added to the diagonal of every k-point.
"""
function shifted_device_hamiltonian(Hk::DeviceHk, shift)
    nzval = copy(Hk.nzval)
    s = to_device(Hk.nzval, ComplexF64.(shift))
    launch_kernel!(add_diagonal_kernel!, nzval, (length(Hk.diag_pos), size(nzval, 2)), Hk.diag_pos, s)
    return DeviceHk(Hk.Nε, Hk.rowptr, Hk.colval, Hk.rowval, Hk.diag_pos, nzval, Hk.sp_diag)
end

# ======================================================================================================================
# Chebyshev expansion of the Fermi operator with probe vectors
# ======================================================================================================================

"""
    ProbeSet(orbitals, phases, blocks, ncolors, samples)

Probe vectors of the Chebyshev electrons: probe vector `p` has the entries `phases[p]` (random phases e^{iθ}) at the
orbitals `orbitals[p]`; the vectors are processed in `blocks` (ranges of probes). Each colour and orbital slot has
`samples` vectors with independent phases.
"""
struct ProbeSet
    orbitals :: Vector{Vector{Int64}}
    phases :: Vector{Vector{ComplexF64}}
    blocks :: Vector{UnitRange{Int64}}
    ncolors :: Int64
    samples :: Int64
end

"""
    probe_colors(positions, lattice, radius) -> (colors, ncolors)

Greedy distance colouring of the atoms at `positions` in the periodic cell `lattice`: two atoms closer than `radius`
(any periodic images) get different colours. An atom closer than `radius` to its own image cannot be separated from
it; with Bloch sums at several k-points this is exact. Linear in the number of atoms (neighbour grid).
"""
function probe_colors(positions, lattice, radius)
    N = length(positions)
    pos = [Vector{Float64}(r) for r in positions]
    Rs = ewald_translation_vectors(pos, lattice, radius)
    grid = PointGrid(reduce(hcat, pos), frac_to_cart(Rs, lattice), grid_size=radius)
    Ts = frac_to_cart(Rs, lattice)
    colors = zeros(Int64, N)
    cell_of = Dict{Int64, SVector{3, Int64}}()
    for (gp, inds) in grid.dict0, i in inds; cell_of[i] = gp; end
    used = Int64[]
    for i in 1:N
        empty!(used)
        for nn in nn_grid_points(cell_of[i], grid.dictR), (j, R) in grid.dictR[nn]
            (j == i || colors[j] == 0) && continue
            norm(pos[i] - apply_pbc(pos[j], Ts[:, R])) < radius && push!(used, colors[j])
        end
        c = 1
        while c in used; c += 1; end
        colors[i] = c
    end
    return colors, maximum(colors; init=0)
end

"""
    ProbeSet(positions, lattice, oatom, radius; samples=1, blocksize=64, rng=Random.Xoshiro(2718))

The probe vectors of the atoms at `positions` (colouring with `probe_colors`) for the orbitals with the atoms `oatom`
(orbitals of an atom are contiguous): `samples` vectors per colour and orbital slot, with random phases on the atoms.
The diagonal element of an orbital is exact for every phase; the contributions of the other atoms of its probe (farther
than `radius`) average out instead of adding up in nearly periodic structures.
"""
function ProbeSet(positions, lattice, oatom, radius; samples=1, blocksize=64, rng=Random.Xoshiro(2718))
    colors, nc = probe_colors(positions, lattice, radius)
    first_orbital = Dict{Int64, Int64}()
    for (o, a) in enumerate(oatom); haskey(first_orbital, a) || (first_orbital[a] = o); end
    probes = Dict{Tuple{Int64, Int64}, Vector{Int64}}()
    for (o, a) in enumerate(oatom)
        push!(get!(probes, (colors[a], o - first_orbital[a] + 1), Int64[]), o)
    end
    sorted = [probes[key] for key in sort(collect(keys(probes)))]
    np = length(sorted)
    orbitals = repeat(sorted, samples)              # sample-major: every block within one sample, so that an orbital
    phases = [cis.(2π .* rand(rng, length(o))) for o in orbitals]   # occurs at most once per block (accumulate_moment!)
    blocks = [s * np + i : s * np + min(i + blocksize - 1, np) for s in 0:samples-1 for i in 1:blocksize:np]
    return ProbeSet(orbitals, phases, blocks, nc, samples)
end

"""
    chebyshev_fermi_coefficients(μ, kT, center, halfwidth, M) -> Vector{Float64}

Chebyshev coefficients c_0 … c_{M-1} of the Fermi function f(E) = 1 / (1 + exp((E − μ)/kT)) of E = center + halfwidth x
on [−1, 1] (Chebyshev-Gauss quadrature with 2M nodes).
"""
function chebyshev_fermi_coefficients(μ, kT, center, halfwidth, M)
    Nq = 2M
    θ = [π * (j + 0.5) / Nq for j in 0:Nq-1]
    fx = [fermi_dirac(center + halfwidth * cos(t), μ, kT) for t in θ]
    return [(m == 0 ? 1.0 : 2.0) / Nq * sum(fx[j] * cos(m * θ[j]) for j in eachindex(θ)) for m in 0:M-1]
end

"""
    chebyshev_order(halfwidth, kT; tol=1e-8)

Number of Chebyshev moments for the Fermi function of width `kT` on a spectrum of half width `halfwidth`: the error of
the expansion decays roughly as exp(−M π kT / halfwidth).
"""
chebyshev_order(halfwidth, kT; tol=1e-8) = clamp(ceil(Int, -log(tol) * halfwidth / (π * kT)) + 10, 20, 20000)

"""
    chebyshev_electrons(ops, proto, Nε, wk, probes, nelec, kT, spin) -> (n_orbital, μ, M)

Electrons of every orbital from the Chebyshev expansion of the Fermi operator (see the header of `populations.jl`) with
the operators `ops` (one per k-point, `block_matvec!`) on arrays like `proto` (host or device), the k-point weights `wk`
and the probe vectors `probes`. Spectral bounds from short Lanczos runs; the number of moments from `chebyshev_order`; the
chemical potential from `probe_chemical_potential` (in the middle of the gap of an insulator).
"""
function chebyshev_electrons(ops, proto, Nε, wk, probes::ProbeSet, nelec, kT, spin)
    Emin, Emax = Inf, -Inf
    for op in ops
        lo, hi, _, _ = lanczos_spectrum(op, proto, Nε; nvec=2, steps=40)
        Emin = min(Emin, lo); Emax = max(Emax, hi)
    end
    center = (Emax + Emin) / 2
    halfwidth = (Emax - Emin) / 2 * 1.02 + 1e-3
    M = chebyshev_order(halfwidth, kT)
    D = to_device(proto, zeros(M, Nε))               # D[m, o] = Σ_k w_k mean_p Re conj(v_po) [T_m(H̃_k) v_p]_o
    for (k, op) in enumerate(ops), blk in probes.blocks
        nb = length(blk)
        rows = Int32[]; orbs = Int32[]; phs = ComplexF64[]
        X0 = zeros(ComplexF64, nb, Nε)
        for (r, p) in enumerate(blk), (o, ph) in zip(probes.orbitals[p], probes.phases[p])
            X0[r, o] = ph; push!(rows, r); push!(orbs, o); push!(phs, conj(ph))
        end
        X0 = to_device(proto, X0); drows = to_device(proto, rows); dorbs = to_device(proto, orbs); dphs = to_device(proto, phs)
        w = wk[k] / probes.samples
        Tprev = X0; Tcur = similar(X0); Tnext = similar(X0)
        accumulate_moment!(D, 1, Tprev, drows, dorbs, dphs, w)
        M ≥ 2 || continue
        block_matvec!(Tcur, op, Tprev, 1 / halfwidth, center)
        accumulate_moment!(D, 2, Tcur, drows, dorbs, dphs, w)
        for m in 3:M
            block_matvec!(Tnext, op, Tcur, 2 / halfwidth, center, -1, Tprev)
            accumulate_moment!(D, m, Tnext, drows, dorbs, dphs, w)
            Tprev, Tcur, Tnext = Tcur, Tnext, Tprev
        end
    end
    Dh = to_host(D)
    total = spin .* vec(sum(Dh, dims=2))
    # electron count Σ_m c_m(μ) total_m with the quadrature of `chebyshev_fermi_coefficients`, summed over m once
    Nq = 2M
    θ = [π * (j + 0.5) / Nq for j in 0:Nq-1]
    g = [sum((m == 0 ? 1.0 : 2.0) / Nq * cos(m * t) * total[m+1] for m in 0:M-1) for t in θ]
    E = center .+ halfwidth .* cos.(θ)
    count(μ) = sum(fermi_dirac(E[j], μ, kT) * g[j] for j in eachindex(g))
    μ = probe_chemical_potential(count, Emin, Emax, kT, nelec)
    c = chebyshev_fermi_coefficients(μ, kT, center, halfwidth, M)
    return spin .* vec(transpose(c) * Dh), μ, M
end

"""
    probe_chemical_potential(count, Emin, Emax, kT, nelec) -> μ

Chemical potential for the electron count `count(μ)` of the Chebyshev expansion with probe vectors, whose small error
(the density matrix beyond the probe radius) shifts the count by a fraction of an electron. On a grid of spacing kT/4,
the regions where the count is flat (density of states below 2 % of its mean) are gaps; if one of them has a count
within two electrons (or 1 %) of `nelec`, μ is its middle (insulator, independent of the error of the count), otherwise
the energy where the count reaches `nelec` (metal).
"""
function probe_chemical_potential(count, Emin, Emax, kT, nelec)
    grid = collect(range(Emin, Emax; step=kT / 4))
    c = count.(grid)
    function crossing(target)
        lo, hi = Emin - 20kT, Emax + 20kT
        for _ in 1:100
            m = (lo + hi) / 2
            count(m) < target ? (lo = m) : (hi = m)
            hi - lo < 1e-10 && break
        end
        return (lo + hi) / 2
    end
    length(grid) < 3 && return crossing(nelec)
    dos = diff(c) ./ (kT / 4)
    flat = dos .< 0.02 * (c[end] - c[1]) / (Emax - Emin)
    best, μ = Inf, crossing(nelec)
    i = 1
    while i ≤ length(flat)
        flat[i] || (i += 1; continue)
        j = i
        while j < length(flat) && flat[j+1]; j += 1; end
        mid = (grid[i] + grid[j+1]) / 2
        d = abs(count(mid) - nelec)
        if d < best && d ≤ max(2.0, 0.01 * nelec) && grid[j+1] - grid[i] ≥ 2kT
            best, μ = d, mid
        end
        i = j + 1
    end
    return μ
end

"""
    accumulate_moment!(D, m, T, rows, orbs, phases, w)

Add `w Re(phases[i] T[rows[i], orbs[i]])` to `D[m, orbs[i]]` for all probe orbitals of a block (host or device).
"""
accumulate_moment!(D, m, T, rows, orbs, phases, w) = launch_kernel!(accumulate_moment_kernel!, D, length(orbs), m, T, rows, orbs, phases, w)

"""
    chebyshev_operators(Hk, shift) -> (ops, proto)

The operators of the Chebyshev expansion for the Hamiltonians `Hk` (host matrices or `DeviceHk`) with the diagonal `shift`
added, and an array prototype for the work arrays.
"""
function chebyshev_operators(Hk::AbstractVector{<:AbstractMatrix}, shift)
    ops = [HermitianCSCOperator(SparseMatrixCSC{ComplexF64, Int64}(sparse(h) + spdiagm(0 => shift))) for h in Hk]
    return ops, Matrix{ComplexF64}(undef, 0, 0)
end

function chebyshev_operators(Hk::DeviceHk, shift)
    Hs = shifted_device_hamiltonian(Hk, shift)
    ops = [CSRBlockOperator(Hs.rowptr, Hs.colval, Hs.nzval[:, k]) for k in axes(Hs.nzval, 2)]
    return ops, similar(Hs.nzval, ComplexF64, 0, 0)
end

"""
    hamiltonian_size(Hk)

Dimension of the Hamiltonians `Hk` (vector of matrices or `DeviceHk`).
"""
hamiltonian_size(Hk::AbstractVector{<:AbstractMatrix}) = size(Hk[1], 1)
hamiltonian_size(Hk::DeviceHk) = Hk.Nε

"""
    atom_electrons(Hk, shift, scc, settings; spin) -> (n, μ, method)

Electrons of the atoms with orbitals of a structure (`scc::SCCStructure`, order of `scc.ions`) in the Hamiltonians `Hk`
on the scc k-grid with the diagonal `shift` (eV per orbital): `exact` diagonalization or `chebyshev` expansion, chosen with
`settings.solver` (`auto`: exact up to `settings.exact_max_orbitals` orbitals).
"""
function atom_electrons(Hk, shift, scc, settings; spin)
    Nε = hamiltonian_size(Hk)
    method = settings.solver == "auto" ? (Nε ≤ settings.exact_max_orbitals ? "exact" : "chebyshev") : settings.solver
    kT = settings.temperature
    if method == "exact"
        n_orb, μ = exact_electrons(Hk, shift, scc.wk, scc.nelec, kT, spin)
    else
        isnothing(scc.probes) && (scc.probes = ProbeSet(scc.positions, scc.lattice, scc.oatom, settings.probe_radius;
                                                        samples=settings.probe_samples))
        ops, proto = chebyshev_operators(Hk, shift)
        n_orb, μ, _ = chebyshev_electrons(ops, proto, Nε, scc.wk, scc.probes, scc.nelec, kT, spin)
    end
    n = zeros(length(scc.ions))
    for (o, a) in enumerate(scc.oatom); n[a] += n_orb[o]; end
    return n, μ, method
end
