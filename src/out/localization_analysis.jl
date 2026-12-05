# Participation ratio, species weights and band edges of the states around the target of a standard run
# (`localization = true`); each state is reduced to its atom weights right after the diagonalization.

"""
    atom_weights(U, atoms) -> Vector{Float64}

Weights `w_a = Σ_{o ∈ a} |U[o]|²` of a normalized eigenstate (coefficients `U` on the orbitals in the order of the
Hamiltonian) on every atom: `atoms[o]` is the atom of orbital `o` (from [`orbital_labels`](@ref)). With SOC, both spinor
orbitals of a spatial orbital contribute to the weight of their atom.
"""
function atom_weights(U::AbstractVector, atoms)
    w = zeros(maximum(atoms))
    for (o, a) in enumerate(atoms)
        w[a] += abs2(U[o])
    end
    return w
end

"""
    participation_ratio(w) -> Float64

Participation ratio `PR = (Σ_a w_a)² / Σ_a w_a²` of the atom weights `w`: 1 for a state on a single atom, `N` for a state
spread evenly over `N` atoms, NaN without weight.
"""
participation_ratio(w) = sum(w)^2 / sum(abs2, w)

"""
    band_edges(E, target) -> (vbm, cbm, straddled)

Band edges of the eigenvalues `E` (ascending) of one k-point around `target`: VBM is the highest state below the
target, CBM the lowest state above. `straddled` is false if all states lie on one side of the target (VBM and CBM are
NaN then).
"""
function band_edges(E::AbstractVector, target)
    below = E .< target
    (any(below) && !all(below)) || return (NaN, NaN, false)
    return (maximum(E[below]), minimum(E[.!below]), true)
end

"""
    states_near(E, center, neig) -> Vector{Int}

Indices of the (at most) `neig` eigenvalues `E` closest to `center`, sorted by energy.
"""
states_near(E, center, neig) = sort(sortperm(abs.(E .- center))[1:min(neig, length(E))])

"""
    gap_center(Es, nelec, soc) -> Float64

Middle of the band gap of the eigenvalues `Es` (all states, `(Nε, Nk)`) at `nelec` electrons: the states hold one
(`soc`) or two electrons. Warns if the highest occupied state lies above the lowest unoccupied one (no gap).
"""
function gap_center(Es, nelec, soc)
    nocc = occupied_states(nelec, soc)
    vbm, cbm = maximum(Es[nocc, :]), minimum(Es[nocc+1, :])
    cbm > vbm || @warn "eig_target = auto: no band gap at nelec = $nelec (VBM $vbm eV, CBM $cbm eV)."
    return (vbm + cbm) / 2
end

"""
    kpm_gap_center(Hk, nelec, soc; moments=512, vectors=4) -> Float64

Middle of the band gap of the sparse Hamiltonians `Hk` (one per k-point) at `nelec` electrons from a KPM DOS (see
`kpm_fermi_energy`), without diagonalization: linear in the number of orbitals, for the target of the sparse eigensolver.
The stochastic trace needs many orbitals; see `sparse_gap_center` for small Hamiltonians.
"""
function kpm_gap_center(Hk, nelec, soc; moments=512, vectors=4)
    occupied_states(nelec, soc)
    Hs = [sparse(H) for H in Hk]
    bounds = map(Hs) do H
        x0 = rand(Random.MersenneTwister(1), ComplexF64, size(H, 1))
        (real(eigsolve(x -> hermitian_mul(H, x), x0, 1, :SR, ishermitian=true, verbosity=0)[1][1]),
         real(eigsolve(x -> hermitian_mul(H, x), x0, 1, :LR, ishermitian=true, verbosity=0)[1][1]))
    end
    Emin, Emax = minimum(first.(bounds)), maximum(last.(bounds))
    center, halfwidth = (Emin + Emax) / 2, (Emax - Emin) / 2 * (1 + 3π / moments) / 0.99
    energies = range(center - 0.99halfwidth, center + 0.99halfwidth, length=8moments)
    dos = zeros(length(energies))
    for H in Hs
        H̃ = (H - center * I) ./ halfwidth
        μ, _, _ = kpm_moments(H̃, H̃, Vector{Int}[], Tuple{Int,Int}[], moments, vectors)
        dos .+= (soc ? 1 : 2) / length(Hs) .* vec(kpm_reconstruct(μ, energies, center, halfwidth))
    end
    target = kpm_fermi_energy(energies, dos, nelec, tol=max(0.01, 3 / sqrt(size(Hs[1], 1) * vectors)))
    interpolate_at(energies, dos, target) < 1e-2 * maximum(dos) ||
        @warn "eig_target = auto: no band gap found at nelec = $nelec (target $target eV inside a band)."
    return target
end

"""
    sparse_gap_center(Hk, nelec, soc; exact_max=4000) -> Float64

Middle of the band gap of the sparse Hamiltonians `Hk` at `nelec` electrons: from all eigenvalues (`gap_center`) up to
`exact_max` orbitals, from a KPM DOS (`kpm_gap_center`) above.
"""
function sparse_gap_center(Hk, nelec, soc; exact_max=4000)
    size(first(Hk), 1) > exact_max && return kpm_gap_center(Hk, nelec, soc)
    return gap_center(stack(eigvals(Hermitian(Matrix(H))) for H in Hk), nelec, soc)
end

"""
    structure_nelec(conf, strc, basis) -> Float64

Electrons of the structure `strc` in the orbitals of its `basis`: the sum of `nelec` of the atom blocks (see
[`get_nelec`](@ref)) over its atoms; hybrid orbitals count with all their angular momenta (sp3: s and p).
"""
function structure_nelec(conf, strc, basis)
    ls(orbs) = union((o.type.l == -1 ? [0, 1] : o.type.l == -2 ? [0, 1, 2] : [o.type.l] for o in orbs)...)
    return sum(get_nelec(conf, number_to_element(ion.type), ls(basis.orbitals[i])) for (i, ion) in enumerate(strc.ions))
end

"""
    occupied_states(nelec, soc) -> Int

Number of occupied states per k-point for `nelec` electrons (one per state with SOC, two without).
"""
function occupied_states(nelec, soc)
    nocc = nelec / (soc ? 1 : 2)
    isinteger(nocc) || error("eig_target = auto: $nelec electrons do not fill whole states$(soc ? "" : " (two electrons per state without SOC)"); set nelec in the atom blocks.")
    return Int(nocc)
end

"""
    LocalizationResult

Localization analysis of one structure (`localization = true`): `energies`, `participation_ratio` and
`localization_length` are `(nkeep, Nk)` matrices with one row per kept state (the `neig` states closest to the target)
and one column per k-point; `species_weight` and `species_pr` are
`(nspecies, nkeep, Nk)` with the weight of every state on each element of `species` and the participation ratio within
each element. `vbm`, `cbm`, `gap`, `midgap`, `pr_vbm`, `pr_cbm` and `targets` (the target used) are per k-point; the
edges are NaN where the states do not straddle the target. `natoms` and `volume` (Angstrom³) give the cell size used
for the localization length; `species_counts[p]` is the number of atoms of element `species[p]`.
"""
struct LocalizationResult
    energies :: Matrix{Float64}
    participation_ratio :: Matrix{Float64}
    localization_length :: Matrix{Float64}
    species :: Vector{String}
    species_counts :: Vector{Int}
    species_weight :: Array{Float64, 3}
    species_pr :: Array{Float64, 3}
    vbm :: Vector{Float64}
    cbm :: Vector{Float64}
    gap :: Vector{Float64}
    midgap :: Vector{Float64}
    pr_vbm :: Vector{Float64}
    pr_cbm :: Vector{Float64}
    targets :: Vector{Float64}
    natoms :: Int
    volume :: Float64
end

"""
    analyze_localization(Es, vs, atoms, elements, volume, target; neig) -> LocalizationResult

Localization analysis of one structure: `Es` (`(N, Nk)` eigenvalues, ascending per k-point) and `vs`
(`(Nε, N, Nk)` eigenvectors) around `target`; `atoms` and `elements` map the orbitals to atoms and elements (from
[`orbital_labels`](@ref) and the structure) and `volume` is the cell volume in Angstrom³. For every k-point, the `neig`
states closest to the target are kept. Per kept state: energy, participation ratio over atoms, localization
length `(PR · V / N)^(1/3)` (edge of the cube holding PR atoms), weight `W_p` per element `p` and participation ratio
within each element (of the weights on `p` alone; NaN without weight on `p`).
"""
function analyze_localization(Es, vs, atoms, elements, volume, target; neig)
    Nk = size(Es, 2)
    species = sort(unique(elements))
    members = [findall(==(s), elements) for s in species]
    natoms = length(elements)
    nkeep = min(neig, size(Es, 1))
    E = fill(NaN, nkeep, Nk); PR = fill(NaN, nkeep, Nk)
    SW = fill(NaN, length(species), nkeep, Nk); SPR = fill(NaN, length(species), nkeep, Nk)
    vbm = fill(NaN, Nk); cbm = fill(NaN, Nk); pr_vbm = fill(NaN, Nk); pr_cbm = fill(NaN, Nk)
    for k in 1:Nk
        Ek = Es[:, k]
        vbm[k], cbm[k], straddled = band_edges(Ek, target)
        if straddled
            iv = findlast(<(target), Ek)
            pr_vbm[k] = participation_ratio(atom_weights(vs[:, iv, k], atoms))
            pr_cbm[k] = participation_ratio(atom_weights(vs[:, iv+1, k], atoms))
        end
        for (m, n) in enumerate(states_near(Ek, target, neig))
            w = atom_weights(vs[:, n, k], atoms)
            E[m, k] = Ek[n]; PR[m, k] = participation_ratio(w)
            for (p, ind) in enumerate(members)
                SW[p, m, k] = sum(w[ind]); SPR[p, m, k] = participation_ratio(w[ind])
            end
        end
    end
    L = (PR .* volume ./ natoms) .^ (1 / 3)
    return LocalizationResult(E, PR, L, species, length.(members), SW, SPR, vbm, cbm, cbm .- vbm, (vbm .+ cbm) ./ 2,
                              pr_vbm, pr_cbm, fill(target, Nk), natoms, volume)
end

"""
    write_localization(file, result, system, config_index, ks; neig, soc)

Write the [`LocalizationResult`](@ref) of one structure to the HDF5 file `file` under the group `"\$config_index"`
(`"\$(system)_\$config_index"` for named systems), following the conventions of `dos.h5`: datasets `energies`,
`participation_ratio`, `localization_length` (`(nkeep, Nk)`), the groups `species_weight` and `species_pr` (one dataset
per element), `vbm`, `cbm`, `gap`, `midgap`, `pr_vbm`, `pr_cbm`, `eig_targets` (per k-point) and `kpoints`; attributes
`system`, `config_index`, `natoms`, `volume`, `species`, `species_counts` (atoms per element, aligned with `species`),
`neig`, `soc` and `units`.
"""
function write_localization(file, result, system, config_index, ks; neig, soc)
    h5open(file, "cw") do f
        g = create_group(f, system == "" ? "$config_index" : "$(system)_$config_index")
        g["energies"] = result.energies
        g["participation_ratio"] = result.participation_ratio
        g["localization_length"] = result.localization_length
        g["vbm"] = result.vbm; g["cbm"] = result.cbm; g["gap"] = result.gap; g["midgap"] = result.midgap
        g["pr_vbm"] = result.pr_vbm; g["pr_cbm"] = result.pr_cbm
        g["eig_targets"] = result.targets
        g["kpoints"] = ks
        gs = create_group(g, "species_weight")
        for (p, s) in enumerate(result.species); gs[s] = result.species_weight[p, :, :]; end
        gp = create_group(g, "species_pr")
        for (p, s) in enumerate(result.species); gp[s] = result.species_pr[p, :, :]; end
        attrs = attributes(g)
        attrs["system"] = system
        attrs["config_index"] = config_index
        attrs["natoms"] = result.natoms
        attrs["volume"] = result.volume
        attrs["species"] = result.species
        attrs["species_counts"] = result.species_counts
        attrs["neig"] = neig
        attrs["soc"] = soc
        attrs["units"] = "energies in eV; localization_length and volume in Angstrom"
    end
end

"""
    write_localization_header(file, conf)

Write the file-level attributes of `localization.h5`: `units`, `neig`, `eig_target` (NaN for `auto`;
the targets per structure are in `eig_targets`) and `soc`.
"""
function write_localization_header(file, conf)
    h5open(file, "cw") do f
        attrs = attributes(f)
        attrs["units"] = "energies in eV; localization_length and volume in Angstrom; kpoints in reciprocal lattice units"
        attrs["neig"] = get_neig(conf)
        attrs["eig_target"] = get_eig_target(conf)
        attrs["soc"] = get_soc(conf)
    end
end
