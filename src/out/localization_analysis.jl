# Participation ratio, species weights and band edges of the eigenstates of a standard run (`localization = true`):
# for every structure and k-point, the states around the target are reduced to their atom weights right after the
# diagonalization (one pass over the orbitals per state, linear in the number of atoms), so that no eigenvectors of
# more than one structure are kept in memory.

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

Participation ratio `PR = 1 / Σ_a w_a²` of the atom weights `w` of a state (normalized here over the atoms, so that
`Σ_a w_a = 1`): 1 for a state on a single atom, `N` for a state spread evenly over `N` atoms.
"""
participation_ratio(w) = inv(sum(abs2, w ./ sum(w)))

"""
    species_index(elements, species) -> Vector{Int}

Index into `species` (e.g. `["Br", "Cs", "Pb"]`) of every atom with element `elements[a]`.
"""
species_index(elements, species) = [findfirst(==(el), species) for el in elements]

"""
    species_weights(w, atom_species, nspecies) -> Vector{Float64}

Weight `W_p = Σ_{a ∈ p} w_a` of a state on every species `p` (`atom_species[a]`: index of the element of atom `a`).
The weights sum to the total weight of the state (1 for a normalized state).
"""
function species_weights(w, atom_species, nspecies)
    W = zeros(nspecies)
    for (a, p) in enumerate(atom_species)
        W[p] += w[a]
    end
    return W
end

"""
    species_participation_ratio(w, atom_species, p) -> Float64

Participation ratio of a state within the species `p`: `PR_p = 1 / Σ_{a ∈ p} (w_a / W_p)²` with `W_p = Σ_{a ∈ p} w_a`,
i.e. the participation ratio of the state restricted to the atoms of element `p` and renormalized there (1: on a
single atom of `p`; `N_p`: evenly spread over all `N_p` atoms of `p`; NaN if the state has no weight on `p`).
"""
function species_participation_ratio(w, atom_species, p)
    S1 = S2 = 0.0
    for (a, q) in enumerate(atom_species)
        q == p || continue
        S1 += w[a]; S2 += abs2(w[a])
    end
    S1 > 0 || return NaN
    return abs2(S1) / S2
end

"""
    localization_length(pr, volume, natoms) -> Float64

Localization length `L = (PR · V / N)^(1/3)` in Angstrom: the edge of the cube that holds `PR` atoms, with the cell
`volume` (Angstrom³) and the number of atoms `N` (`V / N`: volume per atom).
"""
localization_length(pr, volume, natoms) = (pr * volume / natoms)^(1 / 3)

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
    retry_states(Es, target, n) -> Int

Number of states for the next diagonalization of mid-gap tracking: 0 if the states of every k-point of `Es` (one column
per k-point) straddle `target`, else `2n` (the current number of states `n` doubled).
"""
function retry_states(Es::AbstractMatrix, target, n)
    for k in axes(Es, 2)
        below = Es[:, k] .< target
        (any(below) && !all(below)) || return 2n
    end
    return 0
end

"""
    diagonalize_tracked(Hk, neig, target, method) -> (Es, vs)

Eigenpairs of the sparse Hamiltonian(s) `Hk` for mid-gap tracking: diagonalize with `neig` states around `target` and,
if for any k-point all states lie on one side of the target, retry with 2x, 4x, ... states (error at 16x `neig`).
Returns the eigenvalues `Es` (`(n, Nk)`, ascending per k-point) and eigenvectors `vs` of all computed states.
"""
function diagonalize_tracked(Hk, neig, target, method)
    n = neig
    while true
        Es, vs = diagonalize(Hk, Neig=n, target=target, method=method, vectors=true)
        r = retry_states(Es, target, n)
        r == 0 && return Es, vs
        n >= 16neig && error("all $n states on one side of the target $target eV (16x neig reached)")
        n = r
    end
end

"""
    keep_near_midgap(Es, vs, target, neig) -> (Es, vs)

`Es` (`(N, Nk)` eigenvalues, ascending per k-point) and `vs` (`(Nε, N, Nk)` eigenvectors) restricted to the `neig` states
per k-point that are closest to the new mid-gap `(VBM + CBM)/2` around `target` (to `target` itself where the states do
not straddle). This is the selection that mid-gap tracking keeps for the next structure's target.
"""
function keep_near_midgap(Es, vs, target, neig)
    Nk = size(Es, 2)
    nkeep = min(neig, size(Es, 1))
    E = similar(Es, nkeep, Nk)
    V = similar(vs, size(vs, 1), nkeep, Nk)
    for k in 1:Nk
        v, c, straddled = band_edges(Es[:, k], target)
        keep = states_near(Es[:, k], straddled ? (v + c) / 2 : target, neig)
        E[:, k] = Es[keep, k]
        V[:, :, k] = vs[:, keep, k]
    end
    return E, V
end

"""
    LocalizationResult

Localization analysis of one structure (`localization = true`): `energies`, `participation_ratio` and
`localization_length` are `(nkeep, Nk)` matrices with one row per kept state (the `neig` states closest to the target,
or to the mid-gap with `midgap_tracking = true`) and one column per k-point; `species_weight` and `species_pr` are
`(nspecies, nkeep, Nk)` with the weight of every state on each element of `species` and the participation ratio within
each element. `vbm`, `cbm`, `gap`, `midgap`, `pr_vbm`, `pr_cbm` and `targets` (the target used) are per k-point; the
edges are NaN where the states do not straddle the target. `natoms` and `volume` (Angstrom³) give the cell size used
for the localization length; `species_counts[p]` is the number of atoms of element `species[p]` (for normalizing the
PR per sublattice, e.g. PR / N_Br of the VBM).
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
    analyze_localization(Es, vs, atoms, elements, volume, target; neig, tracked=false) -> LocalizationResult

Localization analysis of one structure: `Es` (`(N, Nk)` eigenvalues, ascending per k-point) and `vs`
(`(Nε, N, Nk)` eigenvectors) around `target`; `atoms` and `elements` map the orbitals to atoms and elements (from
[`orbital_labels`](@ref) and the structure) and `volume` is the cell volume in Angstrom³. For every k-point, the `neig`
states closest to the target are kept (`tracked = true`: the states closest to the new mid-gap, with VBM and CBM taken
from all computed states around the target). Per kept state: energy, participation ratio over atoms, localization
length `(PR · V / N)^(1/3)`, weight per element and participation ratio within each element. The PR of a degenerate
state is basis-dependent within the degenerate subspace (with SOC, Kramers pairs have the same atom weights).
"""
function analyze_localization(Es, vs, atoms, elements, volume, target; neig, tracked=false)
    Nk = size(Es, 2)
    species = sort(unique(elements))
    atom_species = species_index(elements, species)
    natoms = length(elements)
    species_counts = [count(==(s), elements) for s in species]
    nkeep = min(neig, size(Es, 1))
    E = fill(NaN, nkeep, Nk); PR = fill(NaN, nkeep, Nk); L = fill(NaN, nkeep, Nk)
    SW = fill(NaN, length(species), nkeep, Nk); SPR = fill(NaN, length(species), nkeep, Nk)
    vbm = fill(NaN, Nk); cbm = fill(NaN, Nk); midgap = fill(NaN, Nk)
    pr_vbm = fill(NaN, Nk); pr_cbm = fill(NaN, Nk); targets = fill(target, Nk)
    for k in 1:Nk
        Ek = Es[:, k]
        v, c, straddled = band_edges(Ek, target)
        vbm[k] = v; cbm[k] = c; straddled && (midgap[k] = (v + c) / 2)
        if straddled
            # PR of the VBM and CBM states themselves (the states adjacent to the target in the full spectrum)
            iv = findlast(<(target), Ek)
            pr_vbm[k] = participation_ratio(atom_weights(vs[:, iv, k], atoms))
            pr_cbm[k] = participation_ratio(atom_weights(vs[:, iv+1, k], atoms))
        end
        keep = states_near(Ek, straddled && tracked ? midgap[k] : target, neig)
        for (m, n) in enumerate(keep)
            w = atom_weights(vs[:, n, k], atoms)
            pr = participation_ratio(w)
            E[m, k] = Ek[n]; PR[m, k] = pr; L[m, k] = localization_length(pr, volume, natoms)
            W = species_weights(w, atom_species, length(species))
            for p in eachindex(species)
                SW[p, m, k] = W[p]
                SPR[p, m, k] = species_participation_ratio(w, atom_species, p)
            end
        end
    end
    gap = cbm .- vbm
    return LocalizationResult(E, PR, L, species, species_counts, SW, SPR, vbm, cbm, gap, midgap, pr_vbm, pr_cbm, targets, natoms, volume)
end

"""
    write_localization(file, key, result, system, config_index, ks; neig, midgap_tracking, soc)

Write the [`LocalizationResult`](@ref) of one structure to the HDF5 file `file` under the group `key`, following the
conventions of `dos.h5`: datasets `energies`, `participation_ratio`, `localization_length` (`(nkeep, Nk)`), the groups
`species_weight` and `species_pr` (one dataset per element), `vbm`, `cbm`, `gap`, `midgap`, `pr_vbm`, `pr_cbm`,
`eig_targets` (per k-point) and `kpoints`; attributes `system`, `config_index`, `natoms`, `volume`, `species`,
`species_counts` (atoms per element, aligned with `species`), `neig`, `midgap_tracking`, `soc` and `units`.
"""
function write_localization(file, key, result, system, config_index, ks; neig, midgap_tracking, soc)
    h5open(file, "cw") do f
        haskey(f, key) && delete_object(f, key)
        g = create_group(f, key)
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
        attrs["midgap_tracking"] = midgap_tracking
        attrs["soc"] = soc
        attrs["units"] = "energies in eV; localization_length and volume in Angstrom"
    end
end

"""
    write_localization_header(file, conf, keys)

Write the file-level attributes of `localization.h5`: `units`, `neig`, `eig_target` (of the first structure),
`midgap_tracking`, `soc` and `keys` (the group keys of all structures of the run, used to detect whether an existing
file belongs to the same run and can be resumed).
"""
function write_localization_header(file, conf, keys)
    h5open(file, "cw") do f
        attrs = attributes(f)
        attrs["units"] = "energies in eV; localization_length and volume in Angstrom; kpoints in reciprocal lattice units"
        attrs["neig"] = get_neig(conf)
        attrs["eig_target"] = get_eig_target(conf)
        attrs["midgap_tracking"] = get_midgap_tracking(conf)
        attrs["soc"] = get_soc(conf)
        attrs["keys"] = collect(String, keys)
    end
end

"""
    localization_key(system, config_index) -> String

Group key of a structure in `localization.h5`: `"\$config_index"` for the default system,
`"\$(system)_\$config_index"` for named systems.
"""
localization_key(system, config_index) = system == "" ? "$config_index" : "$(system)_$config_index"

"""
    localization_done_keys(file, all_keys) -> Set{String}

Group keys of `all_keys` (all structures of the run) that are already stored in `localization.h5` `file`: empty if the
file does not exist or belongs to a different run (different `all_keys`); in the latter case the file is removed, so
that the run starts fresh.
"""
function localization_done_keys(file, all_keys)
    isfile(file) || return Set{String}()
    stored = h5open(file, "r") do f
        haskey(attributes(f), "keys") ? read(attributes(f)["keys"]) : nothing
    end
    if isnothing(stored) || sort(collect(String, stored)) != sort(collect(String, all_keys))
        rm(file, force=true)
        return Set{String}()
    end
    present = h5open(file, "r") do f
        intersect(collect(String, all_keys), [k for k in keys(f) if f[k] isa HDF5.Group])
    end
    return Set(present)
end

