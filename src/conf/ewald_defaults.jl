# ====================
# Ewald defaults
# ====================
"""
    ewald=false

A model to account for long-term electrostatics (Ewald summation) is constructed if a block `Ewald` is present in the config file.
"""
get_ewald(conf::Config)::Bool = haskey(conf.blocks, "Ewald") || (conf("ewald") ≠ "default" ? conf("ewald") : false)
@configtag ewald Bool false "electrostatic on-site model (also switched on by an Ewald block)." getter=:custom default_doc="true if an Ewald block is present, else false" category="model"

@configtag update Bool false "fit the Ewald couplings (one in total, per species or per species and orbital type, see coupling), starting from charge_scale, charge_scale_<l> or init_params." "Ewald" category="model"
@configtag coupling String "species" "Ewald couplings: global (one coupling for all species, charge_scale of the Ewald block), species (one per species, charge_scale of the atom blocks) or orbital (one per species and orbital type s, p, d, charge_scale_<l> of the atom blocks)." "Ewald" category="model" values=["global", "species", "orbital"] see_also=["charge_scale"]
@configtag update_polarizability Bool false "fit the polarizabilities of the polarizable species (atom tag polarizability), independent of update." "Ewald" category="model" see_also=["polarizability"]
@configtag init_params String "default" "parameter file with the Ewald couplings (ewald_<element> or ewald_<element>_<l> lines, <l> = s, p or d) and polarizabilities (polarizability_<element> lines), e.g. params.dat of a fit; default: charge_scale and polarizability of the config." "Ewald" category="model" default_doc="none: the couplings start from charge_scale, the polarizabilities from polarizability"
@configtag method String "ewald" "method of the electrostatic sum: ewald (Ewald/PME), wolf or zahn (case-insensitive)." "Ewald" category="electrostatics" values=["ewald", "wolf", "zahn"]
@configtag rcut Float64 get_rcut(conf) "cut-off radius for real-space ewald; Wolf and Zahn: range of the electrostatics (alpha = 3 / rcut), in a fit 1.5 × the size of the training cells if neither rcut nor alpha are set." "Ewald" category="electrostatics" default_doc="same as rcut of the Options block (Wolf, Zahn in a fit: 1.5 × the size of the training cells)"
@configtag charge_scale Float64 1.0 "scaling factor for charge values" "Ewald" category="model"
@configtag alpha Float64 0. "Ewald dampening parameter; 0: 4 / rcut for method = ewald, 3 / rcut for wolf and zahn." "Ewald" category="electrostatics" default_doc="0: 4 / rcut for method = ewald, 3 / rcut for wolf and zahn"
@configtag epsilon_inf Float64 1.0 "high-frequency dielectric constant ε∞ that screens the long range of the electrostatics (method = ewald): the reciprocal-space part of the Ewald sum (the potential of the Gaussian charge clouds of width 1/alpha, and the long-range parts of field and potential of induced dipoles) is divided by ε∞, so alpha sets the length beyond which the potential is screened; 1: the full Ewald sum." "Ewald" category="electrostatics" see_also=["alpha", "slab_scale"]
@configtag screening_length Float64 0.0 "length ℓ (Å) of a Yukawa-type filter of the long range (method = ewald; a filter of the long-wavelength potential, not screening by carriers): the reciprocal-space part of the Ewald sum (charges and induced dipoles) uses 4π/(G² + 1/ℓ²) instead of 4π/G², i.e. each Fourier component of the long-range potential is multiplied by G²/(G² + 1/ℓ²), which leaves short wavelengths unchanged, halves the component of wavelength 2πℓ and suppresses longer ones, the potential fluctuations too slow-varying in space for the electrons to follow adiabatically; 0: no filter. Recommended: ℓ = √(ħ / 2m*ω_LO) = 1.952 / √(m*/mₑ · ħω_LO/eV) Å, see the docs of the Ewald model (long-range filter)." "Ewald" category="electrostatics" see_also=["epsilon_inf", "alpha"]
@configtag induced_dipoles String "first_order" "how the induced dipoles of the polarizable species interact: first_order (each atom gets μ = p E⁰ / ke in the field E⁰ of the effective charges only, so the dipole potential is linear in the polarizabilities) or self_consistent (the dipoles polarize each other, μ_i = p_i / ke (E⁰_i + Σ_j T_ij μ_j) with the Ewald dipole tensor T, solved iteratively; only with method = ewald, not for slabs and clusters, and not with update_polarizability, because the self-consistent dipole potential is not linear in the polarizabilities)." "Ewald" category="electrostatics" values=["first_order", "self_consistent"] see_also=["polarizability", "update_polarizability", "dipole_tol", "dipole_maxiter"]
@configtag dipole_tol Float64 1e-8 "relative residual tolerance of the iterative solution of the self-consistent induced dipoles (induced_dipoles = self_consistent, preconditioned conjugate gradient)." "Ewald" category="electrostatics" see_also=["induced_dipoles", "dipole_maxiter"]
@configtag dipole_maxiter Int64 100 "maximum number of iterations of the self-consistent induced dipoles (induced_dipoles = self_consistent); an error if the residual is still above dipole_tol (usually a polarization catastrophe: use smaller polarizabilities)." "Ewald" category="electrostatics" see_also=["induced_dipoles", "dipole_tol"]
@configtag mesh_spacing Float64 0.5 "Grid spacing for reciprocal-space PME." "Ewald" category="electrostatics"
@configtag slab_axis Int64 0 "lattice vector (1, 2 or 3) across the vacuum of slab structures; 0: periodic (no slab). With method = wolf or zahn, the plane-averaged long-range part of the electrostatics is added to the potentials (aligned dipoles of successive layers, which the truncated sum misses); with method = ewald, the dipole correction." "Ewald" category="electrostatics"
@configtag slab_scale Float64 1.0 "factor of the long-range slab term (slab_axis; plane-averaged potential for wolf and zahn, dipole correction for ewald), e.g. for the screening of the macroscopic field (≈ 1/ε∞), which can differ from the couplings of the short-range part." "Ewald" category="electrostatics"
@configtag cluster Bool false "isolated cluster (e.g. a quantum dot) in a vacuum box: the dipole correction of the full Ewald sum in all directions (vacuum instead of tinfoil boundary conditions; method = ewald, for boxes close to cubic). The net charge of global charge_compensation is a uniform background on the atoms of the cluster." "Ewald" category="electrostatics" see_also=["slab_axis", "charge_compensation"]
"""
    charge_compensation = surface if slab_axis > 0, else global

Where the net effective charge of a structure is compensated in the electrostatics (see the Ewald documentation).
"""
function get_ewald_charge_compensation(conf::Config)::String
    mode = conf("charge_compensation", "Ewald")
    mode == "default" && return get_ewald_slab_axis(conf) > 0 ? "surface" : "global"
    return lowercase(string(mode))
end
@configtag charge_compensation String "default" "where the net effective charge Σq of a structure is compensated: global (uniform background over all atoms, for the slab terms; with cluster, in the whole sum), surface (on the outermost layers of a slab along slab_axis, split so that no average field remains inside), local (on the atoms with missing neighbors of opposite charge, e.g. next to a vacancy, in proportion to the missing neighbors). surface charges enter only the slab terms, local charges also the short-range sum." "Ewald" category="electrostatics" getter=:custom default_doc="surface if slab_axis > 0, else global" see_also=["slab_axis", "cluster", "compensation_species"]
@configtag compensation_species Vector{String} String[] "species that take the compensating charge of charge_compensation = local, e.g. `Pb` for a Br vacancy in CsPbBr3 (the species that hosts the defect electron): only its atoms with missing neighbors of opposite charge are compensated. Default: all atoms with missing neighbors." "Ewald" category="electrostatics" default_doc="(empty): all atoms with missing neighbors" see_also=["charge_compensation"]
"""
    centering = structure if slab_axis > 0 or cluster, else global

Which species means are subtracted from the Ewald potentials (see the Ewald documentation).
"""
function get_ewald_centering(conf::Config)::String
    mode = conf("centering", "Ewald")
    mode == "default" && return get_ewald_slab_axis(conf) > 0 || get_ewald_cluster(conf) ? "structure" : "global"
    return lowercase(string(mode))
end
@configtag centering String "default" "species means subtracted from the potentials: global (the mean of each species over all structures of a run), structure (the means of each structure, so that the onsite corrections of a structure do not depend on the other structures and a potential offset that differs between structures, e.g. of the slab or cluster terms, drops out) or reference (the means of the fit, from params.dat or the model file, so that the onsite corrections of a structure do not depend on the other structures and a uniform shift of the potential, e.g. of a strained or heated cell, is kept; not for slabs and clusters)." "Ewald" category="electrostatics" getter=:custom values=["global", "structure", "reference"] default_doc="structure if slab_axis > 0 or cluster, else global" see_also=["slab_axis", "cluster", "init_params"]
@configtag site_rcut Float64 2.0 "search radius (Å) for the bonded neighbour of the site-dependent charges qeff_<element> of the atom blocks; at most rcut of the Options block." "Ewald" category="electrostatics" see_also=["qeff"]
@configtag check_params Bool true "take method, rcut, alpha and qeff from the header of the parameter file if they are not set, stop if they differ (false: use the config)." "Ewald" category="model"
@configtag charge_response String "none" "response of the charges to the electrostatic potential: none (fixed effective charges qeff), sqe (split-charge equilibration: charge flows along the bonds set with bond_hardness_<A>_<B>, solved once per structure) or scc (self-consistent charges of the electrons of the Hamiltonian, iterated with the diagonalization); with polarizable species together with the self-consistent induced dipoles." "Ewald" category="electrostatics" values=["none", "sqe", "scc"] see_also=["bond_rcut_tol", "charge_width", "scc_coupling", "scc_reference"]
@configtag bond_rcut_tol Float64 1.0 "width (Å) of the switch of the split-charge bonds (charge_response = sqe): a bond of the pair <A>-<B> has the full hardness bond_hardness_<A>_<B> (eV/e², set in the Ewald block like all bond_<x>_<A>_<B> tags) below bond_rcut_<A>_<B> − bond_rcut_tol and none beyond bond_rcut_<A>_<B> (Å; the hardness grows smoothly to infinity in between); bond_slope_<A>_<B> (eV/(e Å)) and bond_length_<A>_<B> (Å) add the driving term bond_slope (r − bond_length) for charge transfer that depends on the bond length." "Ewald" category="electrostatics" see_also=["charge_response"]
@configtag scc_coupling Float64 1.0 "factor of the Hartree kernel of the self-consistent charges (charge_response = scc; 1: the electrostatic interaction of Gaussian charges of width charge_width)." "Ewald" category="electrostatics" see_also=["charge_response", "charge_width"]
@configtag scc_reference String "fit" "reference electrons of the self-consistent charges (charge_response = scc): fit (the species means of the electrons in the training structures of a fit, written to the parameter file and the model file; the atom tag reference_electrons sets them) or atoms (the electrons nelec of the neutral atoms in the orbitals of the basis; then the effective charges qeff are 0)." "Ewald" category="electrostatics" values=["fit", "atoms"] see_also=["charge_response", "reference_electrons", "nelec"]
@configtag scc_tol Float64 1e-5 "convergence of the self-consistent charges (charge_response = scc): largest change (V) of the potential of an atom between two iterations." "Ewald" category="electrostatics" see_also=["scc_maxiter", "scc_mixing"]
@configtag scc_maxiter Int64 100 "maximum number of iterations of the self-consistent charges (charge_response = scc); a warning if scc_tol is not reached." "Ewald" category="electrostatics" see_also=["scc_tol"]
@configtag scc_mixing Float64 0.4 "damping of the Anderson mixing of the self-consistent charges (charge_response = scc); halved automatically when the change of the potential grows (charge sloshing)." "Ewald" category="electrostatics" see_also=["scc_history"]
@configtag scc_history Int64 6 "number of previous iterations in the Anderson mixing of the self-consistent charges (charge_response = scc; 0: linear mixing)." "Ewald" category="electrostatics" see_also=["scc_mixing"]
@configtag scc_temperature Float64 0.1 "electronic temperature kT (eV) of the occupations of the self-consistent charges (charge_response = scc; Fermi-Dirac)." "Ewald" category="electrostatics" see_also=["scc_solver"]
@configtag scc_solver String "auto" "how the electrons of the self-consistent charges are computed (charge_response = scc): exact (diagonalization), chebyshev (Chebyshev expansion of the Fermi operator with probe vectors, linear in the number of atoms) or auto (exact up to scc_exact_max_orbitals orbitals)." "Ewald" category="electrostatics" values=["auto", "exact", "chebyshev"] see_also=["scc_exact_max_orbitals", "scc_probe_radius"]
@configtag scc_exact_max_orbitals Int64 4000 "largest Hamiltonian (orbitals) for which scc_solver = auto diagonalizes; larger ones use the Chebyshev expansion." "Ewald" category="electrostatics" see_also=["scc_solver"]
@configtag scc_probe_radius Float64 12.0 "distance (Å) between atoms that share a probe vector in the Chebyshev expansion of the self-consistent charges (scc_solver = chebyshev): the error of an atom's electrons is that of the density matrix beyond this distance." "Ewald" category="electrostatics" see_also=["scc_solver"]
@configtag scc_probe_samples Int64 4 "probe vectors with independent random phases per colour and orbital (scc_solver = chebyshev): the contributions of the atoms of a colour beyond scc_probe_radius average out as noise, which decreases with more samples." "Ewald" category="electrostatics" see_also=["scc_probe_radius", "scc_solver"]
@configtag scc_klength Float64 24.0 "k-point density of the self-consistent charges (charge_response = scc): a Γ-centred grid with ceil(scc_klength / |a_i|) points along each lattice vector a_i, independent of the k-points of the run." "Ewald" category="electrostatics" see_also=["charge_response"]

"""
    bond_tag(key) -> Union{Tuple{String, String, String}, Nothing}

The quantity (`hardness`, `rcut`, `slope` or `length`) and the two elements (sorted) of a split-charge bond tag
`bond_<quantity>_<A>_<B>` of the Ewald block, or `nothing` for other keys.
"""
function bond_tag(key)
    m = match(r"^bond_(hardness|rcut|slope|length)_([a-z]{1,2})_([a-z]{1,2})$", lowercase(string(key)))
    isnothing(m) && return nothing
    a, b = uppercasefirst(m[2]), uppercasefirst(m[3])
    (haskey(elements, Symbol(a)) && haskey(elements, Symbol(b))) || return nothing
    return (m[1], a ≤ b ? a : b, a ≤ b ? b : a)
end

"""
    get_bond_types(conf) -> Vector{NamedTuple}

The split-charge bonds of the Ewald block (`charge_response = sqe`): for every element pair with `bond_hardness_<A>_<B>`
the atomic numbers `za ≤ zb`, the hardness κ (eV/e²), the cutoff `rcut` (Å, required), the slope and reference length
of the bond-length term (0 if not set). Errors for incomplete or invalid bonds.
"""
function get_bond_types(conf::Config)
    haskey(conf.blocks, "Ewald") || return NamedTuple[]
    values = Dict{Tuple{String, String}, Dict{String, Float64}}()
    for (key, value) in conf.blocks["Ewald"]
        tag = bond_tag(key)
        isnothing(tag) && continue
        x = value isa Real ? Float64(value) : tryparse(Float64, string(value))
        isnothing(x) && error("$key = $value in the Ewald block is not a number.")
        get!(values, (tag[2], tag[3]), Dict{String, Float64}())[tag[1]] = x
    end
    bonds = NamedTuple[]
    for ((a, b), v) in sort(collect(values), by=first)
        haskey(v, "hardness") || error("bond_<x>_$(a)_$(b) without bond_hardness_$(a)_$(b) in the Ewald block.")
        haskey(v, "rcut") || error("bond_hardness_$(a)_$(b) needs the bond cutoff bond_rcut_$(a)_$(b) (Å) in the Ewald block.")
        v["hardness"] ≥ 0 || error("bond_hardness_$(a)_$(b) = $(v["hardness"]) must not be negative.")
        v["rcut"] > get_ewald_bond_rcut_tol(conf) || error("bond_rcut_$(a)_$(b) = $(v["rcut"]) must be larger than bond_rcut_tol.")
        haskey(v, "slope") && !haskey(v, "length") &&
            error("bond_slope_$(a)_$(b) needs the reference bond length bond_length_$(a)_$(b) (Å) in the Ewald block.")
        push!(bonds, (za=element_to_number(a), zb=element_to_number(b), hardness=v["hardness"], rcut=v["rcut"],
                      slope=get(v, "slope", 0.0), length=get(v, "length", 0.0)))
    end
    return bonds
end
