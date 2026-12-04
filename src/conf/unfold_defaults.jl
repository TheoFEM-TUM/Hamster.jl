# ====================
# Unfold block: band unfolding onto a primitive cell (post-processing of a standard run, switched on by the block)
# ====================

"""
    poscar=POSCAR_pc (Unfold)

The `poscar` tag of the `Unfold` block sets the primitive cell onto which the bands are unfolded: a POSCAR (Direct
coordinates; the same primitive cell for all systems) or an `.h5` file in the format of the structures of the
`Supercell` block (`rs_atom` fractional, `lattice`, `atom_types`), read from the group `system_PC` if it exists and
from the group `system` otherwise. With a `Supercell` block, the default is its `xdatcar` file, i.e., the `system_PC`
groups of the structures.
"""
function get_unfold_poscar(conf::Config)::String
    default = haskey(conf, "Supercell") && occursin(".h5", get_xdatcar(conf)) ? get_xdatcar(conf) : "POSCAR_pc"
    return get(conf, "poscar", "Unfold", default)
end

"""
    kpoints=EIGENVAL_pc (Unfold)

The `kpoints` tag of the `Unfold` block sets the k-points of the primitive cell, in units of its reciprocal lattice
vectors: an `EIGENVAL` or VASP `KPOINTS` file (the same k-points for all systems), or an `.h5` file with the dataset
`kpoints`, read from the group `system_PC` if it exists and from the group `system` otherwise (e.g. the eigenvalue file
of the training data, which holds the k-points of the primitive cells). With a `Supercell` block, the default is the
`kpoints` file of the run if it is an `.h5` file.
"""
function get_unfold_kpoints(conf::Config)::String
    default = haskey(conf, "Supercell") && occursin(".h5", get_kpoints(conf)) ? get_kpoints(conf) : "EIGENVAL_pc"
    return get(conf, "kpoints", "Unfold", default)
end


@configtag poscar String "POSCAR_pc" "primitive cell onto which the bands are unfolded: a POSCAR (the same for all systems) or an .h5 file with the structures (group <system>_PC, else <system>)." "Unfold" getter=:custom default_doc="xdatcar of the Supercell block if it is an .h5 file, else POSCAR_pc" category="structure" see_also=["kpoints"]
@configtag kpoints String "EIGENVAL_pc" "k-points of the primitive cell (reciprocal lattice units): an EIGENVAL or VASP KPOINTS file, or an .h5 file with the dataset kpoints (group <system>_PC, else <system>)." "Unfold" getter=:custom default_doc="kpoints of the run if it is an .h5 file, else EIGENVAL_pc" category="structure"
@configtag tol Float64 0.5 "largest distance (Å) between a supercell atom and the nearest periodic image of the primitive site it is mapped to." "Unfold" category="structure" see_also=["displaced_mapping"]
@configtag displaced_mapping Bool false "map the displaced positions of every MD structure onto the primitive cell instead of the reference positions (finds moving defects; increase tol)." "Unfold" category="structure"
@configtag method String "exact" "spectral function from the eigenstates (exact, full or sparse diagonalization) or with the kernel polynomial method (kpm, all states, linear scaling)." "Unfold" category="method" values=["exact", "kpm"]
@configtag kpm_moments Int64 1024 "number of Chebyshev moments of the kpm method (energy resolution ≈ π × bandwidth / 2 / kpm_moments)." "Unfold" category="method"
@configtag effective_bands Bool true "extract the effective bands (energy and ±1σ width of every primitive band) from the averaged spectral function (needs all states: sp_diag = false or kpm)." "Unfold" category="method"
@configtag band_resolved Bool false "project onto the band states of the ideal primitive cell (computed with the model of the run) instead of the orbital Bloch states: spectral function, energy and width of every primitive band, also where bands overlap." "Unfold" category="method"
@configtag ne Int64 1000 "number of points of the energy grid of the spectral function." "Unfold" category="energy grid"
@configtag emin Float64 NaN "lower end of the energy grid (eV)." "Unfold" default_doc="lowest eigenvalue - 5 sigma (exact) or lower spectral bound (kpm) of every system" category="energy grid"
@configtag emax Float64 NaN "upper end of the energy grid (eV)." "Unfold" default_doc="highest eigenvalue + 5 sigma (exact) or upper spectral bound (kpm) of every system" category="energy grid"
@configtag sigma Float64 0.05 "Gaussian broadening (eV) of the spectral function (exact method)." "Unfold" category="energy grid"
@configtag write_weights Bool true "write the results of every structure (exact: eigenvalues and spectral weights; kpm: spectral function and moments)." "Unfold" category="output"
@configtag filename String "unfold.h5" "output file of the unfolding." "Unfold" category="output"
