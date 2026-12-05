# ====================
# Unfold block: band unfolding onto a primitive cell (post-processing of a standard run, switched on by the block)
# ====================

@configtag poscar String "POSCAR_pc" "primitive cell onto which the bands are unfolded: a POSCAR (the same for all systems) or an .h5 file with one group per system (group <system>_PC, else <system>; datasets lattice, positions or rs_atom (fractional), atom_types)." "Unfold" category="structure" see_also=["kpoints"]
@configtag kpoints String "EIGENVAL_pc" "k-points of the primitive cell (reciprocal lattice units): an EIGENVAL or VASP KPOINTS file (the same for all systems), or an .h5 file with the dataset kpoints (top level, or in the group <system>_PC, else <system>)." "Unfold" category="structure"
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
