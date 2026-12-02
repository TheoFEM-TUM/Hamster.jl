# ====================
# Supercell defaults
# ====================
@configtag Nconf Int64 1 "number of sample configuration." "Supercell" category="structure"
@configtag Nconf_min Int64 1 "minimum configuration index for sample." "Supercell" category="structure"
@configtag Nconf_max Int64 1 "maximum configuration index for sample." "Supercell" category="structure"
@configtag nbatch Int64 1 "number of batches to split the data set." "Supercell" category="structure"


"""
*sc_poscar*=SC_POSCAR

The `sc_poscar` tag sets the path to the POSCAR file used for the supercell. Only accepts VASP POSCAR format
"""
get_sc_poscar(conf::Config)::String = conf("POSCAR", "Supercell") == "default" ? "SC_POSCAR" : conf("POSCAR", "Supercell")
@configtag poscar String "SC_POSCAR" "path to the POSCAR of the supercell (the reference structure of the trajectory)." "Supercell" getter=:custom value=(conf -> get_sc_poscar(conf)) category="structure" see_also=["xdatcar"]

"""
*xdatcar* = XDATCAR

Specify the path to the structural trajectory used in the calculation.

The `xdatcar` tag points to a file containing atomic positions and lattice information for a sequence of structures.

# Accepted Formats

- **VASP `XDATCAR` file**  
  Parsed directly to obtain atomic positions and lattice vectors for each structure.

- **HDF5 (`.h5`) file**  
  Must contain the datasets:
  - `positions` — atomic positions with shape **[3 × N_atoms × N_structures]**  
  - `lattice` — lattice vectors with shape **[3 × 3 × N_structures]** (optional for each structure)
"""
get_xdatcar(conf::Config)::String = conf("XDATCAR", "Supercell") == "default" ? "XDATCAR" : conf("XDATCAR", "Supercell")
@configtag xdatcar String "XDATCAR" "path to the trajectory: a VASP XDATCAR or an HDF5 file with positions (3 × atoms × structures) and optionally lattice (3 × 3 × structures); in universal mode an HDF5 file with one group per system (layout: strc_format)." "Supercell" getter=:custom value=(conf -> get_xdatcar(conf)) category="structure" see_also=["poscar", "Nconf", "strc_format", "xdatcar_val"]

"""
    config_inds=none

The `config_inds` tag sets a file from which configuration indices are read. By default, indices are not read from file.
It is also possible to provide a list of integers directly.
"""
function get_config_inds(conf::Config)::Union{String, Vector{Int64}}
    if conf("config_inds", "Supercell") == "default" 
        return "none" 
    else 
        config_inds = conf("config_inds", "Supercell")
        if config_inds isa Int64
            return [config_inds]
        elseif config_inds isa Vector{Int64}
            return config_inds
        else
            return string(config_inds)
        end
    end
end
"""
    val_config_inds=none

The `val_config_inds` tag sets a file from which validation configuration indices are read. By default, indices are not read from file.
It is also possible to provide a list of integers directly. From `.h5` files, the indices are read from `<system>/val_config_inds`.
With a separate validation set (`val_ratio = 0`, e.g., `xdatcar_val`), the indices refer to the validation structure file.
"""
function get_val_config_inds(conf::Config)::Union{String, Vector{Int64}}
    if conf("val_config_inds", "Supercell") == "default" 
        return "none" 
    else 
        config_inds = conf("val_config_inds", "Supercell")
        if config_inds isa Int64
            return [config_inds]
        elseif config_inds isa Vector{Int64}
            return config_inds
        else
            return string(config_inds)
        end
    end
end

@configtag config_inds String "none" "configurations to use: a file with configuration indices (.dat, or .h5 with <system>/train_config_inds, e.g. hamster_out.h5 of a fit), or a list of indices." "Supercell" getter=:custom value=(conf -> string(get_config_inds(conf))) default_doc="none (Nconf configurations between Nconf_min and Nconf_max)" category="structure"
@configtag val_config_inds String "none" "validation configurations: a file with configuration indices (.dat, or .h5 with <system>/val_config_inds), or a list of indices. With a separate validation set (val_ratio = 0, e.g. XDATCAR_val), the indices refer to the validation structure file." "Supercell" getter=:custom value=(conf -> string(get_val_config_inds(conf))) default_doc="none" category="structure"

"""
    filter_config_inds=false

The `filter_config_inds::Bool` tag determines whether a standard calculation only samples configurations that are neither in `config_inds` nor in `val_config_inds`
(e.g., to evaluate a trained model on unseen configurations). From `.h5` files, the indices are read from `<system>/train_config_inds` and `<system>/val_config_inds`.
"""
get_filter_config_inds(conf::Config)::Bool = get(conf, "filter_config_inds", "Supercell", false)
@configtag filter_config_inds Bool false "standard runs only sample configurations that are neither in config_inds nor in val_config_inds (e.g. to evaluate a fitted model on unseen configurations)." "Supercell" getter=:custom category="structure" see_also=["config_inds", "val_config_inds"]

"""
    xdatcar_val=none

The `xdatcar_val` tag sets the path to the structure file of the validation set (`val_ratio = 0`), e.g. an HDF5 file in
universal mode. By default, the validation structures are taken from `xdatcar`.
"""
get_xdatcar_val(conf::Config)::String = conf("XDATCAR_val", "Supercell") == "default" ? "none" : conf("XDATCAR_val", "Supercell")
@configtag xdatcar_val String "none" "structure file of the validation set (val_ratio = 0), in the format of xdatcar; none: the validation structures are taken from xdatcar." "Supercell" getter=:custom value=(conf -> get_xdatcar_val(conf)) category="structure" see_also=["xdatcar", "val_ratio"]

"""
    pc_weight=0

The `pc_weight` tag sets the weight of the primitive-cell systems (HDF5 groups `<system>_PC` in universal mode) relative to
one configuration of a supercell system, times `Nconf`. `0` leaves the primitive-cell systems out; above `100000 / Nconf`,
only the primitive cells are fitted.
"""
get_pc_weight(conf::Config)::Float64 = conf("pc_weight", "Supercell") == "default" ? 0 : conf("pc_weight", "Supercell") * get_Nconf(conf)
get_pc_weight_val(conf::Config)::Float64 = conf("pc_weight_val", "Supercell") == "default" ? 0 : conf("pc_weight_val", "Supercell") * get_Nconf(conf)
@configtag pc_weight Float64 0. "weight of the primitive-cell systems (groups <system>_PC of the universal structure file) relative to one supercell configuration, multiplied by Nconf; 0: no primitive cells, > 100000 / Nconf: only primitive cells." "Supercell" getter=:custom value=(conf -> conf("pc_weight", "Supercell") == "default" ? 0. : conf("pc_weight", "Supercell")) category="structure" see_also=["pc_weight_val", "Nconf"]
@configtag pc_weight_val Float64 0. "pc_weight of the validation set." "Supercell" getter=:custom value=(conf -> conf("pc_weight_val", "Supercell") == "default" ? 0. : conf("pc_weight_val", "Supercell")) category="structure" see_also=["pc_weight"]

#     strc_format=auto
#
# The `strc_format` tag sets the layout of the system groups of an HDF5 structure file in universal mode:
# - `positions`: `positions` (3 × atoms × configurations, fractional) and `lattice` (3 × 3 or 3 × 3 × configurations);
#   the first configuration is the reference structure (the format of Hamster ≤ 0.7).
# - `configs`: `configs` (3 × atoms × configurations, fractional), the reference structure `rs_atom` (3 × atoms, fractional)
#   and one `lattice` (3 × 3).
# - `auto` (default): `configs` if the group has `configs` and `rs_atom`, else `positions`.
# Both layouts also need `atom_types`.
@configtag strc_format String "auto" "layout of the system groups of an HDF5 structure file in universal mode: positions (positions and lattice per configuration, the first configuration is the reference), configs (configs, a reference structure rs_atom and one lattice) or auto (configs if the group has configs and rs_atom, else positions)." "Supercell" category="structure" values=["auto", "positions", "configs"] see_also=["xdatcar"]
