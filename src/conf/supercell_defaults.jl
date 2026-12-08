# ====================
# Supercell defaults
# ====================
@configtag Nconf Int64 1 "number of configurations sampled from the trajectory (between Nconf_min and Nconf_max, in addition to config_inds)." "Supercell" category="structure"
@configtag Nconf_min Int64 1 "minimum configuration index for sample." "Supercell" category="structure"
@configtag Nconf_max Int64 1 "maximum configuration index for sample (at most the number of configurations of the trajectory)." "Supercell" category="structure"
@configtag nbatch Int64 1 "number of batches per iteration of a fit (parameter updates per iteration); every MPI rank splits its training structures into this many batches, at most the largest number of training structures of a rank." "Supercell" category="structure"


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
@configtag xdatcar String "XDATCAR" "path to the trajectory: a VASP XDATCAR or an HDF5 file with positions (3 × atoms × structures) and optionally lattice (3 × 3 × structures); in universal mode an HDF5 file with one group per system (layout: strc_format)." "Supercell" getter=:custom value=(conf -> get_xdatcar(conf)) category="structure" see_also=["poscar", "Nconf", "strc_format", "val_xdatcar"]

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
With `val_xdatcar`, the indices refer to the validation trajectory.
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

@configtag config_inds String "none" "configurations to use: a list of indices separated by spaces, a .dat file (number of indices in the first line, then one index per line) or an HDF5 file with the dataset train_config_inds (e.g. hamster_out.h5 of an earlier fit; universal: <system>/train_config_inds per system if present)." "Supercell" getter=:custom value=(conf -> string(get_config_inds(conf))) default_doc="none (Nconf configurations between Nconf_min and Nconf_max)" category="structure"
@configtag val_config_inds String "none" "validation configurations: a list of indices, a .dat file or an HDF5 file with the dataset val_config_inds (formats as for config_inds; universal: <system>/val_config_inds per system if present). With val_xdatcar, the indices refer to that file." "Supercell" getter=:custom value=(conf -> string(get_val_config_inds(conf))) default_doc="none" category="structure"

"""
    val_xdatcar=XDATCAR (same as xdatcar)

Trajectory of the validation structures of a fit, in the formats of `xdatcar` (in universal mode an HDF5 file with one
group per system; its systems may differ from those of the training set). If it is set, the validation structures come
from this file instead of the training trajectory: all its configurations, or those of `val_config_inds`, independent
of the training configurations (`Nconf`, `val_ratio`, `Nconf_min` and `Nconf_max` apply only to the training set).
Configuration `n` of the file belongs to structure `n` of `val_data`. It is needed for universal validation if the
training set is not universal (e.g. `train_mode = pc`). Earlier versions read it from the `Optimizer` block; that still
works, with a warning.
"""
get_val_xdatcar(conf::Config)::String = separate_val_structures(conf) ? conf("val_xdatcar", "Supercell") : get_xdatcar(conf)
@configtag val_xdatcar String "XDATCAR" "trajectory of the validation structures of a fit (formats as xdatcar; universal: one group per system): the validation set is then all its configurations (or val_config_inds), independent of the training set." "Supercell" getter=:custom value=(conf -> get_val_xdatcar(conf)) default_doc="same as xdatcar" category="structure" see_also=["val_poscar", "val_config_inds", "val_data"]

"""
    separate_val_structures(conf) -> Bool

Whether the validation structures come from a trajectory of their own (`val_xdatcar` is set).
"""
separate_val_structures(conf::Config)::Bool = conf("val_xdatcar", "Supercell") != "default"

"""
    val_poscar=SC_POSCAR (same as poscar)

Reference structure (POSCAR) of the validation trajectory `val_xdatcar` in md mode. Not needed in universal mode, where
the HDF5 file contains the atom types. Earlier versions read it from the `Optimizer` block; that still works, with a
warning.
"""
get_val_poscar(conf::Config)::String = conf("val_poscar", "Supercell") == "default" ? get_sc_poscar(conf) : conf("val_poscar", "Supercell")
@configtag val_poscar String "SC_POSCAR" "reference POSCAR of the validation trajectory val_xdatcar (md mode)." "Supercell" getter=:custom value=(conf -> get_val_poscar(conf)) default_doc="same as poscar" category="structure" see_also=["val_xdatcar"]

"""
    has_trajectory(conf) -> Bool

Whether `conf` has a `Supercell` block that sets more than the validation trajectory (`val_xdatcar`, `val_poscar`):
the structures of the calculation (training set of a fit) are then supercells of a trajectory.
"""
has_trajectory(conf::Config)::Bool =
    haskey(conf, "Supercell") && any(∉(("val_xdatcar", "val_poscar")), keys(conf.blocks["Supercell"]))

"""
    filter_config_inds=false

The `filter_config_inds::Bool` tag determines whether a standard calculation only samples configurations that are neither in `config_inds` nor in `val_config_inds`
(e.g., to evaluate a trained model on unseen configurations). From `.h5` files, the indices are read from `<system>/train_config_inds` and `<system>/val_config_inds`.
"""
get_filter_config_inds(conf::Config)::Bool = get(conf, "filter_config_inds", "Supercell", false)
@configtag filter_config_inds Bool false "standard runs only sample configurations that are neither in config_inds nor in val_config_inds (e.g. to evaluate a fitted model on unseen configurations)." "Supercell" getter=:custom category="structure" see_also=["config_inds", "val_config_inds"]

"""
    pc_weight=0

The `pc_weight` tag sets the weight of the primitive-cell systems (HDF5 groups `<system>_PC` in universal mode) relative to
one configuration of a supercell system, times `Nconf`. `0` leaves the primitive-cell systems out. To fit only the
primitive cells, use `pc_only` (`pc_only_val` for the validation set).
"""
get_pc_weight(conf::Config)::Float64 = conf("pc_weight", "Supercell") == "default" ? 0 : conf("pc_weight", "Supercell") * get_Nconf(conf)
get_pc_weight_val(conf::Config)::Float64 = conf("pc_weight_val", "Supercell") == "default" ? 0 : conf("pc_weight_val", "Supercell") * get_Nconf(conf)
@configtag pc_weight Float64 0. "weight of the primitive-cell systems (groups <system>_PC of the universal structure file) relative to one supercell configuration, multiplied by Nconf; 0: no primitive cells (see pc_only to fit only them)." "Supercell" getter=:custom value=(conf -> conf("pc_weight", "Supercell") == "default" ? 0. : conf("pc_weight", "Supercell")) category="structure" see_also=["pc_weight_val", "Nconf"]
@configtag pc_weight_val Float64 0. "pc_weight of the validation set." "Supercell" getter=:custom value=(conf -> conf("pc_weight_val", "Supercell") == "default" ? 0. : conf("pc_weight_val", "Supercell")) category="structure" see_also=["pc_weight"]
@configtag pc_only Bool false "fit only the primitive-cell systems (groups <system>_PC of the universal structure file, one configuration each, all with weight 1): the configurations of the supercell systems are left out of the training set." "Supercell" category="structure" see_also=["pc_weight", "pc_only_val"]
@configtag pc_only_val Bool false "validate only with the primitive-cell systems (groups <system>_PC, weight 1): the configurations of the supercell systems are left out of the validation set." "Supercell" category="structure" see_also=["pc_weight_val", "pc_only"]
@configtag balance_ranks Bool false "distribution of the structures over the MPI ranks: false gives every rank the same number of structures (contiguous chunks of the structure list); true balances the estimated size of the structures (number of Hamiltonian matrix elements of the reference structure of each system, universal mode), the largest first onto the least loaded rank, which evens out memory and time per step when the systems differ in size." "Supercell" category="structure" see_also=["nbatch"]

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
