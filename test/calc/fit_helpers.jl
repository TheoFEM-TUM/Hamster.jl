"""
    validated_md_fit_config(path)

Config of a validated TB fit to the GaAs MD data in `path`: 4 training structures and 1 validation structure.
"""
function validated_md_fit_config(path)
    conf = get_config(filename = joinpath(path, "hconf_md"))
    set_value!(conf, "model", "ML", false)
    set_value!(conf, "poscar", joinpath(path, "POSCAR_md"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "seed", 1)
    set_value!(conf, "Nconf", "Supercell", 4)
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenval.h5"))
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "eigenval.h5"))
    set_value!(conf, "val_mode", "Optimizer", "md")
    set_value!(conf, "val_ratio", "Optimizer", 0.25)
    set_value!(conf, "niter", "Optimizer", 2)
    return conf
end

"""
    envsk_fit_config(path; kernel=true)

The validated GaAs MD fit of `validated_md_fit_config` with the EnvSK model (coordination, radial, angular and,
with `kernel`, kernel features) instead of the TB parameters.
"""
function envsk_fit_config(path; kernel=true)
    conf = validated_md_fit_config(path)
    delete!(conf.blocks["ML"], "ncluster"); delete!(conf.blocks["ML"], "npoints")
    set_value!(conf, "model", "ML", true)
    for (key, value) in ["method" => "envsk", "rcut" => 5.0, "envsk_radial" => 5, "envsk_angular" => 2,
                         "envsk_kernel" => kernel ? 4 : 0]
        set_value!(conf, key, "ML", value)
    end
    set_value!(conf, "update_tb", "Optimizer", false)
    set_value!(conf, "niter", "Optimizer", 5)
    return conf
end
