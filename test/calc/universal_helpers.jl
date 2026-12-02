"""
    write_universal_strc_file(strc_file)

Write the structures of CsPbBr3 and GaAs (one configuration each) as two systems to `strc_file`.
"""
function write_universal_strc_file(strc_file)
    path = joinpath(@__DIR__, "test_files")
    poscar_gaas = Hamster.read_poscar(joinpath(path, "POSCAR_gaas"))
    poscar_cspbrbr3 = Hamster.read_poscar(joinpath(path, "POSCAR_cspbbr3"))
    h5open(strc_file, "cw") do f
        g1 = create_group(f, "cspbbr3")
        write(g1, "positions", reshape(poscar_cspbrbr3.rs_atom, 3, 5, 1))
        write(g1, "lattice", reshape(poscar_cspbrbr3.lattice, 3, 3, 1))
        write(g1, "atom_types", poscar_cspbrbr3.atom_types)

        g2 = create_group(f, "gaas")
        write(g2, "positions", reshape(poscar_gaas.rs_atom, 3, 2, 1))
        write(g2, "lattice", reshape(poscar_gaas.lattice, 3, 3, 1))
        write(g2, "atom_types", poscar_gaas.atom_types)
    end
end

"""
    universal_standard_config(strc_file)

Config of a standard run with the systems CsPbBr3 and GaAs of `strc_file` (TB parameters start from one).
"""
function universal_standard_config(strc_file)
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_universal"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
    set_value!(conf, "xdatcar", "Supercell", strc_file)
    set_value!(conf, "init_params", "ones")
    set_value!(conf, "kpoints", "gamma")
    set_value!(conf, "write_hr", true)
    return conf
end

"""
    write_universal_strc_file_configs(strc_file; nconf=1)

Write the structures of CsPbBr3 and GaAs as two systems to `strc_file` in the `configs` layout (`strc_format`): the
reference structure `rs_atom`, one `lattice` and `nconf` configurations `configs` (all equal to the reference).
"""
function write_universal_strc_file_configs(strc_file; nconf=1)
    path = joinpath(@__DIR__, "test_files")
    h5open(strc_file, "cw") do f
        for (name, file) in (("cspbbr3", "POSCAR_cspbbr3"), ("gaas", "POSCAR_gaas"))
            poscar = Hamster.read_poscar(joinpath(path, file))
            g = create_group(f, name)
            g["rs_atom"] = poscar.rs_atom
            g["configs"] = repeat(poscar.rs_atom, 1, 1, nconf)
            g["lattice"] = poscar.lattice
            g["atom_types"] = poscar.atom_types
        end
    end
end

"""
    write_universal_eig_file(eig_file; nconf=1, band_edges=false)

Write the eigenvalues of CsPbBr3 (from band 14 of the DFT data) and GaAs for `nconf` configurations each to `eig_file`;
with `band_edges`, also the index of the valence band maximum among these bands (`N_VBM`: 9 and 4).
"""
function write_universal_eig_file(eig_file; nconf=1, band_edges=false)
    path = joinpath(@__DIR__, "test_files")
    kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
    kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
    h5open(eig_file, "w") do f
        for (name, kp, Es, N_VBM) in (("cspbbr3", kp_cspbbr3, Es_cspbbr3[14:end, :], 9), ("gaas", kp_gaas, Es_gaas, 4))
            g = create_group(f, name)
            g["kpoints"] = kp
            g["eigenvalues"] = repeat(Es, 1, 1, nconf)
            band_edges && (g["N_VBM"] = N_VBM)
        end
    end
end

"""
    universal_fit_config(strc_file, eig_file; nbatch=1, shuffle=false, niter=3)

Config of a small universal fit (TB) of CsPbBr3 and GaAs with all (two) configurations of every system.
"""
function universal_fit_config(strc_file, eig_file; nbatch=1, shuffle=false, niter=3)
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename=joinpath(path, "hconf_universal"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
    set_value!(conf, "xdatcar", "Supercell", strc_file)
    set_value!(conf, "train_data", "Optimizer", eig_file)
    set_value!(conf, "Nconf", "Supercell", 2); set_value!(conf, "Nconf_max", "Supercell", 2)
    set_value!(conf, "nbatch", "Supercell", nbatch)
    set_value!(conf, "shuffle_batches", "Optimizer", shuffle)
    set_value!(conf, "seed", 1)
    set_value!(conf, "niter", "Optimizer", niter)
    return conf
end
