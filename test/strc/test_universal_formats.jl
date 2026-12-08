using Hamster: get_structures, read_structure_file, universal_strc_format, is_universal_strc_file

# Both layouts of the HDF5 structure files in universal mode (strc_format) and the optional data of the eigenvalue
# files (N_VBM, N_core_min, configuration indices per system or for all systems)

"""
    write_positions_format(file, src, systems)

Write the systems `systems` of the structure file `src` (layout `configs`: `configs`, `rs_atom`, one `lattice`) to
`file` in the layout `positions`: the reference structure is the first configuration, followed by the configurations
of `src`, with one lattice per configuration. Configuration `n` of `src` is configuration `n + 1` of `file`.
"""
function write_positions_format(file, src, systems)
    h5open(src, "r") do f
        h5open(file, "w") do g
            for system in systems
                configs, rs_atom = read(f["$system/configs"]), read(f["$system/rs_atom"])
                lattice = read(f["$system/lattice"])
                group = create_group(g, system)
                group["positions"] = cat(rs_atom, configs, dims=3)
                group["lattice"] = repeat(lattice, 1, 1, size(configs, 3) + 1)
                group["atom_types"] = read(f["$system/atom_types"])
            end
        end
    end
end

@testset "Universal structure files: positions and configs layouts" begin
    path = joinpath(@__DIR__, "test_files")
    configs_file = joinpath(path, "structures_universal.h5")   # layout configs: CsBaBr_3, CsBaCl_3, CsBaBr_3_PC
    mktempdir() do dir
        positions_file = joinpath(dir, "structures_positions.h5")
        write_positions_format(positions_file, configs_file, ["CsBaBr_3", "CsBaCl_3"])

        conf_c = get_empty_config(); set_value!(conf_c, "xdatcar", "Supercell", configs_file)
        conf_p = get_empty_config(); set_value!(conf_p, "xdatcar", "Supercell", positions_file)
        for conf in (conf_c, conf_p); set_value!(conf, "train_mode", "Optimizer", "universal"); end

        # The layout is detected per system group
        @test h5open(f -> universal_strc_format(f["CsBaBr_3"], conf_c), configs_file) == "configs"
        @test h5open(f -> universal_strc_format(f["CsBaBr_3"], conf_p), positions_file) == "positions"

        # Both layouts give the same structures (reference positions and displacements)
        strcs_c = get_structures(conf_c, mode="universal", system="CsBaBr_3", config_indices=[2, 7])
        strcs_p = get_structures(conf_p, mode="universal", system="CsBaBr_3", config_indices=[3, 8])
        @test length(strcs_c) == length(strcs_p) == 2
        for (a, b) in zip(strcs_c, strcs_p)
            @test a.lattice ≈ b.lattice
            @test all(ia.pos ≈ ib.pos && ia.dist ≈ ib.dist && ia.type == ib.type for (ia, ib) in zip(a.ions, b.ions))
        end
        rs_c, types_c, lattice_c, configs_c = read_structure_file("CsBaCl_3", conf_c, mode="universal")
        rs_p, types_p, lattice_p, configs_p = read_structure_file("CsBaCl_3", conf_p, mode="universal")
        @test rs_c ≈ rs_p && types_c == types_p
        @test lattice_c ≈ lattice_p[:, :, 1] && size(lattice_p, 3) == size(configs_p, 3)
        @test configs_p[:, :, 2:end] ≈ configs_c

        # The number of configurations caps Nconf in both layouts (universal fits need HDF5 data, not read here)
        set_value!(conf_p, "train_data", "Optimizer", joinpath(dir, "data.h5"))
        set_value!(conf_p, "Nconf", "Supercell", 50); set_value!(conf_p, "Nconf_max", "Supercell", 50)
        train_inds, _ = Hamster.get_config_inds_for_systems(["CsBaBr_3", "CsBaCl_3"], comm, conf_p)
        @test all(length(train_inds[system]) == 11 for system in ("CsBaBr_3", "CsBaCl_3"))

        # strc_format forces a layout; a group without its datasets is an error
        rs_br = read_structure_file("CsBaBr_3", conf_c, mode="universal")[1]
        set_value!(conf_c, "strc_format", "Supercell", "positions")
        @test_throws r"strc_format = positions" read_structure_file("CsBaBr_3", conf_c, mode="universal")
        set_value!(conf_p, "strc_format", "Supercell", "configs")
        @test_throws r"strc_format = configs" read_structure_file("CsBaBr_3", conf_p, mode="universal")
        set_value!(conf_p, "strc_format", "Supercell", "positions")
        @test read_structure_file("CsBaBr_3", conf_p, mode="universal")[1] ≈ rs_br

        # Both layouts in one file
        mixed_file = joinpath(dir, "mixed.h5")
        cp(positions_file, mixed_file)
        h5open(mixed_file, "r+") do f
            h5open(configs_file, "r") do g
                group = create_group(f, "CsBaBr_3_configs")
                for key in ("configs", "rs_atom", "lattice", "atom_types"); group[key] = read(g["CsBaBr_3/$key"]); end
            end
        end
        conf_m = get_empty_config(); set_value!(conf_m, "xdatcar", "Supercell", mixed_file)
        set_value!(conf_m, "train_mode", "Optimizer", "universal")
        @test Set(Hamster.get_systems(conf_m)) == Set(["CsBaBr_3", "CsBaCl_3", "CsBaBr_3_configs"])
        @test read_structure_file("CsBaBr_3", conf_m, mode="universal")[1] ≈ read_structure_file("CsBaBr_3_configs", conf_m, mode="universal")[1]
    end
end

@testset "Structure files of md and universal mode" begin
    path = joinpath(@__DIR__, "test_files")
    @test is_universal_strc_file(joinpath(path, "structures_universal.h5"))
    @test !is_universal_strc_file(joinpath(path, "xdatcar_gaas.h5"))     # datasets of one trajectory
    @test !is_universal_strc_file(joinpath(path, "XDATCAR_gaas"))
    @test !is_universal_strc_file(joinpath(path, "missing.h5"))

    # Without system groups, there is a single unnamed system (md mode), also with train_mode = universal
    for file in ("xdatcar_gaas.h5", "XDATCAR_gaas")
        conf = get_empty_config()
        set_value!(conf, "xdatcar", "Supercell", joinpath(path, file))
        set_value!(conf, "train_mode", "Optimizer", "universal")
        @test Hamster.get_systems(conf) == [""]
    end
    conf = get_empty_config()
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "structures_universal.h5"))
    set_value!(conf, "train_mode", "Optimizer", "pc")
    @test Hamster.get_systems(conf) == [""]                                 # train_mode = pc: no systems
    set_value!(conf, "train_mode", "Optimizer", "md")                       # also standard runs with a Supercell block
    @test Set(Hamster.get_systems(conf)) == Set(["CsBaBr_3", "CsBaCl_3"])
    set_value!(conf, "train_mode", "Optimizer", "universal")
    @test Set(Hamster.get_systems(conf)) == Set(["CsBaBr_3", "CsBaCl_3"])   # _PC systems only with pc_weight
    set_value!(conf, "pc_weight", "Supercell", 1)
    @test "CsBaBr_3_PC" in Hamster.get_systems(conf)
    set_value!(conf, "systems", "CsBaCl_3")
    @test Hamster.get_systems(conf) == ["CsBaCl_3"]
end

@testset "Optional data of the eigenvalue files" begin
    mktempdir() do dir
        new_file = joinpath(dir, "eig_new.h5"); old_file = joinpath(dir, "eig_old.h5")
        h5open(new_file, "w") do f
            f["A/eigenvalues"] = rand(8, 2, 3); f["A/kpoints"] = rand(3, 2); f["A/N_VBM"] = 4; f["A/N_core_min"] = 1
            f["B/eigenvalues"] = rand(8, 2, 3); f["B/kpoints"] = rand(3, 2); f["B/N_VBM"] = 3
        end
        h5open(old_file, "w") do f
            f["A/eigenvalues"] = rand(8, 2, 3); f["A/kpoints"] = rand(3, 2)
        end
        inds = Dict("A" => [1, 2], "B" => [3])
        @test Hamster.get_VBM_per_structure(inds, path=new_file) == Dict("A" => 4, "B" => 3)
        @test Hamster.get_core_band_min_per_structure(inds, path=new_file) == Dict("A" => 1, "B" => 0)
        # Without N_VBM (older data files, EIGENVAL files), the band edges are unknown (0)
        @test Hamster.get_VBM_per_structure(Dict("A" => [1]), path=old_file) == Dict("A" => 0)
        @test Hamster.get_VBM_per_structure(Dict("" => [1]), path=joinpath(dir, "EIGENVAL")) == Dict("" => 0)
        @test Hamster.get_core_band_min_per_structure(Dict("A" => [1]), path=old_file) == Dict("A" => 0)

        # Configuration indices per system or one set for all systems (root of the file)
        inds_file = joinpath(dir, "inds.h5")
        h5open(inds_file, "w") do f
            f["train_config_inds"] = [1, 4]
            f["A/train_config_inds"] = [2, 3]
        end
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds", system="A") == [2, 3]
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds", system="B") == [1, 4]
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds") == [1, 4]
        @test Hamster.read_config_inds(inds_file, "val_config_inds", "val_config_inds", system="B", missing_ok=true) == Int64[]
        @test_throws r"no dataset val_config_inds \(and no dataset B/val_config_inds\)" Hamster.read_config_inds(inds_file, "val_config_inds", "val_config_inds", system="B")
    end
end
