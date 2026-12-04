include("universal_helpers.jl")

@testset "Simple Universal Model" begin
    path = joinpath(@__DIR__, "test_files")
    strc_file = joinpath(path, "strc_file.h5") 
    eig_file = joinpath(path, "eig_file.h5")
    if isfile(strc_file); rm(strc_file); end
    if isfile(eig_file); rm(eig_file); end
    
    kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
    kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))

    # Generate dataset for structures
    write_universal_strc_file(strc_file)

    # Generate dataset for eigenvalues
    h5open(eig_file, "cw") do f
        g1 = create_group(f, "cspbbr3")
        write(g1, "kpoints", kp_cspbbr3)
        write(g1, "eigenvalues", reshape(Es_cspbbr3[14:end, :], 17, 84, 1))

        g2 = create_group(f, "gaas")
        write(g2, "kpoints", kp_gaas)
        write(g2, "eigenvalues", reshape(Es_gaas, 48, 56, 1))
    end

    # Run calculation
    conf = get_config(filename = joinpath(path, "hconf_universal"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
    set_value!(conf, "train_data", "Optimizer", eig_file)
    set_value!(conf, "xdatcar", "Supercell", strc_file)
    #set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))

    prof = Hamster.main(comm, conf, rank=rank)
    @test mean(prof.L_train[:, end]) < 0.2
    rm("hamster.out"); rm("hamster_out.h5"); rm("params.dat"); rm(strc_file); rm(eig_file)
end

@testset "Standard run with several systems" begin
    mktempdir() do dir
        cd(dir) do
            strc_file = joinpath(dir, "strc_file.h5")
            write_universal_strc_file(strc_file)
            conf = universal_standard_config(strc_file)
            Hamster.TEMP_DIR[] = "run_tmp"
            mkdir("run_tmp")
            try
                Hamster.run_calculation(Val{:standard}(), comm, conf, rank=rank, write_output=false)
                Hamster.collapse_eigenvalue_files(conf)
            finally
                Hamster.TEMP_DIR[] = "tmp"
            end
            @test !isfile("Es.dat")
            @test size(read_from_file("Es_cspbbr3.dat")) == (14, 1, 1)
            @test size(read_from_file("Es_gaas.dat")) == (8, 1, 1)
            labels_cspbbr3 = h5read("ham.h5", "basis_cspbbr3")
            @test length(labels_cspbbr3) == 14 && "Cs-s" in labels_cspbbr3 && "Br-px" in labels_cspbbr3
            @test h5read("ham.h5", "basis_gaas") == vcat(fill("Ga-sp3dr2", 4), fill("As-sp3dr2", 4))
            @test h5open(file -> haskey(file, "Hr_cspbbr3_1") && haskey(file, "Hr_gaas_1"), "ham.h5")
        end
    end
end

@testset "Universal fit with weights of the eigenvalue data" begin
    mktempdir() do dir
        cd(dir) do
            path = joinpath(@__DIR__, "test_files")
            strc_file = joinpath(dir, "strc_file.h5")
            write_universal_strc_file(strc_file)
            kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
            kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
            function fit(scale)
                eig_file = joinpath(dir, "eig_file.h5")
                isfile(eig_file) && rm(eig_file)
                h5open(eig_file, "w") do f
                    for (name, kp, Es) in (("cspbbr3", kp_cspbbr3, reshape(Es_cspbbr3[14:end, :], 17, 84, 1)),
                                           ("gaas", kp_gaas, reshape(Es_gaas, 48, 56, 1)))
                        g = create_group(f, name)
                        g["kpoints"] = kp; g["eigenvalues"] = Es
                        isnothing(scale) || (g["weights"] = fill(scale, size(Es, 1)))
                    end
                end
                conf = get_config(filename=joinpath(path, "hconf_universal"))
                set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
                set_value!(conf, "train_data", "Optimizer", eig_file)
                set_value!(conf, "xdatcar", "Supercell", strc_file)
                set_value!(conf, "niter", "Optimizer", 1)
                return Hamster.main(comm, conf, rank=rank).L_train
            end
            L = fit(nothing)
            @test fit(1.0) ≈ L
            @test fit(2.0)[:, 1] ≈ 2 .* L[:, 1]
        end
    end
end

@testset "Universal fit: radial functions of a system without validation structures" begin
    mktempdir() do dir
        cd(dir) do
            path = joinpath(@__DIR__, "test_files")
            strc_file, eig_file = joinpath(dir, "strc_file.h5"), joinpath(dir, "eig_file.h5")
            write_universal_strc_file(strc_file)
            kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
            kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
            h5open(strc_file, "r+") do f                              # three configurations of CsPbBr3, one of GaAs
                g = f["cspbbr3"]
                pos, lat = read(g["positions"]), read(g["lattice"])
                delete_object(g, "positions"); delete_object(g, "lattice")
                g["positions"] = repeat(pos, 1, 1, 3); g["lattice"] = repeat(lat, 1, 1, 3)
            end
            h5open(eig_file, "w") do f
                g1 = create_group(f, "cspbbr3")
                g1["kpoints"] = kp_cspbbr3; g1["eigenvalues"] = repeat(reshape(Es_cspbbr3[14:end, :], 17, 84, 1), 1, 1, 3)
                g2 = create_group(f, "gaas")
                g2["kpoints"] = kp_gaas; g2["eigenvalues"] = reshape(Es_gaas, 48, 56, 1)
            end
            conf = get_config(filename=joinpath(path, "hconf_universal"))
            set_value!(conf, "load_rllm", false)
            set_value!(conf, "rllm_file", joinpath(dir, "rllm.h5"))
            set_value!(conf, "train_data", "Optimizer", eig_file)
            set_value!(conf, "val_data", "Optimizer", eig_file)
            set_value!(conf, "val_mode", "Optimizer", "universal")
            set_value!(conf, "val_ratio", "Optimizer", 0.5)          # CsPbBr3: 2 training, 1 validation; GaAs: 1 training
            set_value!(conf, "niter", "Optimizer", 1)
            set_value!(conf, "xdatcar", "Supercell", strc_file)
            set_value!(conf, "Nconf", "Supercell", 2)
            set_value!(conf, "Nconf_max", "Supercell", 3)
            Hamster.main(comm, conf, rank=rank)
            labels = h5open(keys, joinpath(dir, "rllm.h5"))
            @test any(l -> occursin("Ga", l), labels) && any(l -> occursin("Pb", l), labels)
            @test h5read("hamster_out.h5", "gaas/val_config_inds") == Int[]
        end
    end
end

@testset "Universal fit: indices per system and validation structures of their own" begin
    mktempdir() do dir
        cd(dir) do
            path = joinpath(@__DIR__, "test_files")
            strc_file, eig_file = joinpath(dir, "strc_file.h5"), joinpath(dir, "eig_file.h5")
            val_strc_file, val_eig_file = joinpath(dir, "val_strc_file.h5"), joinpath(dir, "val_eig_file.h5")
            write_universal_strc_file(strc_file)
            kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
            kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
            h5open(strc_file, "r+") do f                              # three configurations of CsPbBr3, one of GaAs
                g = f["cspbbr3"]
                pos, lat = read(g["positions"]), read(g["lattice"])
                delete_object(g, "positions"); delete_object(g, "lattice")
                g["positions"] = repeat(pos, 1, 1, 3); g["lattice"] = repeat(lat, 1, 1, 3)
            end
            h5open(eig_file, "w") do f
                g1 = create_group(f, "cspbbr3")
                g1["kpoints"] = kp_cspbbr3; g1["eigenvalues"] = repeat(reshape(Es_cspbbr3[14:end, :], 17, 84, 1), 1, 1, 3)
                g2 = create_group(f, "gaas")
                g2["kpoints"] = kp_gaas; g2["eigenvalues"] = reshape(Es_gaas, 48, 56, 1)
            end
            h5open(val_strc_file, "w") do f                           # validation: GaAs only, two configurations
                gaas = h5read(strc_file, "gaas/positions")
                g = create_group(f, "gaas")
                g["positions"] = repeat(gaas, 1, 1, 2)
                g["lattice"] = repeat(h5read(strc_file, "gaas/lattice"), 1, 1, 2)
                g["atom_types"] = h5read(strc_file, "gaas/atom_types")
            end
            h5open(val_eig_file, "w") do f
                g = create_group(f, "gaas")
                g["kpoints"] = kp_gaas; g["eigenvalues"] = repeat(reshape(Es_gaas, 48, 56, 1), 1, 1, 2)
            end
            h5open(joinpath(dir, "inds.h5"), "w") do f
                create_group(f, "cspbbr3")["train_config_inds"] = [1, 3]
                create_group(f, "gaas")["train_config_inds"] = [1]
            end
            conf = get_config(filename=joinpath(path, "hconf_universal"))
            set_value!(conf, "load_rllm", false)
            set_value!(conf, "rllm_file", joinpath(dir, "rllm.h5"))
            set_value!(conf, "train_data", "Optimizer", eig_file)
            set_value!(conf, "val_data", "Optimizer", val_eig_file)
            set_value!(conf, "val_xdatcar", "Supercell", val_strc_file)
            set_value!(conf, "val_mode", "Optimizer", "universal")
            set_value!(conf, "niter", "Optimizer", 1)
            set_value!(conf, "xdatcar", "Supercell", strc_file)
            set_value!(conf, "config_inds", "Supercell", joinpath(dir, "inds.h5"))
            set_value!(conf, "Nconf", "Supercell", 1)
            set_value!(conf, "Nconf_max", "Supercell", 3)
            prof = Hamster.main(comm, conf, rank=rank)
            @test h5read("hamster_out.h5", "cspbbr3/train_config_inds") == [1, 3]
            @test h5read("hamster_out.h5", "gaas/train_config_inds") == [1]
            @test h5read("hamster_out.h5", "gaas/val_config_inds") == [1, 2]
            @test "val_config_inds" ∉ h5open(f -> keys(f["cspbbr3"]), "hamster_out.h5")
            @test all(isfinite, prof.L_val) && all(>(0), prof.L_val)
        end
    end
end

@testset "Fit of a primitive cell validated on universal structures" begin
    mktempdir() do dir
        cd(dir) do
            path = joinpath(@__DIR__, "test_files")
            val_strc_file, val_eig_file = joinpath(dir, "val_strc_file.h5"), joinpath(dir, "val_eig_file.h5")
            kp, Es, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
            poscar = Hamster.read_poscar(joinpath(path, "POSCAR_cspbbr3"))
            h5open(val_strc_file, "w") do f
                g = create_group(f, "cspbbr3")
                g["positions"] = repeat(poscar.rs_atom, 1, 1, 2)
                g["lattice"] = repeat(poscar.lattice, 1, 1, 2)
                g["atom_types"] = poscar.atom_types
            end
            h5open(val_eig_file, "w") do f
                g = create_group(f, "cspbbr3")
                g["kpoints"] = kp; g["eigenvalues"] = repeat(reshape(Es, size(Es)..., 1), 1, 1, 2)
            end
            conf = get_config(filename=joinpath(path, "hconf_universal"))
            set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
            set_value!(conf, "poscar", joinpath(path, "POSCAR_cspbbr3"))
            set_value!(conf, "train_mode", "Optimizer", "pc")
            set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_cspbbr3"))
            set_value!(conf, "bandmin", "Optimizer", 14)
            set_value!(conf, "val_mode", "Optimizer", "universal")
            set_value!(conf, "val_data", "Optimizer", val_eig_file)
            set_value!(conf, "niter", "Optimizer", 1)
            @test_throws "val_mode = universal, but train_mode = pc: without val_xdatcar" Hamster.main(comm, conf, rank=rank)
            set_value!(conf, "val_xdatcar", "Supercell", val_strc_file)
            @test Hamster.get_train_mode(conf) == "pc"
            prof = Hamster.main(comm, conf, rank=rank)
            @test h5read("hamster_out.h5", "cspbbr3/val_config_inds") == [1, 2]
            @test all(isfinite, prof.L_val) && all(>(0), prof.L_val)
        end
    end
end

@testset "Universal fit with fixed parameters of a system (target_directory)" begin
    mktempdir() do dir
        cd(dir) do
            path = joinpath(@__DIR__, "test_files")
            strc_file, eig_file = joinpath(dir, "strc_file.h5"), joinpath(dir, "eig_file.h5")
            write_universal_strc_file(strc_file)
            kp_gaas, Es_gaas, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
            kp_cspbbr3, Es_cspbbr3, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
            h5open(eig_file, "w") do f
                for (name, kp, Es) in (("cspbbr3", kp_cspbbr3, reshape(Es_cspbbr3[14:end, :], 17, 84, 1)),
                                       ("gaas", kp_gaas, reshape(Es_gaas, 48, 56, 1)))
                    g = create_group(f, name)
                    g["kpoints"] = kp; g["eigenvalues"] = Es
                end
            end
            function fit(target_dir=nothing)
                conf = get_config(filename=joinpath(path, "hconf_universal"))
                set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
                set_value!(conf, "train_data", "Optimizer", eig_file)
                set_value!(conf, "xdatcar", "Supercell", strc_file)
                set_value!(conf, "niter", "Optimizer", 1)
                isnothing(target_dir) || set_value!(conf, "target_directory", target_dir)
                return Hamster.main(comm, conf, rank=rank).L_train[:, 1]
            end
            L = fit()
            labels = Hamster.read_params("params.dat")[1]
            # GaAs with parameters of its own in target/DATA/gaas/LOPTICS/params.dat, CsPbBr3 with the fitted ones
            target = joinpath(dir, "target")
            mkpath(joinpath(target, "DATA", "plots"))
            loptics = mkpath(joinpath(target, "DATA", "gaas", "LOPTICS"))
            # the initial parameters (ones): the same loss as without target_directory
            Hamster.write_params(labels, ones(length(labels)), get_empty_config(), filename=joinpath(loptics, "params"))
            @test fit(target) ≈ L
            # other fixed parameters of GaAs: another loss
            Hamster.write_params(labels, fill(2.0, length(labels)), get_empty_config(), filename=joinpath(loptics, "params"))
            @test !(fit(target) ≈ L)
            @test Hamster.get_subdirs(target, ["gaas", "cspbbr3"]) == Dict("gaas" => loptics)
        end
    end
end

@testset "TB model with fixed parameters of a structure (target_directory)" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        conf = get_config(filename = joinpath(path, "hconf"))
        set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
        set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
        set_value!(conf, "verbosity", 0)
        strc = Structure(conf)
        basis = Basis(strc, conf)
        labels = basis.parameters
        N = length(labels)
        reference = TBModel([strc, strc], [basis, basis], comm, conf, write_summary=false)
        # params.dat of the fixed structure with the labels in another order: matched by label
        values = collect(1.0:N) ./ N
        Hamster.write_params(reverse(labels), reverse(values), get_empty_config(), filename=joinpath(dir, "params"))
        model = TBModel([strc, strc], [basis, basis], comm, conf, subdirs=["missing", dir], write_summary=false)
        @test model.fixed_params[1] == Float64[] && model.fixed_params[2] ≈ values
        @test Matrix.(get_hr(model, Hamster.Dense(), 2)) ≈ Matrix.(Hamster.get_hr(reference.hs[1], values, Hamster.Dense()))
        @test Matrix.(get_hr(model, Hamster.Dense(), 1)) ≈ Matrix.(get_hr(reference, Hamster.Dense(), 1))
        # The fixed structure does not contribute to the gradient of the model parameters
        reg = Hamster.Regularization(conf)
        dL = get_hr(reference, Hamster.Sparse(), 1)
        @test Hamster.get_model_gradient(model, [1, 2], reg, [dL, dL]) ≈ Hamster.get_model_gradient(model, [1], reg, [dL])
        @test any(!iszero, Hamster.get_model_gradient(model, [1], reg, [dL]))
        # init_params and the update_tb mask of the config apply to the model parameters
        Hamster.write_params(labels, fill(0.5, N), get_empty_config(), filename=joinpath(dir, "init"))
        set_value!(conf, "init_params", joinpath(dir, "init.dat"))
        set_value!(conf, "update_tb", "Optimizer", "1 2")
        model = TBModel([strc, strc], [basis, basis], comm, conf, subdirs=["missing", dir], write_summary=false)
        @test all(==(0.5), model.params)
        @test model.update == [n ≤ 2 for n in 1:N]
        # Every parameter of the basis has to be in the params.dat of the directory
        Hamster.write_params(labels[2:end], values[2:end], get_empty_config(), filename=joinpath(dir, "params"))
        @test_throws r"is not in" TBModel([strc, strc], [basis, basis], comm, conf, subdirs=["missing", dir], write_summary=false)
    end
end

@testset "Rank split by the estimated size of the systems (balance_ranks)" begin
    # Simple cubic lattice (a = 3 Å), one atom: within rcut only the atom itself, then also its 6 nearest neighbors;
    # every pair counts norb(i) × norb(j) matrix elements
    conf = get_empty_config()
    set_value!(conf, "orbitals", "Na", "s")
    lattice = Matrix(3.0I, 3, 3)
    na = [Hamster.element_to_number("Na")]
    @test Hamster.estimate_structure_cost(zeros(3, 1), na, lattice, conf, rcut=1.0) == 1
    @test Hamster.estimate_structure_cost(zeros(3, 1), na, lattice, conf, rcut=3.5) == 7
    set_value!(conf, "orbitals", "Na", "s px py pz")
    @test Hamster.estimate_structure_cost(zeros(3, 1), na, lattice, conf, rcut=3.5) == 7 * 16

    mktempdir() do dir
        cd(dir) do
            strc_file = joinpath(dir, "strc_file.h5")
            write_universal_strc_file(strc_file)
            conf = universal_standard_config(strc_file)
            # Costs of the reference structures in universal mode only (otherwise all configurations cost the same)
            costs = Hamster.get_system_costs(["cspbbr3", "gaas"], conf, mode="universal")
            @test all(>(1), values(costs)) && costs["gaas"] ≠ costs["cspbbr3"]
            @test isempty(Hamster.get_system_costs(["cspbbr3", "gaas"], conf, mode="md"))
            larger, smaller = sort(collect(keys(costs)), by=system -> -costs[system])

            # Two ranks: the larger system onto rank 0; with verbosity 2 the numbers of structures are printed
            set_value!(conf, "balance_ranks", "Supercell", true)
            set_value!(conf, "verbosity", 2)
            split_ranks(rank) = Hamster.local_structure_indices(conf, comm, optimize=false, rank=rank, nranks=2, write_output=false)
            local_inds = Ref{Any}()
            out = @capture_out local_inds[] = split_ranks(0)
            @test collect(keys(local_inds[][1])) == [larger] && isempty(local_inds[][2])
            @test occursin("Number of systems: 2, number of ranks: 2", out)
            @test occursin("Total : 2 train_inds | 0 val_inds", out)
            @test occursin("Rank 0 : 1 train_inds | 0 val_inds", out)
            set_value!(conf, "verbosity", 0)
            # Rank 1 gets the smaller system. The costs are computed on rank 0 and broadcast, which a single process
            # cannot imitate for rank 1, so its share is taken from the split with the costs directly
            train_inds = Dict(system => [1] for system in keys(costs))
            @test collect(keys(Hamster.split_indices_into_chunks(train_inds, 2, costs, rank=1))) == [smaller]
        end
    end
end
