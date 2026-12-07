function set_loc_tags!(conf, localization, sp_diag, eig_target, neig)
    isnothing(localization) || set_value!(conf, "localization", localization)
    sp_diag && set_value!(conf, "sp_diag", true)
    set_value!(conf, "eig_target", eig_target)
    set_value!(conf, "neig", neig)
    return conf
end

read_loc(inds) = h5open("localization.h5") do h
    Dict(ind => NamedTuple(Symbol(k) => read(h["$ind"][k]) for k in ("gap", "vbm", "cbm", "midgap", "pr_vbm", "pr_cbm", "eig_targets")) for ind in inds)
end

function loc_cspbbr3_conf(path; localization, sp_diag=false, eig_target=0.0, neig=6)
    conf = get_config(filename = joinpath(path, "hconf_std"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))
    set_value!(conf, "soc", true)
    set_value!(conf, "rcut", 6.2)
    set_value!(conf, "sp_mode", true)
    set_value!(conf, "load_rllm", true)
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "orbitals", "Cs", "s")
    set_value!(conf, "orbitals", "Pb", "s px py pz")
    set_value!(conf, "orbitals", "Br", "px py pz")
    set_value!(conf, "alpha", "Cs", 3.77385)
    set_value!(conf, "alpha", "Pb", 29.83655)
    set_value!(conf, "alpha", "Br", 16.93986)
    return set_loc_tags!(conf, localization, sp_diag, eig_target, neig)
end

function loc_md_conf(path; localization, sp_diag=false, eig_target=0.0, neig=10)
    conf = get_config(filename = joinpath(path, "hconf_std_md"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", "gamma")
    set_value!(conf, "config_inds", "Supercell", "1 2")
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    return set_loc_tags!(conf, localization, sp_diag, eig_target, neig)
end

@testset "Localization analysis of a CsPbBr3 standard run (SOC)" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=false), rank=rank)
            Es_dense = read_from_file("Es.dat")
            s = sort(vec(Es_dense)); i = argmax(diff(s))
            target = (s[i] + s[i+1]) / 2

            Hamster.main(comm, loc_cspbbr3_conf(path, localization=true, eig_target=target), rank=rank)
            @test isfile("localization.h5")
            Es = read_from_file("Es.dat")
            Es = ndims(Es) == 3 ? Es[:, :, 1] : Es
            h5open("localization.h5") do h
                @test read(attributes(h)["neig"]) == 6
                g = h["1"]
                E = read(g["energies"]); PR = read(g["participation_ratio"]); L = read(g["localization_length"])
                @test size(E) == size(PR) == size(L) == (6, 1)
                @test E[:, 1] ≈ Es[Hamster.states_near(Es[:, 1], target, 6), 1]
                @test all(1 .<= PR .<= 5)
                volume = read(attributes(g)["volume"])
                @test read(attributes(g)["natoms"]) == 5
                @test L ≈ (PR .* volume ./ 5) .^ (1 / 3)
                vbm, cbm, gap = read(g["vbm"]), read(g["cbm"]), read(g["gap"])
                @test gap[1] ≈ cbm[1] - vbm[1] > 0
                @test vbm[1] < target < cbm[1]
                sw = g["species_weight"]
                iv = findlast(<(target), E[:, 1])
                @test read(sw["Br"])[iv, 1] > 0.9
                @test read(sw["Pb"])[iv+1, 1] == maximum(read(sw[s])[iv+1, 1] for s in keys(sw))
                @test read(g["pr_vbm"])[1] ≈ PR[iv, 1] && read(g["pr_cbm"])[1] ≈ PR[iv+1, 1]
                @test read(g["eig_targets"]) == [target]
                @test read(attributes(g)["soc"]) == true
                @test read(attributes(g)["species"]) == ["Br", "Cs", "Pb"]
                @test read(attributes(g)["species_counts"]) == [3, 1, 1]
            end
            @test occursin("Localization analysis (localization.h5): mean gap", read("hamster.out", String))
            dense_result = h5open("localization.h5") do h
                g = h["1"]
                Dict(k => read(g[k]) for k in ["gap", "vbm", "cbm", "pr_vbm", "pr_cbm", "participation_ratio"])
            end

            Hamster.main(comm, loc_cspbbr3_conf(path, localization=true, sp_diag=true, eig_target=target), rank=rank)
            Es_sparse = read_from_file("Es.dat")
            Es_sparse = ndims(Es_sparse) == 3 ? Es_sparse[:, :, 1] : Es_sparse
            @test size(Es_sparse) == (6, 1)
            h5open("localization.h5") do h
                g = h["1"]
                @test read(g["energies"]) ≈ Es_sparse
                for k in ("gap", "vbm", "cbm")
                    @test read(g[k]) ≈ dense_result[k] atol = 1e-8
                end
                for k in ("pr_vbm", "pr_cbm", "participation_ratio")
                    @test read(g[k]) ≈ dense_result[k] atol = 1e-6
                end
            end

            for sp_diag in (false, true)
                conf = loc_cspbbr3_conf(path, localization=true, sp_diag=sp_diag, eig_target="auto")
                set_value!(conf, "nelec", "Pb", 2.0)
                Hamster.main(comm, conf, rank=rank)
                auto = read_loc([1])[1]
                @test auto.vbm ≈ dense_result["vbm"] atol = 1e-8
                @test auto.cbm ≈ dense_result["cbm"] atol = 1e-8
                @test auto.vbm[1] < auto.eig_targets[1] < auto.cbm[1]
                sp_diag || @test auto.eig_targets ≈ auto.midgap
            end

            Hamster.main(comm, loc_cspbbr3_conf(path, localization=false, sp_diag=true, eig_target=target), rank=rank)
            @test !isfile("localization.h5")
            @test read_from_file("Es.dat") ≈ Es_sparse
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=nothing, sp_diag=true, eig_target=target), rank=rank)
            @test !isfile("localization.h5")
            @test read_from_file("Es.dat") ≈ Es_sparse
        end
    end
end

@testset "Automatic target over MD frames" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            inds = [1, 2]
            Hamster.main(comm, loc_md_conf(path, localization=true, eig_target="auto"), rank=rank)
            Es_dense = read_from_file("Es.dat")
            dense = read_loc(inds)
            for (n, ind) in enumerate(inds)
                @test count(<(dense[ind].eig_targets[1]), Es_dense[:, 1, n]) == size(Es_dense, 1) ÷ 2
                @test dense[ind].eig_targets ≈ dense[ind].midgap
            end

            Hamster.main(comm, loc_md_conf(path, localization=true, sp_diag=true, eig_target="auto"), rank=rank)
            sparse_auto = read_loc(inds)
            for ind in inds
                @test sparse_auto[ind].vbm ≈ dense[ind].vbm atol = 1e-8
                @test sparse_auto[ind].cbm ≈ dense[ind].cbm atol = 1e-8
                @test sparse_auto[ind].vbm[1] < sparse_auto[ind].eig_targets[1] < sparse_auto[ind].cbm[1]
            end
        end
    end
end
