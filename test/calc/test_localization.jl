function read_loc_datasets(file)
    h5open(file, "r") do h
        sort!([(string(k), string(d), read(h[k][d])) for k in keys(h) for d in keys(h[k]) if !(h[k][d] isa HDF5.Group)], by = x -> (x[1], x[2]))
    end
end

function loc_cspbbr3_conf(path; localization, midgap_tracking=false, sp_diag=false, eig_target=0.0, neig=6)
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
    isnothing(localization) || set_value!(conf, "localization", localization)
    isnothing(midgap_tracking) || set_value!(conf, "midgap_tracking", midgap_tracking)
    sp_diag && set_value!(conf, "sp_diag", true)
    set_value!(conf, "eig_target", eig_target)
    set_value!(conf, "neig", neig)
    return conf
end

function loc_md_conf(path; localization, midgap_tracking=false, sp_diag=false, eig_target=0.0, neig=10)
    conf = get_config(filename = joinpath(path, "hconf_std_md"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", "gamma")
    set_value!(conf, "config_inds", "Supercell", "1 2")
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    isnothing(localization) || set_value!(conf, "localization", localization)
    isnothing(midgap_tracking) || set_value!(conf, "midgap_tracking", midgap_tracking)
    sp_diag && set_value!(conf, "sp_diag", true)
    set_value!(conf, "eig_target", eig_target)
    set_value!(conf, "neig", neig)
    return conf
end

@testset "Localization analysis of a CsPbBr3 standard run (SOC)" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            # dense run without localization to get the mid-gap (middle of the largest gap of the spectrum)
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=false), rank=rank)
            Es_dense = read_from_file("Es.dat")
            s = sort(vec(Es_dense)); i = argmax(diff(s))
            target = (s[i] + s[i+1]) / 2

            # dense run with localization: the neig states around eig_target
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=true, eig_target=target), rank=rank)
            @test isfile("localization.h5")
            Es = read_from_file("Es.dat")
            Es = ndims(Es) == 3 ? Es[:, :, 1] : Es
            h5open("localization.h5") do h
                @test read(attributes(h)["neig"]) == 6
                @test read(attributes(h)["midgap_tracking"]) == false
                g = h["1"]
                E = read(g["energies"]); PR = read(g["participation_ratio"]); L = read(g["localization_length"])
                @test size(E) == size(PR) == size(L) == (6, 1)
                @test E[:, 1] ≈ Es[Hamster.states_near(Es[:, 1], target, 6), 1]
                @test all(1 .<= PR .<= 5)                       # PR between 1 and the number of atoms
                volume = read(attributes(g)["volume"])
                @test read(attributes(g)["natoms"]) == 5
                @test L ≈ (PR .* volume ./ 5) .^ (1 / 3)
                vbm, cbm, gap = read(g["vbm"]), read(g["cbm"]), read(g["gap"])
                @test gap[1] ≈ cbm[1] - vbm[1] > 0
                @test vbm[1] < target < cbm[1]
                sw = g["species_weight"]
                iv = findlast(<(target), E[:, 1])
                @test read(sw["Br"])[iv, 1] > 0.9                # the VBM lives on Br
                @test read(sw["Pb"])[iv+1, 1] == maximum(read(sw[s])[iv+1, 1] for s in keys(sw))  # the CBM mainly on Pb
                @test read(g["pr_vbm"])[1] ≈ PR[iv, 1] && read(g["pr_cbm"])[1] ≈ PR[iv+1, 1]
                @test read(g["eig_targets"]) == [target]
                @test read(attributes(g)["soc"]) == true
                @test read(attributes(g)["species"]) == ["Br", "Cs", "Pb"]
                @test read(attributes(g)["species_counts"]) == [3, 1, 1]     # N_Br, N_Cs, N_Pb of the 5-atom cell
            end
            @test occursin("Localization analysis (localization.h5): mean gap", read("hamster.out", String))
            dense_result = h5open("localization.h5") do h
                g = h["1"]
                Dict(k => read(g[k]) for k in ["gap", "vbm", "cbm", "pr_vbm", "pr_cbm", "participation_ratio"])
            end

            # sparse run with the same target: same band edges and PRs as the dense run
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=true, sp_diag=true, eig_target=target), rank=rank)
            Es_sparse = read_from_file("Es.dat")
            Es_sparse = ndims(Es_sparse) == 3 ? Es_sparse[:, :, 1] : Es_sparse
            @test size(Es_sparse) == (6, 1)
            h5open("localization.h5") do h
                g = h["1"]
                @test read(g["energies"]) ≈ Es_sparse
                @test read(g["gap"]) ≈ dense_result["gap"] atol = 1e-8
                @test read(g["vbm"]) ≈ dense_result["vbm"] atol = 1e-8
                @test read(g["cbm"]) ≈ dense_result["cbm"] atol = 1e-8
                @test read(g["pr_vbm"]) ≈ dense_result["pr_vbm"] atol = 1e-6
                @test read(g["pr_cbm"]) ≈ dense_result["pr_cbm"] atol = 1e-6
                @test read(g["participation_ratio"]) ≈ dense_result["participation_ratio"] atol = 1e-6
            end

            # tag off: no localization.h5 and identical Es.dat as with the tag on and as a default run (tag not set)
            rm("localization.h5", force=true)
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=false, sp_diag=true, eig_target=target), rank=rank)
            @test !isfile("localization.h5")
            @test read_from_file("Es.dat") ≈ Es_sparse
            Hamster.main(comm, loc_cspbbr3_conf(path, localization=nothing, sp_diag=true, eig_target=target), rank=rank)
            @test !isfile("localization.h5")
            @test read_from_file("Es.dat") ≈ Es_sparse
        end
    end
end

@testset "Mid-gap tracking over MD frames" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            # dense run to get the mid-gap of the first frame (middle of its largest gap)
            Hamster.main(comm, loc_md_conf(path, localization=false), rank=rank)
            Es_dense = read_from_file("Es.dat")
            s = sort(Es_dense[:, 1, 1]); i = argmax(diff(s))
            target = (s[i] + s[i+1]) / 2
            inds = h5read("hamster_out.h5", "config_inds")

            # sparse run with a fixed target
            Hamster.main(comm, loc_md_conf(path, localization=true, sp_diag=true, eig_target=target), rank=rank)
            Es_fixed = read_from_file("Es.dat")
            fixed = h5open("localization.h5") do h
                Dict(ind => (gap=read(h["$ind"]["gap"]), vbm=read(h["$ind"]["vbm"]), cbm=read(h["$ind"]["cbm"]),
                             midgap=read(h["$ind"]["midgap"]), pr_vbm=read(h["$ind"]["pr_vbm"]),
                             pr_cbm=read(h["$ind"]["pr_cbm"]), targets=read(h["$ind"]["eig_targets"]),
                             energies=read(h["$ind"]["energies"])) for ind in inds)
            end
            @test all(f.targets == [target] for f in values(fixed))

            # sparse run with mid-gap tracking: the same band edges, and the target of the second frame is the
            # mid-gap of the first
            Hamster.main(comm, loc_md_conf(path, localization=true, midgap_tracking=true, sp_diag=true, eig_target=target), rank=rank)
            Es_tracked = read_from_file("Es.dat")
            tracked = h5open("localization.h5") do h
                Dict(ind => (gap=read(h["$ind"]["gap"]), vbm=read(h["$ind"]["vbm"]), cbm=read(h["$ind"]["cbm"]),
                             midgap=read(h["$ind"]["midgap"]), pr_vbm=read(h["$ind"]["pr_vbm"]),
                             pr_cbm=read(h["$ind"]["pr_cbm"]), targets=read(h["$ind"]["eig_targets"]),
                             energies=read(h["$ind"]["energies"])) for ind in inds)
            end
            @test Es_tracked ≈ Es_fixed                                    # same stored energies as with fixed targets
            for ind in inds
                @test tracked[ind].gap ≈ fixed[ind].gap atol = 1e-8
                @test tracked[ind].vbm ≈ fixed[ind].vbm atol = 1e-8
                @test tracked[ind].cbm ≈ fixed[ind].cbm atol = 1e-8
                # the PR of a degenerate edge state depends on the arbitrary eigenvector within the degenerate
                # subspace, so only a loose agreement is expected here
                @test tracked[ind].pr_vbm ≈ fixed[ind].pr_vbm rtol = 0.25
                @test tracked[ind].pr_cbm ≈ fixed[ind].pr_cbm rtol = 0.25
            end
            @test tracked[inds[1]].targets == [target]                    # first frame: eig_target
            @test tracked[inds[2]].targets ≈ tracked[inds[1]].midgap       # later frames: previous mid-gap
            @test occursin("Localization analysis", read("hamster.out", String))

            # resume: delete the group of one frame and rerun; it is recomputed, the other frame is kept as is,
            # Es.dat is still complete and the summary is written again
            h5open("localization.h5", "r+") do h
                delete_object(h["$(inds[2])"])
            end
            Hamster.main(comm, loc_md_conf(path, localization=true, midgap_tracking=true, sp_diag=true, eig_target=target), rank=rank)
            @test size(read_from_file("Es.dat"), 3) == 2
            h5open("localization.h5") do h
                @test all(haskey(h, "$ind") for ind in inds)
                for ind in inds
                    @test read(h["$ind"]["gap"]) ≈ tracked[ind].gap atol = 1e-10
                    @test read(h["$ind"]["energies"]) ≈ tracked[ind].energies atol = 1e-10
                    @test read(h["$ind"]["eig_targets"]) ≈ tracked[ind].targets atol = 1e-10
                end
            end
            @test occursin("Localization analysis", read("hamster.out", String))
            # a rerun without changes resumes everything and leaves the file unchanged
            before = read_loc_datasets("localization.h5")
            Hamster.main(comm, loc_md_conf(path, localization=true, midgap_tracking=true, sp_diag=true, eig_target=target), rank=rank)
            after = read_loc_datasets("localization.h5")
            @test length(after) == length(before)
            @test all(a[1:2] == b[1:2] && a[3] ≈ b[3] for (a, b) in zip(after, before))

            # midgap_tracking without localization is an error
            conf = loc_md_conf(path, localization=false, midgap_tracking=true, sp_diag=true, eig_target=target)
            @test_throws ErrorException Hamster.main(comm, conf, rank=rank)
        end
    end
end
