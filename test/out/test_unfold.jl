@testset "Band unfolding" begin
    path = joinpath(@__DIR__, "..", "model", "test_files")
    function gaas_config(poscar; sparse=false)
        conf = get_empty_config()
        set_value!(conf, "poscar", poscar)
        for (element, alpha) in ("Ga" => 9, "As" => 13)
            set_value!(conf, "orbitals", element, "sp3dr2 sp3dr2 sp3dr2 sp3dr2")
            set_value!(conf, "n", element, 3)
            set_value!(conf, "alpha", element, alpha)
        end
        set_value!(conf, "NNaxes", "As", true)
        set_value!(conf, "load_rllm", true)
        set_value!(conf, "rllm_file", joinpath(path, "rllm_true.dat"))
        set_value!(conf, "rcut", 5)
        set_value!(conf, "init_params", joinpath(path, "params.dat"))
        set_value!(conf, "verbosity", 0)
        if sparse
            set_value!(conf, "sp_mode", true); set_value!(conf, "sp_diag", true)
            set_value!(conf, "neig", 12); set_value!(conf, "eig_target", 2.0)
        end
        return conf
    end
    model(conf) = (strc = Structure(conf); basis = Basis(strc, conf);
                   (strc, basis, EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)))

    mktempdir() do dir
        # Ideal 2x2x2 supercell of the primitive GaAs cell
        pc = Hamster.read_poscar(joinpath(path, "POSCAR_gaas"))
        sc_poscar = joinpath(dir, "POSCAR_sc")
        open(sc_poscar, "w") do f
            println(f, "GaAs 2x2x2\n1.0")
            for a in eachcol(pc.lattice); println(f, join(2 .* a, " ")); end
            println(f, "Ga As\n8 8\nDirect")
            for atom in 1:2, n1 in 0:1, n2 in 0:1, n3 in 0:1
                println(f, join((pc.rs_atom[:, atom] .+ [n1, n2, n3]) ./ 2, " "))
            end
        end
        ks = [0 0.25 0.5 0.5 0.3 0.125; 0 0 0 0.5 0.1 0.875; 0 0 0 0 0.2 0.5]

        conf_pc = gaas_config(joinpath(path, "POSCAR_gaas"))
        _, _, ham_pc = model(conf_pc)
        Es_pc, _ = diagonalize(get_hamiltonian(ham_pc, 1, ks))

        conf_sc = gaas_config(sc_poscar)
        strc, basis, ham_sc = model(conf_sc)
        umap = Hamster.UnfoldMap(strc, basis, pc.lattice, pc.rs_atom, pc.atom_types)
        @test umap.Nc == 8 && umap.Nj == 8 && umap.M == 2I
        Ks, kgroups = Hamster.supercell_kpoints(ks, umap)
        @test size(Ks, 2) == 4    # Γ, (0.5,0,0), (0.5,0.5,0) fold onto Γ
        @test sort(kgroups[1]) == [1, 3, 4]

        # Perfect supercell: weights 0 or 1, eight states with weight 1 at the eigenvalues of the primitive cell
        Es, Ws = Hamster.unfold_structure(ham_sc, 1, umap, ks, conf_sc)
        @test size(Es) == (64, 6)
        # (degenerate states can mix, so the weights are summed over groups of degenerate states)
        degenerate_groups(E) = (groups = [[1]]; for n in 2:length(E); E[n] - E[n-1] < 1e-6 ? push!(groups[end], n) : push!(groups, [n]); end; groups)
        @test all(k -> sum(Ws[:, k]) ≈ 8, axes(Ws, 2))
        for k in axes(ks, 2)
            groups = degenerate_groups(Es[:, k])
            Wg = [sum(Ws[g, k]) for g in groups]
            @test all(w -> isapprox(w, round(w), atol=1e-8), Wg)
            unfolded = reduce(vcat, [fill(Es[first(g), k], round(Int, w)) for (g, w) in zip(groups, Wg)])
            @test unfolded ≈ Es_pc[:, k] atol=1e-6
        end

        # Same weights as the pair sum over all copies of an orbital (earlier implementation)
        vs = randn(ComplexF64, 64, 3); k = ks[:, 5]
        W = zeros(3); Hamster.spectral_weights!(W, vs, k, umap)
        W_pairs = [real(sum(conj(vs[i, N]) * vs[i2, N] * cis(2π * dot(k, umap.T[:, i2] - umap.T[:, i]))
                            for i in 1:64, i2 in 1:64 if umap.group[i] == umap.group[i2])) / umap.Nc for N in 1:3]
        @test W ≈ W_pairs

        # Partial diagonalization (shift-invert): the 12 states closest to the target
        conf_sp = gaas_config(sc_poscar, sparse=true)
        _, _, ham_sp = model(conf_sp)
        Es_sp, Ws_sp = Hamster.unfold_structure(ham_sp, 1, umap, ks, conf_sp)
        @test size(Es_sp) == (12, 6)
        for k in axes(ks, 2)
            @test all(N -> minimum(abs.(Es[:, k] .- Es_sp[N, k])) < 1e-6, axes(Es_sp, 1))
            # Weight of every complete group of degenerate states = weight of the full diagonalization
            for g in degenerate_groups(Es[:, k])
                inside = findall(N -> abs(Es_sp[N, k] - Es[first(g), k]) < 1e-6, axes(Es_sp, 1))
                length(inside) == length(g) && @test sum(Ws_sp[inside, k]) ≈ sum(Ws[g, k]) atol=1e-6
            end
        end

        # ARPACK (shift-invert): the eigenvectors of degenerate states are orthonormalized
        Hk = get_hamiltonian(ham_sp, 1, ks[:, 1:1])[1]
        E_ar, V_ar = diagonalize(Hk, Neig=12, target=2.0, method="shift-invert")
        Hamster.orthonormalize_degenerate!(E_ar, V_ar)
        @test issorted(E_ar)
        @test norm(V_ar' * V_ar - I) < 1e-8
        @test norm(Hk * V_ar - V_ar * Diagonal(E_ar)) < 1e-6

        # Spectral function: integral over the energy = sum of the weights
        energies = range(minimum(Es) - 1, maximum(Es) + 1, length=4000)
        A = Hamster.spectral_function(Es, Ws, energies, 0.05)
        @test all(k -> isapprox(sum(A[:, k]) * step(energies), 8, rtol=1e-3), axes(A, 2))

        # KPM: moments of the Bloch starting vectors = moments of the exact eigenvalues and weights
        M = 40
        μs, centers, halfwidths = Hamster.kpm_unfold_structure(ham_sc, 1, umap, ks, M)
        for k in axes(ks, 2)
            x = (Es[:, k] .- centers[k]) ./ halfwidths[k]
            @test maximum(abs, x) < 1
            μ_exact = [sum(Ws[:, k] .* cos.(m .* acos.(x))) for m in 0:M-1]
            @test μs[:, k] ≈ μ_exact atol=1e-8
        end
        A_kpm = Hamster.kpm_spectral_function(Hamster.kpm_unfold_structure(ham_sc, 1, umap, ks, 512)..., energies)
        @test all(k -> isapprox(sum(A_kpm[:, k]) * step(energies), 8, rtol=1e-2), axes(A_kpm, 2))

        # Device code path (ArrayDevice with host arrays): same weights and moments as the host path
        ham_dev = EffectiveHamiltonian([strc], [basis], comm, conf_sc, rank=rank, nranks=nranks, device=Hamster.ArrayDevice(Array))
        Es_dev, Ws_dev = Hamster.unfold_structure(ham_dev, 1, umap, ks, conf_sc)
        @test Es_dev ≈ Es atol=1e-8
        @test all(k -> sum(Ws_dev[:, k]) ≈ 8, axes(Ws_dev, 2))
        @test Hamster.kpm_unfold_structure(ham_dev, 1, umap, ks, M)[1] ≈ μs atol=1e-8

        # Effective bands of the ideal supercell: the bands of the primitive cell
        energies_fine = range(minimum(Es) - 1, maximum(Es) + 1, length=100000)
        Eb, lower, upper = Hamster.effective_bands(energies_fine, Hamster.spectral_function(Es, Ws, energies_fine, 0.001))
        @test size(Eb) == (8, 6)
        @test maximum(abs, Eb .- Es_pc) < 0.002     # bands closer than σ shift each other by up to ~σ
        @test all(lower .< Eb .< upper) && maximum(upper .- lower) < 0.01

        # Non-integer weight below the gap (1.8 of 2 valence bands at this k): band edges and ribbons stay out of the gap
        energies_gap = range(-3, 3, length=6001)
        A_gap = [1.8 * exp(-(e + 1)^2 / 0.02) + 2.2 * exp(-(e - 1)^2 / 0.02) for e in energies_gap, _ in 1:1] ./ sqrt(0.02π)
        Eb, lower, upper = Hamster.effective_bands(energies_gap, A_gap, nbands=4)
        @test all(<(-0.5), [Eb[1:2]; lower[1:2]; upper[1:2]]) && all(>(0.5), [Eb[3:4]; lower[3:4]; upper[3:4]])
        @test Hamster.gap_ranges(energies_gap, vec(A_gap), 0.01, 0.1) |> length == 3

        # Band-resolved weights: projections onto the band states of the primitive cell (same model)
        Epc, Xpc = Hamster.primitive_bands(conf_sc, Hamster.read_unfold_primitive_cell(conf_sc, poscar=joinpath(path, "POSCAR_gaas")), ks)
        @test Epc ≈ Es_pc atol=1e-10
        Es_b, Ws_b, Wb = Hamster.unfold_structure(ham_sc, 1, umap, ks, conf_sc, bands=Xpc, band_energies=Epc)
        @test dropdims(sum(Wb, dims=1), dims=1) ≈ Ws_b atol=1e-10
        for k in axes(ks, 2), n in 1:8
            @test sum(Wb[n, :, k]) ≈ 1 atol=1e-10                         # ideal: every band is one supercell state
            @test sum(Wb[n, :, k] .* Es_b[:, k]) ≈ Epc[n, k] atol=1e-6    # at the energy of the band (averaged within degenerate bands)
        end
        μs_b, c_b, h_b, μb = Hamster.kpm_unfold_structure(ham_sc, 1, umap, ks, M, bands=Xpc, band_energies=Epc)
        @test μs_b ≈ μs atol=1e-8                                         # the same space of starting vectors
        @test all(μb[1, :, :] .≈ 1)
        @test c_b' .+ h_b' .* μb[2, :, :] ≈ Epc atol=1e-6                # mean energy of every band (first moment)
        med, lo, hi, mean, sd, weight = Hamster.band_resolved_bands(energies_fine,
            permutedims(reduce((a, b) -> cat(a, b, dims=3), [Hamster.spectral_function(Es_b, Wb[n, :, :], energies_fine, 0.001) for n in 1:8]), (1, 3, 2)))
        @test maximum(abs, med .- Epc) < 1e-4 && maximum(abs, mean .- Epc) < 1e-4 && all(weight .≈ 1)
        @test all(lo .< med .< hi) && maximum(sd) < 0.0011

        # Standard run with an Unfold block (exact and kpm)
        h5open(joinpath(dir, "kpoints_pc.h5"), "w") do f; f["kpoints"] = ks; end
        for method in ("exact", "kpm")
            cd(dir) do
                conf = gaas_config(sc_poscar)
                set_value!(conf, "poscar", "Unfold", joinpath(path, "POSCAR_gaas"))
                set_value!(conf, "kpoints", "Unfold", joinpath(dir, "kpoints_pc.h5"))
                set_value!(conf, "method", "Unfold", method)
                set_value!(conf, "kpm_moments", "Unfold", 256)
                set_value!(conf, "band_resolved", "Unfold", true)
                Hamster.main(comm, conf, rank=rank)
                h5open("unfold.h5") do f
                    @test read(f["kpoints"]) == ks
                    @test size(read(f["spectral_function"])) == (1000, 6)
                    @test read(attributes(f)["method"]) == method
                    @test haskey(f, "effective_bands") && size(read(f["effective_bands/energies"])) == (8, 6)
                    @test haskey(f, "1/" * (method == "exact" ? "Ws" : "moments"))
                    @test size(read(f["band_resolved/spectral_function"])) == (1000, 8, 6)
                    @test read(f["band_resolved/primitive_bands"]) ≈ Es_pc atol=1e-10
                    @test all(isapprox.(read(f["band_resolved/weight"]), 1, atol=0.01))
                    # exact: on the energy grid; kpm: from the moments (exact): the ideal bands have no width
                    @test maximum(abs, read(f["band_resolved/mean"]) .- Es_pc) < (method == "exact" ? 0.01 : 1e-6)
                    method == "kpm" && @test maximum(read(f["band_resolved/std"])) < 1e-3
                end
                method == "exact" && @test maximum(abs, h5read("unfold.h5", "effective_bands/energies") .- Es_pc) < 2 * 0.05   # ~σ
            end
        end

        # Defects: vacancy (As missing), antisite (As on a Ga site), interstitial (Ga on the empty tetrahedral site)
        function defect_poscar(name, ga, as)
            file = joinpath(dir, name)
            open(file, "w") do f
                println(f, "GaAs defect\n1.0"); for a in eachcol(pc.lattice); println(f, join(2 .* a, " ")); end
                println(f, "Ga As\n$(length(ga)) $(length(as))\nDirect")
                foreach(r -> println(f, join(r, " ")), vcat(ga, as))
            end
            return file
        end
        sites(atom) = [(pc.rs_atom[:, atom] .+ [n1, n2, n3]) ./ 2 for n1 in 0:1 for n2 in 0:1 for n3 in 0:1]
        defects = [("vacancy", sites(1), sites(2)[1:7], (0, 0, 1), 7.5),
                   ("antisite", sites(1)[2:8], [[sites(1)[1]]; sites(2)], (1, 0, 0), 8.0),
                   ("interstitial", [sites(1); [fill(0.375, 3)]], sites(2), (0, 1, 0), 8.0)]
        for (name, ga, as, (nsub, nunmapped, nvacant), total) in defects
            conf_d = gaas_config(defect_poscar("POSCAR_$name", ga, as))
            strc_d, basis_d, ham_d = model(conf_d)
            umap_d = Hamster.UnfoldMap(strc_d, basis_d, pc.lattice, pc.rs_atom, pc.atom_types)
            @test length.((umap_d.substituted, umap_d.unmapped, umap_d.vacant)) == (nsub, nunmapped, nvacant)
            Es_d, Ws_d = Hamster.unfold_structure(ham_d, 1, umap_d, ks, conf_d)
            @test all(k -> sum(Ws_d[:, k]) ≈ total, axes(Ws_d, 2))
            @test all(w -> -1e-10 < w < 1 + 1e-10, Ws_d)
            μ_d = Hamster.kpm_unfold_structure(ham_d, 1, umap_d, ks, 4)[1]
            @test all(k -> μ_d[1, k] ≈ total, axes(μ_d, 2))
        end

        # Vacancy position; split interstitial (a second As 0.3 Å from an As site): the closer atom is mapped
        strc_v, basis_v, _ = model(gaas_config(defect_poscar("POSCAR_vac", sites(1), sites(2)[1:7])))
        umap_v = Hamster.UnfoldMap(strc_v, basis_v, pc.lattice, pc.rs_atom, pc.atom_types)
        @test umap_v.vacant == [2] && umap_v.vacant_positions[:, 1] ≈ 2 .* (pc.lattice * sites(2)[8])
        shift = pc.lattice \ [0.3, 0, 0] ./ 2
        strc_s, basis_s, _ = model(gaas_config(defect_poscar("POSCAR_split", sites(1), [sites(2); [sites(2)[3] .+ shift]])))
        umap_s = Hamster.UnfoldMap(strc_s, basis_s, pc.lattice, pc.rs_atom, pc.atom_types)
        @test umap_s.unmapped == [17] && isempty(umap_s.vacant) && umap_s.site[11] == 2
        # Two As vacancies
        strc_2, basis_2, _ = model(gaas_config(defect_poscar("POSCAR_2vac", sites(1), sites(2)[[1, 2, 3, 5, 6, 7]])))
        @test length(Hamster.UnfoldMap(strc_2, basis_2, pc.lattice, pc.rs_atom, pc.atom_types).vacant) == 2

        # Substituted atom with other orbitals than the site: orbitals assigned by type, those without a counterpart unmapped
        let ga = Hamster.element_to_number("Ga"), as = Hamster.element_to_number("As")
            orbital(type) = (type = type,)
            strc_x = (lattice = [6.0 0 0; 0 3.0 0; 0 0 3.0],
                      ions = [Hamster.Ion(ga, SVector(0.0, 0.0, 0.0), zeros(3)), Hamster.Ion(as, SVector(3.0, 0.0, 0.0), zeros(3))])
            basis_x = (orbitals = [orbital.([:s, :px, :py, :pz]), orbital.([:px, :s, :dz2])],)
            umap_x = Hamster.UnfoldMap(strc_x, basis_x, Matrix(3.0I, 3, 3), zeros(3, 1), [ga])
            @test umap_x.substituted == [2] && isempty(umap_x.unmapped) && isempty(umap_x.vacant)
            @test umap_x.Nc == 2 && umap_x.Nj == 4
            @test umap_x.group == [1, 2, 3, 4, 2, 1, 0]
        end

        # Standard run of the supercell with a vacancy: the defects are reported, and no effective bands (states missing)
        cd(dir) do
            conf = gaas_config(joinpath(dir, "POSCAR_vacancy"))
            set_value!(conf, "verbosity", 1)
            set_value!(conf, "poscar", "Unfold", joinpath(path, "POSCAR_gaas"))
            set_value!(conf, "kpoints", "Unfold", joinpath(dir, "kpoints_pc.h5"))
            out = @capture_out Hamster.main(comm, conf, rank=rank)
            @test occursin("Unfolding: 0 substituted and 0 unmapped atoms, 1 vacant sites", out)
            @test occursin("Unfolding: no effective bands, the spectral function does not contain all states", out)
            @test h5open(f -> !haskey(f, "effective_bands") && haskey(f, "spectral_function"), "unfold.h5")
        end

        # Displaced positions (pos - dist): an atom moved by 0.4 Å is still mapped with tol = 1, not with the default tol
        strc_m = Hamster.Structure(strc.system, strc.lattice, strc.Rs,
                                   [Hamster.Ion(ion.type, ion.pos, i == 1 ? [0.4, 0, 0] : zeros(3)) for (i, ion) in enumerate(strc.ions)],
                                   strc.point_grid)
        @test isempty(Hamster.UnfoldMap(strc_m, basis, pc.lattice, pc.rs_atom, pc.atom_types, displaced=true, tol=1.0).unmapped)
        @test Hamster.UnfoldMap(strc_m, basis, pc.lattice, pc.rs_atom, pc.atom_types, displaced=true, tol=0.3).unmapped == [1]

        # Mapping errors
        @test_throws ErrorException Hamster.UnfoldMap(strc, basis, 1.5 .* pc.lattice, pc.rs_atom, pc.atom_types)
        @test_throws ErrorException Hamster.UnfoldMap(strc, basis, pc.lattice, pc.rs_atom .+ 0.1, pc.atom_types, tol=0.1)
        # Universal mode: two systems (2x2x2 and 2x2x1 supercells, the first with a distorted snapshot), the primitive
        # cells as system_PC groups of the structure file, and one KPOINTS file for the run and the unfolding
        strc_file = joinpath(dir, "structures.h5")
        rng = Hamster.Random.MersenneTwister(3)
        h5open(strc_file, "w") do f
            for (name, n) in (("GaAs", (2, 2, 2)), ("GaAs_221", (2, 2, 1)))
                rs = reduce(hcat, [(pc.rs_atom[:, a] .+ [n1, n2, n3]) ./ collect(n) for a in 1:2 for n1 in 0:n[1]-1 for n2 in 0:n[2]-1 for n3 in 0:n[3]-1])
                g = create_group(f, name)
                g["rs_atom"] = rs
                g["lattice"] = reshape(pc.lattice .* transpose(collect(n)), 3, 3, 1)
                g["atom_types"] = repeat(pc.atom_types, inner=prod(n))
                g["configs"] = cat(rs, rs .+ 0.003 .* randn(rng, size(rs)), dims=3)
                gp = create_group(f, name * "_PC")
                gp["rs_atom"] = pc.rs_atom; gp["lattice"] = reshape(pc.lattice, 3, 3, 1); gp["atom_types"] = pc.atom_types
                gp["configs"] = reshape(pc.rs_atom, 3, 2, 1)
            end
        end
        kpoints_file = joinpath(dir, "KPOINTS")
        write(kpoints_file, "path\n4\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0.5 ! X\n\n0.5 0 0.5 ! X\n0.5 0.25 0.75 ! W\n")
        ks_path = Hamster.read_kpoints(kpoints_file)
        Es_path, _ = diagonalize(get_hamiltonian(ham_pc, 1, ks_path))
        cd(dir) do
            conf = gaas_config(sc_poscar)
            set_value!(conf, "kpoints", kpoints_file)
            for (key, value) in ("xdatcar" => strc_file, "Nconf" => 2, "Nconf_max" => 2)
                set_value!(conf, key, "Supercell", value)
            end
            set_value!(conf, "kpoints", "Unfold", kpoints_file)
            set_value!(conf, "band_resolved", "Unfold", true)
            @test Hamster.get_unfold_poscar(conf) == strc_file
            pc_h5 = Hamster.read_unfold_primitive_cell(conf, "GaAs")
            @test pc_h5.lattice ≈ pc.lattice && pc_h5.rs_atom ≈ pc.rs_atom && pc_h5.atom_types == pc.atom_types
            Hamster.main(comm, conf, rank=rank)
            # The same k-points for both systems in the eigenvalues of the run
            h5open("eval_eigenval.h5") do f
                @test size(read(f["GaAs/eigenvalues"]))[1:2] == (64, 8)
                @test size(read(f["GaAs_221/eigenvalues"]))[1:2] == (32, 8)
            end
            h5open("unfold.h5") do f
                @test sort(keys(f)) == ["GaAs", "GaAs_221"]
                for (name, cells) in (("GaAs", 8), ("GaAs_221", 4))
                    g = f[name]
                    @test read(g["kpoints"]) == ks_path
                    @test read(attributes(g)["cells"]) == cells && read(attributes(g)["structures"]) == 2
                    @test size(read(g["spectral_function"])) == (1000, 8)
                    @test haskey(g, "effective_bands") && haskey(g, "1/Ws") && haskey(g, "2/Ws")
                    @test read(g["band_resolved/primitive_bands"]) ≈ Es_path atol=1e-10
                end
                # Ideal supercell: the bands of the primitive cell
                @test maximum(abs, read(f["GaAs_221/effective_bands/energies"]) .- Es_path) < 2 * 0.05
                @test all(isapprox.(read(f["GaAs_221/band_resolved/weight"]), 1, atol=0.01))
            end
        end
    end
end
