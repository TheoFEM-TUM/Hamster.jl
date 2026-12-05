using Hamster: atom_weights, participation_ratio, band_edges, states_near, keep_near_midgap, diagonalize_tracked,
    analyze_localization

@testset "Atom weights and participation ratio" begin
    atoms = [1, 1, 2, 2]
    w = atom_weights([1.0, 0, 0, 0], atoms)
    @test w == [1.0, 0.0]
    @test participation_ratio(w) == 1.0
    @test participation_ratio(atom_weights([1 / sqrt(2), 0, 1 / sqrt(2), 0], atoms)) ≈ 2.0
    @test participation_ratio(atom_weights([1 / sqrt(2), 1 / sqrt(2), 0, 0], atoms)) == 1.0   # two orbitals, one atom
    atoms_soc = [1, 1, 2, 2, 3, 3, 4, 4]
    @test participation_ratio(atom_weights(fill(1 / sqrt(8), 8), atoms_soc)) ≈ 4.0
    @test participation_ratio(atom_weights([1.0, 0, 0, 0, 0, 0, 0, 0], atoms_soc)) == 1.0
    @test isnan(participation_ratio([0.0, 0.0]))
end

@testset "Band edges and state selection" begin
    E = [1.0, 2.0, 3.0, 4.0]
    v, c, straddled = band_edges(E, 2.5)
    @test straddled && v == 2.0 && c == 3.0
    for target in (0.5, 10.0)
        v, c, straddled = band_edges(E, target)
        @test !straddled && isnan(v) && isnan(c)
    end
    @test states_near(E, 2.6, 2) == [2, 3]
    @test states_near(E, 100.0, 2) == [3, 4]
end

@testset "Mid-gap tracking diagonalization" begin
    # with neig = 2 both states closest to the target lie below it; with 4 states the spectrum straddles it
    H = sparse(Diagonal([0.0, 0.1, 5.0, 5.1, 9.0, 9.1]))
    Es, vs = diagonalize_tracked([H], 2, 0.15, "shift-invert")
    @test size(Es, 1) == 4 && size(vs, 2) == 4
    v, c, straddled = band_edges(Es[:, 1], 0.15)
    @test straddled && v ≈ 0.1 && c ≈ 5.0
    E2, V2 = keep_near_midgap(Es, vs, 0.15, 2)
    @test size(E2) == (2, 1) && size(V2) == (size(vs, 1), 2, 1)
    @test E2[:, 1] ≈ [0.1, 5.0]
    @test V2 ≈ vs[:, [2, 3], :]
    @test_throws ErrorException diagonalize_tracked([sparse(Diagonal(collect(0.0:0.1:10.0)))], 2, -5.0, "shift-invert")
end

@testset "Localization analysis of model systems" begin
    # H = [0 t; t 0], one orbital on each of two atoms: both states spread evenly (PR = 2)
    E, V = eigen(Hermitian([0.0 -1.0; -1.0 0.0]))
    res = analyze_localization(reshape(E, 2, 1), reshape(V, 2, 2, 1), [1, 2], ["A", "B"], 8.0, 0.5, neig=2)
    @test res.energies[:, 1] ≈ E
    @test res.participation_ratio[:, 1] ≈ [2.0, 2.0]
    @test res.localization_length[:, 1] ≈ fill((2 * 8.0 / 2)^(1 / 3), 2)
    @test res.species == ["A", "B"] && res.species_counts == [1, 1]
    @test res.species_weight[:, :, 1] ≈ [0.5 0.5; 0.5 0.5]
    @test res.species_pr[:, :, 1] ≈ [1.0 1.0; 1.0 1.0]
    @test res.vbm[1] ≈ -1.0 && res.cbm[1] ≈ 1.0 && res.gap[1] ≈ 2.0 && res.midgap[1] ≈ 0.0
    @test res.pr_vbm[1] ≈ 2.0 && res.pr_cbm[1] ≈ 2.0
    @test res.natoms == 2 && res.volume == 8.0
    # states localized on single atoms; a target above all states gives NaN edges
    U = reshape(Matrix{ComplexF64}(I, 2, 2), 2, 2, 1)
    res = analyze_localization(reshape([1.0, 5.0], 2, 1), U, [1, 2], ["A", "B"], 8.0, 3.0, neig=2)
    @test res.participation_ratio[:, 1] ≈ [1.0, 1.0]
    @test res.species_weight[:, :, 1] ≈ [1.0 0.0; 0.0 1.0]
    res = analyze_localization(reshape([1.0, 5.0], 2, 1), U, [1, 2], ["A", "B"], 8.0, 10.0, neig=2)
    @test isnan(res.gap[1]) && isnan(res.pr_vbm[1]) && isnan(res.midgap[1])
    # species PR: a state spread over both Br atoms has PR_Br = 2 and no weight on Pb (PR_Pb = NaN), one on a single
    # Br atom has PR_Br = 1
    U = reshape(ComplexF64[0 0; 0 0; 1/sqrt(2) 1; 1/sqrt(2) 0], 4, 2, 1)
    res = analyze_localization(reshape([1.0, 2.0], 2, 1), U, [1, 2, 3, 4], ["Pb", "Pb", "Br", "Br"], 8.0, 0.0, neig=2)
    @test res.species == ["Br", "Pb"] && res.species_counts == [2, 2]
    @test res.species_weight[:, :, 1] ≈ [1.0 1.0; 0.0 0.0]
    @test res.species_pr[1, :, 1] ≈ [2.0, 1.0]
    @test all(isnan, res.species_pr[2, :, 1])
end
