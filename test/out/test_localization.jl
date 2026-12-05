using Hamster: atom_weights, participation_ratio, species_index, species_weights, species_participation_ratio,
    localization_length, band_edges, states_near, retry_states, keep_near_midgap, diagonalize_tracked, analyze_localization

@testset "Atom weights and participation ratio" begin
    atoms = [1, 1, 2, 2]
    # a state on one atom gives PR = 1
    w = atom_weights([1.0, 0, 0, 0], atoms)
    @test w == [1.0, 0.0]
    @test participation_ratio(w) == 1.0
    # a state spread evenly over N atoms gives PR = N
    w = atom_weights([1 / sqrt(2), 0, 1 / sqrt(2), 0], atoms)
    @test participation_ratio(w) ≈ 2.0
    # with SOC (two spinor orbitals per atom), the same numbers
    atoms_soc = [1, 1, 2, 2, 3, 3, 4, 4]
    w = atom_weights(fill(1 / sqrt(8), 8), atoms_soc)
    @test participation_ratio(w) ≈ 4.0
    w = atom_weights([1.0, 0, 0, 0, 0, 0, 0, 0], atoms_soc)
    @test participation_ratio(w) == 1.0
    # a state on one orbital of a two-orbital atom: PR = 1 as well (weight on one atom)
    @test participation_ratio(atom_weights([1 / sqrt(2), 1 / sqrt(2), 0, 0], atoms)) == 1.0
end

@testset "Species weights and species participation ratio" begin
    elements = ["Pb", "Pb", "Br", "Br"]
    species = sort(unique(elements))                       # ["Br", "Pb"]
    atom_species = species_index(elements, species)
    atoms = [1, 2, 3, 4]
    # weights sum to the total weight (1 for a normalized state)
    U = fill(0.5, 4)
    w = atom_weights(U, atoms)
    W = species_weights(w, atom_species, 2)
    @test sum(W) ≈ 1.0
    @test W[findfirst(==("Br"), species)] ≈ 0.5
    @test W[findfirst(==("Pb"), species)] ≈ 0.5
    # PR within the species that carries the state: spread over both Br atoms -> PR_Br = 2, no weight on Pb -> NaN
    U = [0, 0, 1 / sqrt(2), 1 / sqrt(2)]
    w = atom_weights(U, atoms)
    @test species_participation_ratio(w, atom_species, findfirst(==("Br"), species)) ≈ 2.0
    @test species_participation_ratio(w, atom_species, findfirst(==("Pb"), species)) |> isnan
    # on a single Br atom -> PR_Br = 1
    w = atom_weights([0, 0, 1.0, 0], atoms)
    @test species_participation_ratio(w, atom_species, findfirst(==("Br"), species)) == 1.0
end

@testset "Localization length" begin
    # PR atoms in a cell of volume V with N atoms: edge of the cube holding PR atoms
    @test localization_length(4.0, 64.0, 4) ≈ 4.0
    @test localization_length(1.0, 8.0, 2) ≈ (8.0 / 2)^(1 / 3)
    @test localization_length(8.0, 64.0, 8) ≈ 4.0
end

@testset "Band edges, state selection and retry decision" begin
    E = [1.0, 2.0, 3.0, 4.0]
    v, c, straddled = band_edges(E, 2.5)
    @test straddled && v == 2.0 && c == 3.0
    v, c, straddled = band_edges(E, 0.5)
    @test !straddled && isnan(v) && isnan(c)
    v, c, straddled = band_edges(E, 10.0)
    @test !straddled && isnan(v) && isnan(c)
    @test states_near(E, 2.6, 2) == [2, 3]          # the two states closest to 2.6, sorted by energy
    @test states_near(E, 100.0, 2) == [3, 4]
    Es = [1.0 2.0; 4.0 5.0]                          # (2 states, 2 k-points)
    @test retry_states(Es, 3.0, 2) == 0              # both k-points straddle
    @test retry_states(Es, 0.5, 2) == 4              # all states above the target -> double
    @test retry_states(Es, 6.0, 2) == 4              # all states below the target -> double
    @test retry_states([1.0 5.0; 1.1 5.1], 3.0, 2) == 4   # one k-point does not straddle -> double
end

@testset "Mid-gap tracking diagonalization" begin
    # two clusters of states; with neig = 2 the closest states to the target all lie below it, with 4 states the
    # spectrum straddles the target
    H = sparse(Diagonal([0.0, 0.1, 5.0, 5.1, 9.0, 9.1]))
    Es, vs = diagonalize_tracked([H], 2, 0.15, "shift-invert")
    @test size(Es, 1) == 4                           # retried with 4 states
    @test size(vs, 2) == 4
    v, c, straddled = band_edges(Es[:, 1], 0.15)
    @test straddled && v ≈ 0.1 && c ≈ 5.0
    E2, V2 = keep_near_midgap(Es, vs, 0.15, 2)
    @test size(E2, 1) == 2
    @test E2[:, 1] ≈ [0.1, 5.0]                      # the 2 states closest to the new mid-gap 2.55
    @test V2 ≈ vs[:, [2, 3], :]
    # a target outside the spectrum retries up to 16x neig and then errors
    H2 = sparse(Diagonal(collect(0.0:0.1:10.0)))
    @test_throws ErrorException diagonalize_tracked([H2], 2, -5.0, "shift-invert")
end

@testset "Localization analysis of a two-site model" begin
    # H = [0 t; t 0] with one orbital on each of two atoms: both states spread evenly over the two atoms (PR = 2)
    t = -1.0
    E, V = eigen(Hermitian([0.0 t; t 0.0]))
    Es = reshape(E, 2, 1)
    vs = reshape(V, 2, 2, 1)
    res = analyze_localization(Es, vs, [1, 2], ["A", "B"], 8.0, 0.5, neig=2)
    @test res.energies[:, 1] ≈ E
    @test res.participation_ratio[:, 1] ≈ [2.0, 2.0]
    @test res.localization_length[:, 1] ≈ [(2 * 8.0 / 2)^(1 / 3), (2 * 8.0 / 2)^(1 / 3)]
    @test res.species == ["A", "B"]
    @test res.species_counts == [1, 1]
    @test res.species_weight[:, :, 1] ≈ [0.5 0.5; 0.5 0.5]
    @test res.species_pr[:, :, 1] ≈ [1.0 1.0; 1.0 1.0]    # one atom per element here: PR within the element = 1
    @test res.vbm[1] ≈ -1.0 && res.cbm[1] ≈ 1.0 && res.gap[1] ≈ 2.0 && res.midgap[1] ≈ 0.0
    @test res.pr_vbm[1] ≈ 2.0 && res.pr_cbm[1] ≈ 2.0
    @test res.natoms == 2 && res.volume == 8.0
    # a state localized on one atom: H diagonal
    E, V = eigen(Hermitian(Diagonal([1.0, 5.0])))
    res = analyze_localization(reshape(E, 2, 1), reshape(Matrix{ComplexF64}(I, 2, 2), 2, 2, 1), [1, 2], ["A", "B"], 8.0, 3.0, neig=2)
    @test res.participation_ratio[:, 1] ≈ [1.0, 1.0]
    @test res.species_weight[:, :, 1] ≈ [1.0 0.0; 0.0 1.0]
    # no straddle: target above all states -> NaN edges
    res = analyze_localization(reshape(E, 2, 1), reshape(Matrix{ComplexF64}(I, 2, 2), 2, 2, 1), [1, 2], ["A", "B"], 8.0, 10.0, neig=2)
    @test isnan(res.gap[1]) && isnan(res.pr_vbm[1])
end
