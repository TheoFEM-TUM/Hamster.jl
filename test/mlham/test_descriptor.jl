@testset "greedy farthest-point sampling" begin
    ds = rand(3, 100)
    cluster_indices = 1:5:100
    num_to_take = 5

    selected = Hamster.farthest_point_sampling(ds, cluster_indices, num_to_take)
    @test length(unique(selected)) == num_to_take
    @test all([i ∈ cluster_indices for i in selected])
end

@testset "GaAs descriptors" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    #set_value!(conf, "sp_mode", true)
    #set_value!(conf, "sp_tol", 1e-5)
    set_value!(conf, "verbosity", 0)

    strc = Structure(conf)
    basis = Basis(strc, conf)
    model = TBModel(strc, basis, conf)

    #Test 1: test environmental descriptor
    env = Hamster.get_environmental_descriptor(model.hs, model.params, strc, basis, conf)

    @test env isa Vector{Float64}
    @test length(env) == length(basis)

    @test std(env[1:4]) < 1e-10
    @test std(env[5:8]) < 1e-10

    # Test 2: test orbswap
    # Different elements: should swap if element_to_number(itype) > element_to_number(jtype)
    @test Hamster.decide_orbswap("Pb", "Ga", 0, 0, 0, 0) == true   # Pb > Ga
    @test Hamster.decide_orbswap("Br", "Cs", 0, 0, 0, 0) == false  # Br < Cs

    # Same element, l_i > l_j: should swap
    @test Hamster.decide_orbswap("As", "As", 2, 0, 1, 0) == true   # d vs p
    @test Hamster.decide_orbswap("As", "As", 1, 0, 2, 0) == false

    # Same element, same l, m_i > m_j: should swap
    @test Hamster.decide_orbswap("Ga", "Ga", 1, 1, 1, 0) == true
    @test Hamster.decide_orbswap("Ga", "Ga", 1, 0, 1, 1) == false

    # Same element, same l and m: no swap
    @test Hamster.decide_orbswap("Cs", "Cs", 0, 0, 0, 0) == false

    # Different elements, same orbitals: test periodic table order
    @test Hamster.decide_orbswap("Pb", "Br", 1, 0, 1, 0) == true   # Pb > Br
    @test Hamster.decide_orbswap("As", "Pb", 1, 0, 1, 0) == false  # As < Pb

    # Edge case: same element, same l, m_i > m_j
    @test Hamster.decide_orbswap("Br", "Br", 2, 2, 2, 1) == true

    # Test 2: test angular descriptor
    # Test case 1: Identical atom types, no orbital swap
    itype = jtype = "As"
    ri = [0.0, 0.0, 0.0]
    rj = [1.0, 0.0, 0.0]
    iaxis = [0.0, 1.0, 0.0]
    jaxis = [0.0, 0.0, 1.0]
    orbswap = false

    φ, θs = Hamster.get_angular_descriptors(ri, rj, iaxis, jaxis)
    @test isapprox(φ, π/2, atol=1e-6)  # iaxis and jaxis are perpendicular
    @test θs == sort(θs)  # Must be sorted for same atom types

    itype, jtype = 1, 2
    orbswap = false
    φ, θs = Hamster.get_angular_descriptors(ri, rj, iaxis, jaxis)
    @test isapprox(φ, π/2, atol=1e-6)
    @test θs == [Hamster.calc_angle(iaxis, normalize(rj - ri)), Hamster.calc_angle(jaxis, normalize(ri - rj))]

    orbswap = true
    φ, θs = Hamster.get_angular_descriptors(ri, rj, iaxis, jaxis)
    @test isapprox(φ, π/2, atol=1e-6)
    @test θs == [Hamster.calc_angle(iaxis, normalize(rj - ri)), Hamster.calc_angle(jaxis, normalize(ri - rj))]

    rj = ri
    φ, θs = Hamster.get_angular_descriptors(ri, rj, iaxis, jaxis)
    @test isapprox(φ, π/2, atol=1e-6)
    @test θs == [Hamster.calc_angle(iaxis, normalize(iaxis)), Hamster.calc_angle(jaxis, normalize(jaxis))]

    iaxis = [1.0, 0.0, 0.0]
    jaxis = [1.0, 0.0, 0.0]  # Parallel axes
    φ, θs = Hamster.get_angular_descriptors(ri, rj, iaxis, jaxis)
    @test isapprox(φ, 0.0, atol=1e-6)  # Parallel axes should have angle 0

    # Orbitals: d orbitals have no single axis, φ = 0 and θ = acos(T) with T = √(4π/5) Y(n̂) along the bond
    # (dz2: T = (3cos²θ - 1)/2, i.e. 0 along z and 120° in the xy-plane); p orbitals: angle between axis and bond
    orb_dz2 = Hamster.Orbital(UInt8(31), Hamster.dz2(), SVector(0.0, 0.0, 1.0))
    orb_pz = Hamster.Orbital(UInt8(33), Hamster.pz(), SVector(0.0, 0.0, 1.0))
    orb_px = Hamster.Orbital(UInt8(33), Hamster.px(), SVector(1.0, 0.0, 0.0))
    φ, θs = Hamster.get_angular_descriptors(SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 2.0), orb_dz2, orb_pz)
    @test φ == 0 && isapprox(θs[1], 0, atol=1e-6) && isapprox(θs[2], π, atol=1e-6)
    φ, θs = Hamster.get_angular_descriptors(SVector(0.0, 0.0, 0.0), SVector(2.0, 0.0, 0.0), orb_dz2, orb_px)
    @test φ == 0 && isapprox(θs[1], 2π/3, atol=1e-4) && isapprox(θs[2], π, atol=1e-6)
    φ, θs = Hamster.get_angular_descriptors(SVector(0.0, 0.0, 0.0), SVector(2.0, 0.0, 0.0), orb_pz, orb_px)
    @test isapprox(φ, π/2, atol=1e-6) && isapprox(θs, [π/2, π], atol=1e-6)
    # The same site: the angle of the axis with itself
    @test Hamster.get_angular_descriptors(SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0), orb_dz2, orb_pz)[2] == [0.0, 0.0]

    # Test 3: test complete descriptor set
    descriptors = Hamster.get_tb_descriptor(model.hs, model.params, strc, basis, conf)
    @test descriptors isa Vector{SparseMatrixCSC{SVector{ND, Float64}, Int64}}
    # overlap_scale = 0 (default): no overlap type; overlap_scale scales the overlap ID, the other entries are unchanged
    @test all(iszero(d[1]) for D in descriptors for d in nonzeros(D))
    # Hybrid orbitals (sp3dr2 here) have no overlap type: only overlap_scale = 0
    @test_throws r"only defined for s, p and d orbitals" Hamster.get_tb_descriptor(model.hs, model.params, strc, basis, conf, overlap_scale=1.0)
    @test Hamster.overlap_type(basis.orbitals[1][1], basis.orbitals[2][1], false) == 0

    # Test 4: test descriptor sampler (sample_strat = cluster, as main)
    X = rand(3, 1000)
    num_cluster = 10; num_points = 100
    Xout = Hamster.sample_structure_descriptors(X, Ncluster=num_cluster, Npoints=num_points)
    @test length(Xout) == num_points
    @test length(Xout[1]) == 3
    @test_throws ErrorException Hamster.sample_structure_descriptors(X, Ncluster=num_cluster, Npoints=num_points, ml_sampling="grid")
    # The descriptors of the structures as columns (main's reshape)
    @test size(Hamster.reshape_structure_descriptors([descriptors])) == (ND, sum(nnz, descriptors))

    # Sampler of one descriptor key (sample_strat = split): the descriptors (ND dimensions) with the weight of every
    # descriptor in the last row
    X = vcat(rand(ND, 1000), ones(1, 1000))
    Xout = Hamster.sample_key_descriptors(X, Ncluster=num_cluster, Npoints=num_points)
    @test length(Xout) == num_points
    @test length(Xout[1]) == ND
    # The sampling is deterministic and leaves the random numbers of the caller unchanged (seed tag)
    Hamster.Random.seed!(7); r_ref = rand(3)
    Hamster.Random.seed!(7); Xout_2 = Hamster.sample_key_descriptors(X, Ncluster=num_cluster, Npoints=num_points)
    @test rand(3) == r_ref
    @test Xout_2 == Xout

    # Test 5: test orthogonality
    # Different atoms → always false
    @test !Hamster.decide_orthogonal(1.0, 1, 2, 0, 0, apply_orthogonality=true)
    @test !Hamster.decide_orthogonal(5.0, 1, 1, 0, 0, apply_orthogonality=true)

    # Same atom, same orbital → false
    @test !Hamster.decide_orthogonal(0.0, 1, 1, 0, 0, apply_orthogonality=true)
    @test !Hamster.decide_orthogonal(0.0, 3, 3, 1, 1, apply_orthogonality=true)

    # Same atom, different orbitals, pure orbitals → true
    @test Hamster.decide_orthogonal(0.0, 1, 2, 0, 0, apply_orthogonality=true)
    @test Hamster.decide_orthogonal(0.0, 5, 6, 1, 2, apply_orthogonality=true)

    # Same atom, hybrid orbital involved → false
    @test !Hamster.decide_orthogonal(0.0, 1, 2, -1, 0, apply_orthogonality=true)
    @test !Hamster.decide_orthogonal(0.0, 1, 2, 0, -1, apply_orthogonality=true)
    @test !Hamster.decide_orthogonal(0.0, 1, 2, -1, -1, apply_orthogonality=true)

    # Orthogonality not enforced → false in all cases
    @test !Hamster.decide_orthogonal(0.0, 1, 2, 0, 0, apply_orthogonality=false)
    @test !Hamster.decide_orthogonal(0.0, 1, 1, 0, 0, apply_orthogonality=false)
    @test !Hamster.decide_orthogonal(1.0, 1, 2, 0, 0, apply_orthogonality=false)
end

@testset "CsPbBr3 descriptors (Orbital ordering)" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    #set_value!(conf, "init_params", "ML", joinpath(path, "ml_params.dat"))
    set_value!(conf, "init_params", "ML", "zeros")
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "overlap_scale", "ML", 1.0)        # with the overlap IDs (on-site IDs tested below)

    strc_1 = Structure(conf); basis_1 = Basis(strc_1, conf); model_1 = TBModel(strc_1, basis_1, conf)
    descriptors_1 = Hamster.get_tb_descriptor(model_1.hs, model_1.params, strc_1, basis_1, conf)

    # The overlap IDs of ML_features_GPU: pairs of s, p and d orbitals 1-6, on-site pairs 8-13 (keys of its fits)
    @test length(Hamster.orbital_pairs) == 6
    @test [Hamster.orbital_pairs_to_id[p] for p in [("d", "d"), ("d", "p"), ("p", "p"), ("d", "s"), ("p", "s"), ("s", "s")]] == 1:6
    ids = Set(d[1] for D in descriptors_1 for d in nonzeros(D))
    @test ids ⊆ Set(Float64.([1:6; 8:13])) && 6.0 ∈ ids && 13.0 ∈ ids && 3.0 ∈ ids && 10.0 ∈ ids   # s-s, p-p on- and off-site
    # overlap_scale scales the overlap ID, the other entries are unchanged
    scaled = Hamster.get_tb_descriptor(model_1.hs, model_1.params, strc_1, basis_1, conf, overlap_scale=2.0)
    @test all(isapprox(z[1], 2 * y[1]) && y[2:end] == z[2:end] for (E, F) in zip(descriptors_1, scaled)
              for (y, z) in zip(nonzeros(E), nonzeros(F)))

    set_value!(conf, "orbitals", "Pb", "s py px pz"); set_value!(conf, "orbitals", "Br", "py px pz")
    strc_2 = Structure(conf); basis_2 = Basis(strc_2, conf); model_2 = TBModel(strc_2, basis_2, conf)
    descriptors_2 = Hamster.get_tb_descriptor(model_2.hs, model_2.params, strc_2, basis_2, conf)

    orbs_1 = ["Pb_s", "Pb_px", "Pb_py", "Pb_pz", "Cs_s", "Br-1_px", "Br-1_py", "Br-1_pz", "Br-2_px", "Br-2_py", "Br-2_pz", "Br-3_px", "Br-3_py", "Br-3_pz"]
    orbs_2 = ["Pb_s", "Pb_py", "Pb_px", "Pb_pz", "Cs_s", "Br-1_py", "Br-1_px", "Br-1_pz", "Br-2_py", "Br-2_px", "Br-2_pz", "Br-3_py", "Br-3_px", "Br-3_pz"]
    correct_permutation = Bool[]
    for R in eachindex(descriptors_1), i in axes(descriptors_1[R], 1), j in axes(descriptors_1[R], 2)
        i_2 = findfirst(orb -> orb == orbs_1[i], orbs_2)
        j_2 = findfirst(orb -> orb == orbs_1[j], orbs_2)
        err = sum(abs.(descriptors_1[R][i, j] .- descriptors_2[R][i_2, j_2]))
        push!(correct_permutation, err < 1e-5)
        if err > 1e-5
            println("--- $(orbs_1[i]), $(orbs_1[j]) ---")
            @show descriptors_1[R][i, j]
            @show descriptors_2[R][i_2, j_2]
        end
    end
    @test all(correct_permutation)

    # The on-site overlap IDs are only used in the home cell: hoppings to a periodic image of the same atom (a = 5.81 Å
    # < rcut) are neighbor hoppings, as between different atoms in a supercell
    R0 = Hamster.findR0(strc_1.Rs)
    onsite(d) = d[1] > length(Hamster.orbital_pairs)
    images = [d for R in eachindex(descriptors_1) if R ≠ R0 for (i, j, d) in zip(findnz(descriptors_1[R])...)
              if Hamster.get_index_to_ion_orb_map(size(basis_1))[i][1] == Hamster.get_index_to_ion_orb_map(size(basis_1))[j][1]]
    @test !isempty(images) && !any(onsite, images)
    @test all(onsite, [descriptors_1[R0][i, i] for i in axes(descriptors_1[R0], 1)])
end

@testset "Descriptor with apply_distortion and apply_distance_distortion" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "verbosity", 0)

    # Same reference positions, ion 1 displaced: actual position = pos - dist
    strc_0 = Structure(conf)
    rs = reduce(hcat, [ion.pos for ion in strc_0.ions]); types = [ion.type for ion in strc_0.ions]
    δ = zeros(3, length(types)); δ[:, 1] = [0.10, -0.05, 0.08]
    strc_d = Structure(strc_0.Rs, rs, δ, types, strc_0.lattice, conf)
    # The positions are tested without the scaling of main (apply_distortion_scaling = false), the scaling below
    function descriptor(strc; apply_distortion_scaling=false, kwargs...)
        basis = Basis(strc, conf); model = TBModel(strc, basis, conf)
        return Hamster.get_tb_descriptor(model.hs, model.params, strc, basis, conf; apply_distortion_scaling=apply_distortion_scaling, kwargs...)
    end
    same_pattern(A, B) = all(findnz(A[R])[1:2] == findnz(B[R])[1:2] for R in eachindex(A))
    # Descriptor entries: 1 overlap ID, 2-3 atomic numbers, 4 distance, 5 angle between the orbital axes, 6-7 angles of
    # the orbitals to the bond, 8-9 environment

    # Without distortion, the tags do not change the descriptor (no rescaling)
    off = descriptor(strc_0)
    @test descriptor(strc_0, apply_distortion=true) == off
    @test descriptor(strc_0, apply_distance_distortion=true) == off

    # Without the tags, distances and angles are those of the reference positions
    off_d = descriptor(strc_d)
    @test same_pattern(off, off_d)
    @test all(x[1:7] == y[1:7] for R in eachindex(off) for (x, y) in zip(nonzeros(off[R]), nonzeros(off_d[R])))

    # With apply_distortion, distance and angles to the bond are those of the displaced positions
    on_d = descriptor(strc_d, apply_distortion=true)
    R0 = Hamster.findR0(strc_d.Rs); n1 = length(Basis(strc_d, conf).orbitals[1])
    r_actual = norm((strc_d.ions[1].pos - strc_d.ions[1].dist) - strc_d.ions[2].pos)
    ij = [(i, j) for i in 1:n1 for j in n1+1:2n1]
    @test all(on_d[R0][i, j][4] ≈ r_actual for (i, j) in ij)
    @test all(on_d[R0][i, j][5] ≈ off[R0][i, j][5] for (i, j) in ij)       # angle between the orbital axes: independent of the positions
    @test all(on_d[R0][i, j][6:7] != off[R0][i, j][6:7] for (i, j) in ij)  # angles to the bond: change with the displacement

    # With apply_distance_distortion, the distance is that of the displaced positions, the angles those of the reference
    dist_d = descriptor(strc_d, apply_distance_distortion=true)
    @test all(dist_d[R0][i, j][4] ≈ r_actual for (i, j) in ij)
    @test all(dist_d[R0][i, j][5:7] == off[R0][i, j][5:7] for (i, j) in ij)

    # Scaling of main (apply_distortion_scaling, default): with a distortion tag, distance / rcut · strc_scale and
    # angles / 2π · strc_scale; the environment always with env_scale. Without the tags only the environment is scaled.
    rcut = Hamster.get_ml_rcut(conf)
    @test Hamster.get_ml_apply_distortion_scaling(conf)
    entry_pairs(A, B) = [(x, y) for R in eachindex(A) for (x, y) in zip(nonzeros(A[R]), nonzeros(B[R]))]
    for kw in ((apply_distortion=true,), (apply_distance_distortion=true,))
        raw = descriptor(strc_d; kw...)
        scaled = descriptor(strc_d; apply_distortion_scaling=true, strc_scale=0.5, env_scale=0.3, kw...)
        @test same_pattern(raw, scaled)
        @test all(y[1:3] == x[1:3] for (x, y) in entry_pairs(raw, scaled))
        @test all(y[4] ≈ x[4] / rcut * 0.5 for (x, y) in entry_pairs(raw, scaled))
        @test all(y[5:7] ≈ x[5:7] ./ 2π .* 0.5 for (x, y) in entry_pairs(raw, scaled))
        @test all(y[8:9] ≈ x[8:9] .* 0.3 for (x, y) in entry_pairs(raw, scaled))
    end
    scaled_off = descriptor(strc_d; apply_distortion_scaling=true, strc_scale=0.5, env_scale=0.3)
    @test all(y[1:7] == x[1:7] && y[8:9] ≈ x[8:9] .* 0.3 for (x, y) in entry_pairs(off_d, scaled_off))
    # strc_scale and env_scale weight the clustering only without the scaling in the descriptor
    c = deepcopy(conf)
    set_value!(c, "strc_scale", "ML", 0.5); set_value!(c, "env_scale", "ML", 0.3); set_value!(c, "R_scale", "ML", 0.2)
    @test Hamster.get_dim_weights(c) == [0.0, 1.0, 1.0, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0]
    set_value!(c, "apply_distortion_scaling", "ML", false)
    @test Hamster.get_dim_weights(c) == [0.0, 1.0, 1.0, 0.2, 0.5, 0.5, 0.5, 0.3, 0.3]
end

@testset "Data points per descriptor key (sample_strat = split)" begin
    conf = get_empty_config()
    set_value!(conf, "verbosity", 0)
    quiet(f) = Logging.with_logger(f, NullLogger())
    # Deterministic, irregular data in [0, 1)
    pseudo(d, n; s=1) = [mod(sin(12.9898 * (i + 17s) + 78.233 * j) * 43758.5453, 1.0) for i in 1:d, j in 1:n]

    # Weight N_strc^weight_factor of every descriptor (N_strc descriptors in its structure), normalized to mean 1
    @test Hamster.get_descriptor_weights([2, 1, 1], -1.0) ≈ [2, 2, 4, 4] ./ 3
    @test Hamster.get_descriptor_weights([2, 1], 0.0) == ones(3)

    # Descriptors of two structures (2 and 1 matrix elements) as columns, their weights in the last row
    d(x) = SVector{ND}(fill(Float64(x), ND))
    descriptors = [[sparse([1, 2], [1, 2], [d(1), d(2)], 2, 2)], [sparse([1], [2], [d(3)], 2, 2)]]
    counts = zeros(Int, 2)
    X = Hamster.reshape_structure_descriptors(descriptors, counts, -1.0)
    @test eltype(X) == Float32 && size(X) == (ND + 1, 3)
    @test counts == [2, 1]
    @test X[1:ND, :] == repeat(Float32[1 2 3], ND)
    @test X[ND + 1, :] ≈ [0.75, 0.75, 1.5]

    # Water filling: proportional to the weights within the caps, floors first
    @test Hamster.water_fill_capped(10, [1.0, 1.0], [3.0, Inf]) ≈ [3, 7]
    @test Hamster.water_fill_capped(6, [2.0, 1.0], [Inf, Inf]) ≈ [4, 2]
    @test Hamster.water_fill(10, [1.0, 1.0], [Inf, Inf], [2.0, 2.0]) ≈ [5, 5]
    @test Hamster.water_fill(10, [1.0, 3.0], [4.0, Inf], [3.0, 0.0]) ≈ [4, 6]
    @test (@test_logs (:warn, r"insufficient") Hamster.water_fill(3, [1.0, 1.0], [5.0, 5.0], [2.0, 2.0])) == [2, 2]
    @test_throws AssertionError Hamster.water_fill(3, [1.0], [1.0], [2.0])

    # Descriptor matrices per key: overlap type 0 (overlap_scale = 0), Cs-Br and Pb-Br; overlap type 1 for Pb-Br
    cols = [[0, 55, 35], [0, 55, 35], [0, 82, 35], [1, 82, 35], [1, 82, 35], [1, 82, 35]]
    Xk = Float32.(reduce(hcat, [vcat(c, pseudo(6, 1, s=n)[:, 1], 1.0) for (n, c) in enumerate(cols)]))
    set_value!(conf, "key_dims", "ML", "1 2 3")                  # keys per overlap type and element pair (default: none)
    sub = Hamster.build_submatrices(Xk, conf)
    @test Set(keys(sub)) == Set([(0, 55, 35), (0, 82, 35), (1, 82, 35)])
    @test size(sub[(0, 55, 35)]) == (10, 2) && size(sub[(1, 82, 35)]) == (10, 3)
    @test sub[(1, 82, 35)] == Xk[:, 4:6] && sub[(0, 55, 35)] == Xk[:, 1:2]   # in the order of the descriptors
    @test collect(keys(Hamster.build_submatrices(Xk, conf, key_dims=Int[]))) == [(0,)]

    # Clusters and data points per key: Npoints / Ncluster data points per cluster, at least nc_min clusters per key
    np_nc = quiet(() -> Hamster.calc_npoint_ncluster(sub, 12, 3, conf))
    @test Set(keys(np_nc)) == Set(keys(sub))
    @test all(Np == 4Nc && Nc ≥ 1 for (Np, Nc) in values(np_nc))
    set_value!(conf, "nc_min", "ML", 2); set_value!(conf, "nc_max", "ML", 2); set_value!(conf, "n_ratio", "ML", 3)
    @test all(==((6, 2)), values(quiet(() -> Hamster.calc_npoint_ncluster(sub, 12, 3, conf))))
    # Without keys: all descriptors in one key with all data points and clusters
    set_value!(conf, "key_dims", "ML", 0)
    @test quiet(() -> Hamster.calc_npoint_ncluster(Hamster.build_submatrices(Xk, conf), 5, 2, conf)) == Dict((0,) => (5, 2))
    # Keys of other descriptor dimensions (Z₁, Z₂)
    set_value!(conf, "key_dims", "ML", "2 3")
    @test Set(keys(quiet(() -> Hamster.calc_npoint_ncluster(Hamster.build_submatrices(Xk, conf), 4, 2, conf)))) == Set([(55, 35), (82, 35)])
    set_value!(conf, "key_dims", "ML", 2)
    @test Hamster.get_ml_key_dims(conf) == [2]

    # Sampling of one key: all k-means variants, standardized descriptors, farthest-point sampling
    Xw = vcat(pseudo(ND, 200), ones(1, 200))
    columns = Set(SVector{ND}(c) for c in eachcol(Xw[1:ND, :]))
    for kernel_strat in ["Sampling", "Lloyd", "Elkan", "Hamerly", "Coreset"], ml_sampling in ["random", "farthest"]
        points = Hamster.sample_key_descriptors(Xw, Ncluster=5, Npoints=20, kernel_strat=kernel_strat, ml_sampling=ml_sampling,
                                                dim_weights=fill(0.5, ND))
        @test 0 < length(points) ≤ 20 && allunique(points) && all(in(columns), points)
    end
    @test 0 < length(Hamster.sample_key_descriptors(Xw, Ncluster=5, Npoints=20, sample_norm=true)) ≤ 20
    @test_throws ErrorException Hamster.sample_key_descriptors(Xw, Ncluster=5, Npoints=20, kernel_strat="Spectral")
    # More data points than descriptors: all finite descriptors
    column_7 = SVector{ND}(Xw[1:ND, 7])
    Xw[1, 7] = NaN
    @test Set(Hamster.sample_key_descriptors(Xw, Ncluster=5, Npoints=500)) == setdiff(columns, Set([column_7]))

    # Standardization of the descriptors; dimensions without spread are only centered
    Y = [sin(3i + 7j) for i in 1:3, j in 1:50]
    Y[2, :] .= 4.0
    μ, σ = Hamster.compute_norm_params(Y)
    Ynorm = Hamster.norm_apply(Y, μ, σ)
    @test σ[2] == 1 && all(iszero, Ynorm[2, :])
    @test all(abs.(mean(Ynorm, dims=2)) .< 1e-12) && std(Ynorm[1, :]) ≈ 1 && std(Ynorm[3, :]) ≈ 1
    # Cluster members in ascending order
    @test Hamster.cluster_members([2, 1, 2, 3, 2], 4) == [[2], [1, 3, 5], [4], Int[]]
    # Farthest-point sampling: distinct points of the cluster, the farthest point second
    line = reshape(Float64[0, 1, 2, 10, 11], 1, 5)
    fps = Hamster.farthest_point_sampling(line, [1, 2, 3, 4, 5], 5)
    @test sort(fps) == 1:5 && allunique(fps)
    @test length(Hamster.farthest_point_sampling(line, [1, 2, 3, 4, 5], 9)) == 5
    @test Hamster.farthest_point_sampling(line, Int[], 3) == Int[]
end
