function brute_force_periodic_coulomb(
    pos,
    q,
    box;
    nimg::Int=3
)
    N = length(pos)

    phi = zeros(Float64, N)
    E = 0.0
    @views for i in 1:N
        ri = pos[i]

        for j in 1:N
            rj = pos[j]
            qj = q[j]

            for nx in -nimg:nimg, ny in -nimg:nimg, nz in -nimg:nimg
                if i == j && nx == 0 && ny == 0 && nz == 0
                    continue
                end

                shift = box * [nx, ny, nz]
                dr = ri - (rj + shift)
                r = norm(dr)

                phi[i] += Hamster.ke * qj / r
            end
        end
    end

    E = 0.5 * sum(q .* phi)

    return (
        potentials = phi,
        energy = E,
        nimg = nimg,
    )
end

@testset "Ewald sum" begin
    conf = get_empty_config()
    set_value!(conf, "orbitals", "Cs", "s")
    set_value!(conf, "orbitals", "Pb", "s px py pz")
    set_value!(conf, "orbitals", "Br", "px py pz")
    set_value!(conf, "alpha", "Cs", 9)
    set_value!(conf, "alpha", "Pb", 13)
    set_value!(conf, "alpha", "Br", 13)
    set_value!(conf, "poscar", joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3"))
    set_value!(conf, "load_rllm", true)
    set_value!(conf, "rllm_file", joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"))
    set_value!(conf, "verbosity", 2)
    set_value!(conf, "rcut", 5.5)

    strc = Structure(conf)

    poscar = Hamster.read_poscar(Hamster.get_poscar(conf))
    rs_atom = Hamster.frac_to_cart(poscar.rs_atom, poscar.lattice)
    pos = Vector{Float64}[r for r in eachcol(rs_atom)]
    charges = Dict{String, Float64}("Pb"=>2, "Cs"=>1, "Br"=>-1)
    atom_types = Hamster.number_to_element.(poscar.atom_types)
    q = [charges[type] for type in atom_types]

    box = poscar.lattice
    ewald = Hamster.ewald_sum(pos, q, box, Rs=strc.Rs, point_grid=strc.point_grid, rcut=5.5)

    # Test 1: test Ewald energy vs reference implementation
    latvecs = [v for v in eachcol(box)]
    sys = Ewalder.System(; latvecs=latvecs, pos=pos)
    E = Ewalder.energy(sys; charges=q)
    @test isapprox(ewald.energy, E * Hamster.ke, rtol=1e-3)

    # Test 2: test Ewald energy and potential vs larger cut-off real-space only Ewald
    ewald2 = Hamster.ewald_sum(pos, q, box, rcut=20, include_long=false)
    @test isapprox(ewald.energy, ewald2.energy, rtol=1e-3)
    @test all(@. isapprox(ewald.potentials, ewald2.potentials, rtol=1e-3))

    # Test 3: test Ewald energy and potential vs brute force periodic coulomb
    ewald3 = brute_force_periodic_coulomb(pos, q, box; nimg=7)
    @test isapprox(ewald.energy, ewald3.energy, rtol=1e-3)
    @test all(@. isapprox(ewald.potentials, ewald3.potentials, rtol=1e-2))

    # Test 4: test Zahn/Wolf potentials
    zahn = Hamster.ewald_sum(pos, q, box, rcut=25, alpha=0.15, method="zahn")
    wolf = Hamster.ewald_sum(pos, q, box, rcut=25, alpha=0.15, method="wolf")

    @test isapprox(zahn.energy, wolf.energy, rtol=1e-3)
    @test all(@. isapprox(zahn.potentials, wolf.potentials, rtol=1e-2))

    # Test 5: real-space sum (translation vectors from the bounding-sphere estimate, threaded loop over grid cells)
    # versus a direct double sum over atoms and the translation vectors of the pair search
    for (method, rc, α) in [("ewald", 5.5, 0.0), ("wolf", 12.0, 0.2), ("zahn", 12.0, 0.2)]
        Rs_pairs = Hamster.get_translation_vectors(hcat(pos...), box; Rmax=Hamster.get_Rmax(box, rcut=rc), rcut=rc)
        Rs = Hamster.ewald_translation_vectors(pos, box, rc)
        @test all(R -> R in eachcol(Rs), eachcol(Rs_pairs))           # superset of the translations with neighbors

        res = Hamster.ewald_sum(pos, q, box, rcut=rc, method=method, alpha=α, include_long=false, subtract_self=false)
        kernel = Hamster.get_realspace_kernel(method)
        Ts = Hamster.frac_to_cart(Rs_pairs, box)
        φ_direct = zeros(length(pos))
        for i in eachindex(pos), j in eachindex(pos), R in axes(Ts, 2)
            r = norm(pos[i] - pos[j] - Ts[:, R])
            1e-14 < r < rc && (φ_direct[i] += q[j] * kernel(r, res.alpha, rc))
        end
        @test res.potentials ≈ Hamster.ke .* φ_direct atol=1e-10
    end
end

@testset "Ewald slab" begin
    # rock-salt slab (a = 4 Å, 6 layers, 40 Å vacuum) with dipoles in the upper layers, across the periodic boundary
    a, nl, dz, vac = 4.0, 6, 2.0, 40.0
    c = (nl - 1) * dz + vac
    box = [a 0 0; 0 a 0; 0 0 c]
    pos = Vector{Float64}[]; q = Float64[]
    for l in 0:nl-1
        shift = l ≥ 3 ? 0.15 * (l - 2) : 0.0
        for (x, y, s) in ((0.0, 0.0, 1.0), (a / 2, a / 2, -1.0))
            qa = isodd(l) ? -s : s
            z = mod(l * dz + (qa < 0 ? shift : 0.0) + c - 5.0, c)
            push!(pos, [x + (isodd(l) ? a / 2 : 0.0), y, z]); push!(q, qa)
        end
    end
    for rc in (12.0, 30.0)
        g = Hamster.ewald_sum(pos, q, box, rcut=rc, alpha=0.2, include_long=false, subtract_self=false).potentials
        b = zeros(length(q)); nimg = [ceil(Int, rc / norm(box[:, d])) + 1 for d in 1:3]
        for i in eachindex(pos), j in eachindex(pos), n1 in -nimg[1]:nimg[1], n2 in -nimg[2]:nimg[2], n3 in -nimg[3]:nimg[3]
            r = norm(pos[i] - pos[j] - box * [n1, n2, n3])
            1e-12 < r < rc && (b[i] += q[j] * Hamster.erfc(0.2 * r) / r)
        end
        @test g ≈ Hamster.ke .* b atol=1e-10
    end
    z, A, vacuum = Hamster.slab_heights(pos, box, 3)
    @test A ≈ a^2
    @test maximum(z) - minimum(z) < (nl - 1) * dz + 1 && vacuum > vac - 1
    @test minimum(z) ≈ 0 atol=1e-12

    # reference with a direct reciprocal sum (more accurate than the particle mesh)
    function direct_ewald(pos, q, box; α=0.35, rcut=14.0, kmax=4.0)
        φ = Hamster.ewald_sum(pos, q, box, rcut=rcut, alpha=α, include_long=false, subtract_self=true).potentials
        B = 2π * inv(box)'; V = abs(det(box))
        n = [ceil(Int, kmax / norm(B[:, d])) for d in 1:3]
        for i in -n[1]:n[1], j in -n[2]:n[2], l in -n[3]:n[3]
            (i, j, l) == (0, 0, 0) && continue
            k = B * [i, j, l]; k2 = dot(k, k); k2 > kmax^2 && continue
            ρ = sum(q[m] * cis(dot(k, pos[m])) for m in eachindex(q))
            for a in eachindex(pos)
                φ[a] += Hamster.ke * 4π / V * exp(-k2 / (4α^2)) / k2 * real(ρ * cis(-dot(k, pos[a])))
            end
        end
        return φ
    end
    ewald = direct_ewald(pos, q, box) .+ Hamster.slab_potentials(pos, q, box, 3; method="ewald", alpha=0.0)
    wolf = Hamster.ewald_sum(pos, q, box, rcut=30.0, alpha=0.2, method="wolf").potentials .+
           Hamster.slab_potentials(pos, q, box, 3; method="wolf", alpha=0.2)
    centered(φ) = (ψ = copy(φ); for s in (-1.0, 1.0); m = q .== s; ψ[m] .-= sum(φ[m]) / count(m); end; ψ)
    @test maximum(abs, centered(ewald) .- centered(wolf)) < 1e-4
    wolf0 = Hamster.ewald_sum(pos, q, box, rcut=30.0, alpha=0.2, method="wolf").potentials
    @test maximum(abs, centered(ewald) .- centered(wolf0)) > 0.1

    box2 = [5.0 0 0; 0 5.0 0; 0 0 100.0]
    pos2 = [[0.0, 0.0, 30.0], [2.5, 2.5, 30.5], [0.0, 0.0, 10.0], [0.0, 0.0, 50.0]]
    φ2 = Hamster.slab_potentials(pos2, [1.0, -1.0, 0.0, 0.0], box2, 3; method="wolf", alpha=0.5)
    @test φ2[4] - φ2[3] ≈ 4π * Hamster.ke * (-1.0 * 0.5) / 25.0 rtol=1e-10
    @test_throws ErrorException Hamster.slab_potentials(pos2, ones(4), box2, 4; method="wolf", alpha=0.5)

    @test length(Hamster.ewald_sum(pos2, [1.0, 0.0, 0.0, 0.0], box2, rcut=10.0, alpha=0.3, method="wolf").potentials) == 4
    @test_throws ErrorException Hamster.ewald_sum(pos2, [1.0, 0.0, 0.0, 0.0], box2, rcut=10.0)
end

@testset "Ewald charge compensation" begin
    function stack(σs, spacings; a=4.0, vac=40.0)
        z = cumsum([0.0; spacings]); c = z[end] + vac
        pos = [[0.0, 0.0, zi + 5.0] for zi in z]
        return pos, collect(Float64, σs), [a 0 0; 0 a 0; 0 0 c], z
    end
    plane(pos, q, box) = Hamster.slab_potentials(pos, q, box, 3; method="wolf", alpha=0.5)

    σ = 0.6; nl = 17
    pos, q, box, z = stack([isodd(l) ? -σ : σ for l in 1:nl], fill(3.0, nl - 1))
    @test Hamster.slab_layers(z) == 1:nl
    c = Hamster.surface_compensation(z, q)
    @test c[1] ≈ σ / 2 && c[end] ≈ σ / 2 && all(iszero, c[2:end-1])
    @test sum(q .+ c) ≈ 0 atol=1e-12
    φc = plane(pos, q .+ c, box); φg = plane(pos, q, box)
    @test abs(φc[5] - φc[7]) < 1e-6 && abs(φc[6] - φc[10]) < 1e-6
    @test abs(φg[5] - φg[7]) > 0.1

    a, b = 1.5, 3.0; nl = 16
    pos, q, box, z = stack([isodd(l) ? -σ : σ for l in 1:nl], [isodd(k) ? a : b for k in 1:nl-1])
    c = Hamster.surface_compensation(z, q)
    @test c[1] ≈ σ * a / (a + b) && c[end] ≈ -σ * a / (a + b)
    φc = plane(pos, q .+ c, box)
    @test abs(φc[5] - φc[7]) < 1e-6 && abs(φc[6] - φc[10]) < 1e-6
    φu = plane(pos, q, box)
    @test abs(φu[5] - φu[7]) > 0.1
    @test all(iszero, Hamster.surface_compensation(z, zeros(nl)))
    @test_throws ErrorException Hamster.surface_compensation([0.0, 3.0], [1.0, -1.0])

    zb = [0.0, 0.3, 3.0, 3.2, 6.1, 6.0]
    @test Hamster.slab_layers(zb) == [1, 1, 2, 2, 3, 3]
    @test Hamster.surface_compensation(zb, [-0.5, -0.5, 1.0, 1.0, -0.5, -0.5]) ≈ zeros(6) atol=1e-12
    cb = Hamster.surface_compensation(zb, [-0.5, -0.5, 0.5, 0.5, -0.5, -0.5])
    @test cb ≈ [0.25, 0.25, 0.0, 0.0, 0.25, 0.25]

    # rock salt (4 × 4 × 4 sites) with one anion missing
    d = 2.8; n = 4
    sites = [[i, j, k] for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]
    vacancy = findfirst(s -> s == [1, 2, 2], sites)
    keep = setdiff(eachindex(sites), [vacancy])
    pos = [d .* Float64.(sites[i]) .+ 0.05 .* [sin(i), cos(2i), sin(3i)] for i in keep]
    qs = [iseven(sum(sites[i])) ? 0.8 : -0.8 for i in keep]
    types = [q > 0 ? UInt8(11) : UInt8(17) for q in qs]
    lat = d * n * Matrix(1.0I, 3, 3)
    cn = Hamster.coordination_numbers(pos, types, qs, lat)
    neighbors_of_vacancy = [k for (k, i) in enumerate(keep) if sum(abs, mod.(sites[i] .- sites[vacancy] .+ n ÷ 2, n) .- n ÷ 2) == 1]
    @test length(neighbors_of_vacancy) == 6 && all(==(5), cn[neighbors_of_vacancy])
    @test count(==(6), cn) == length(keep) - 6
    cl = Hamster.local_compensation(pos, types, qs, lat)
    @test cl[neighbors_of_vacancy] ≈ fill(-sum(qs) / 6, 6)
    @test sum(qs .+ cl) ≈ 0 atol=1e-12
    @test count(!iszero, cl) == 6
    full = [d .* Float64.(s) for s in sites]; qf = [iseven(sum(s)) ? 0.8 : -0.8 for s in sites]; tf = [q > 0 ? UInt8(11) : UInt8(17) for q in qf]
    @test all(iszero, Hamster.local_compensation(full, tf, qf, lat))
    @test_throws ErrorException Hamster.local_compensation(full, tf, qf .+ 0.01, lat)

    @test Hamster.compensation_charges("global", pos, types, qs, lat) == zeros(length(qs))
    @test_throws ErrorException Hamster.compensation_charges("surface", pos, types, qs, lat)
    @test_throws ErrorException Hamster.compensation_charges("nearby", pos, types, qs, lat)
end

@testset "Ewald cluster" begin
    # 3x3x3 rock-salt cluster with a dipole, across the periodic boundary of a cubic box
    cluster = Vector{Float64}[]; q = Float64[]
    for i in 0:2, j in 0:2, k in 0:2
        s = iseven(i + j + k) ? 1.0 : -1.0
        push!(cluster, [2.8i, 2.8j, 2.8k + (s < 0 ? 0.25k : 0.0)] .+ [-1.0, 13.0, 12.0]); push!(q, s)
    end
    qn = q .- sum(q) / length(q)
    direct = [Hamster.ke * sum(qn[j] / norm(cluster[i] - cluster[j]) for j in eachindex(cluster) if j ≠ i) for i in eachindex(cluster)]
    centered(φ) = φ .- sum(φ) / length(φ)
    errors = map((30.0, 45.0)) do L
        box = L * Matrix(1.0I, 3, 3)
        pos = [mod.(r, L) for r in cluster]
        r = Hamster.cluster_positions(pos, box)
        @test all(i -> (r[i] - r[1]) ≈ (cluster[i] - cluster[1]), eachindex(r))
        pme = Hamster.ewald_sum(pos, qn, box, rcut=10.0).potentials
        corr = Hamster.cluster_potentials(pos, q, box; method="ewald")
        @test corr ≈ Hamster.cluster_potentials(pos, qn, box; method="ewald")
        (maximum(abs, centered(pme) .- centered(direct)), maximum(abs, centered(pme .+ corr) .- centered(direct)))
    end
    @test errors[1][2] < 3e-3 && errors[1][1] > 10 * errors[1][2]
    @test errors[2][2] < errors[1][2] / 5
    @test_throws ErrorException Hamster.cluster_potentials(cluster, q, 30.0 * Matrix(1.0I, 3, 3); method="wolf")

    mktempdir() do dir
        L = 30.0
        open(joinpath(dir, "POSCAR"), "w") do io
            println(io, "CsBr cluster\n1.0\n$L 0 0\n0 $L 0\n0 0 $L\nCs Br\n$(count(>(0), q)) $(count(<(0), q))\nCartesian")
            foreach(r -> println(io, join(mod.(r, L), " ")), cluster[q .> 0])
            foreach(r -> println(io, join(mod.(r, L), " ")), cluster[q .< 0])
        end
        conf = get_empty_config()
        set_value!(conf, "orbitals", "Cs", "s")
        set_value!(conf, "orbitals", "Br", "px py pz")
        set_value!(conf, "qeff", "Cs", 1.02)
        set_value!(conf, "qeff", "Br", -0.756)
        set_value!(conf, "poscar", joinpath(dir, "POSCAR"))
        set_value!(conf, "load_rllm", true)
        set_value!(conf, "rllm_file", joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"))
        set_value!(conf, "rcut", 5.5)
        strc = Structure(conf)
        basis = Basis(strc, conf)
        kw = (method="ewald", rcut=10.0, write_summary=false)
        model = EwaldOnsites([strc], [basis], comm, conf; cluster=true, kw...)
        pos = Hamster.get_ion_positions(strc.ions)
        types = Hamster.get_ion_types(strc.ions)
        qs = [t == Hamster.element_to_number("Cs") ? 1.02 : -0.756 for t in types]
        @test abs(sum(qs)) > 1
        qb = qs .- sum(qs) / length(qs)
        φ = Hamster.ewald_sum(pos, qb, strc.lattice, rcut=10.0).potentials .+ Hamster.cluster_potentials(pos, qs, strc.lattice; method="ewald")
        for t in unique(types)
            φ[types .== t] .-= sum(φ[types .== t]) / count(==(t), types)
        end
        @test model.potentials[1] ≈ φ atol=1e-8
        @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf; kw...)
        @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf; cluster=true, slab_axis=3, kw...)
        @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf; cluster=true, method="wolf", rcut=10.0, write_summary=false)
        set_value!(conf, "cluster", "Ewald", true)
        @test Hamster.get_ewald_cluster(conf) && Hamster.get_ewald_centering(conf) == "structure"
        @test Hamster.get_ewald_charge_compensation(conf) == "global"
    end
end

@testset "Ewald Onsites" begin
    conf = get_empty_config()
    set_value!(conf, "orbitals", "Cs", "s")
    set_value!(conf, "orbitals", "Pb", "s px py pz")
    set_value!(conf, "orbitals", "Br", "px py pz")
    set_value!(conf, "qeff", "Cs", 1)
    set_value!(conf, "qeff", "Pb", 2)
    set_value!(conf, "qeff", "Br", -1)
    set_value!(conf, "poscar", joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"))
    set_value!(conf, "load_rllm", true)
    set_value!(conf, "rllm_file", joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"))
    set_value!(conf, "verbosity", 2)
    set_value!(conf, "rcut", 5.5)

    strc = Structure(conf)
    basis = Basis(strc, conf)
    zahn_model = EwaldOnsites([strc], [basis], comm, conf, method="zahn", rcut=35)
    ewald_model = EwaldOnsites([strc], [basis], comm, conf)

    @test all(@. isapprox(zahn_model.potentials, ewald_model.potentials, rtol=1e-2))
    @test EwaldOnsites([strc], [basis], comm, conf, method="Zahn", rcut=35, write_summary=false).potentials == zahn_model.potentials
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, method="wolff", write_summary=false)
    Hr = get_hr(ewald_model, Hamster.Dense(), 1, apply_soc=false)

    @test size(Hr[1])[1] == length(basis)

    strc2 = deepcopy(strc)
    for (k, ion) in enumerate(strc2.ions)
        ion.dist = typeof(ion.dist)(0.08 * sin(k), 0.08 * cos(2k), 0.08 * sin(3k))
    end
    kw = (method="wolf", rcut=10.0, alpha=0.3, write_summary=false)
    mg = EwaldOnsites([strc, strc2], [basis, basis], comm, conf; kw...)
    ms = EwaldOnsites([strc, strc2], [basis, basis], comm, conf; centering="structure", kw...)
    @test Hamster.get_ewald_centering(conf) == "global"
    @test mg.potentials == EwaldOnsites([strc, strc2], [basis, basis], comm, conf; centering="global", kw...).potentials
    for n in 1:2
        types = ms.types_per_strc[n]
        @test all(t -> abs(mean(ms.potentials[n][types .== t])) < 1e-12, unique(types))
        d = mg.potentials[n] .- ms.potentials[n]
        @test all(t -> maximum(d[types .== t]) - minimum(d[types .== t]) < 1e-12, unique(types))
    end
    @test maximum(abs, mg.potentials[1] .- ms.potentials[1]) > 1e-4
    @test ms.potentials[1] ≈ EwaldOnsites([strc], [basis], comm, conf; centering="structure", kw...).potentials[1] atol=1e-12
    @test !(mg.potentials[1] ≈ EwaldOnsites([strc], [basis], comm, conf; kw...).potentials[1])
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf; centering="frame", kw...)

    s = Hamster.correction_statistics([-2.0, -1.0, 0.0, 1.0, 2.0])
    @test s.n == 5 && s.σ ≈ √2 && s.min == -2 && s.max == 2
    @test s.tail ≈ 2 / √2 && s.frac3σ == 0
    @test isnan(Hamster.correction_statistics(Float64[]).σ)
    @test Hamster.mean_uncertainty(30.0, 9, 80.0, 72) ≈ 10
    @test Hamster.mean_uncertainty(NaN, 1, 80.0, 16) ≈ 20
    @test isnan(Hamster.mean_uncertainty(NaN, 1, 80.0, 1))

    mktempdir() do dir
        cd(dir) do
            EwaldOnsites([strc], [basis], comm, conf, label="no file")
            @test !isfile("hamster.out")

            touch("hamster.out")
            EwaldOnsites([strc], [basis], comm, conf, label="test set")
            EwaldOnsites([strc], [basis], comm, conf, label="skipped", write_summary=false)
            EwaldOnsites([strc], [basis], comm, conf, rcut=8.0, label="large rcut")
            out = read("hamster.out", String)
            @test occursin("Ewald Model Summary (test set)", out)
            @test !occursin("skipped", out)
            for element in ["Cs", "Pb", "Br"]
                @test occursin(Regex("\\n    $element\\s+\\d+ "), out)
            end
            @test count("real-space neighbor grid:    rebuilt", out) == 1
            @test occursin(r"σ_strc\s+δφ̄", out)

            wolf0 = EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, write_summary=false)
            wolf3 = EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, slab_axis=3, label="slab")
            @test maximum(abs, wolf3.potentials[1] .- wolf0.potentials[1]) > 1e-4
            @test occursin("slab (vacuum along a3):", read("hamster.out", String))
            wolf3h = EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, slab_axis=3, slab_scale=0.5,
                                  write_summary=false)
            @test wolf3h.potentials[1] .- wolf0.potentials[1] ≈ 0.5 .* (wolf3.potentials[1] .- wolf0.potentials[1]) rtol=1e-10 atol=1e-12
            @test occursin("net charge compensated:", read("hamster.out", String))
            wolfg = EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, slab_axis=3,
                                 charge_compensation="global", write_summary=false)
            @test wolfg.potentials[1] ≈ wolf3.potentials[1] atol=1e-10
            wolfl = EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, charge_compensation="local",
                                 write_summary=false)
            @test wolfl.potentials[1] ≈ wolf0.potentials[1] atol=1e-10
            @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3,
                                                     charge_compensation="surface", write_summary=false)
            set_value!(conf, "charge_compensation", "Ewald", "Local")
            @test Hamster.get_ewald_charge_compensation(conf) == "local"
            EwaldOnsites([strc, strc2], [basis, basis], comm, conf, method="wolf", rcut=10.0, alpha=0.3, centering="structure",
                         label="per structure")
            out = read("hamster.out", String)
            @test occursin(r"subtracted species mean φ̄:\s+per structure", out)
            @test Hamster.get_ewald_centering(conf) == "global"
            set_value!(conf, "slab_axis", "Ewald", 3)
            @test Hamster.get_ewald_centering(conf) == "structure"
            set_value!(conf, "centering", "Ewald", "Global")
            @test Hamster.get_ewald_centering(conf) == "global"
            delete!(conf.blocks["Ewald"], "slab_axis"); delete!(conf.blocks["Ewald"], "centering")
        end
    end
end
@testset "Ewald coupling gradient and parameter file" begin
    conf = get_empty_config()
    set_value!(conf, "orbitals", "Cs", "s")
    set_value!(conf, "orbitals", "Pb", "s px py pz")
    set_value!(conf, "orbitals", "Br", "px py pz")
    set_value!(conf, "qeff", "Cs", 1)
    set_value!(conf, "qeff", "Pb", 2)
    set_value!(conf, "qeff", "Br", -1)
    set_value!(conf, "poscar", joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"))
    set_value!(conf, "load_rllm", true)
    set_value!(conf, "rllm_file", joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"))
    set_value!(conf, "rcut", 5.5)
    set_value!(conf, "verbosity", 0)
    strc = Structure(conf)
    basis = Basis(strc, conf)
    model = EwaldOnsites([strc], [basis], comm, conf, update=true)
    model.params .= [0.4, 0.6, 0.8][1:length(model.params)]
    reg = Hamster.Regularization(conf, lambda=0.0)

    # dL/dγ for the linear loss L = Re Σ_R Σ_ij G_R,ij Hr_R,ij versus central finite differences
    for soc in (false, true)
        Hr = get_hr(model, Hamster.Dense(), 1, apply_soc=soc)
        G = [randn(ComplexF64, size(H)) for H in Hr]
        loss(γ) = (model.params .= γ; real(sum(sum(G[R] .* get_hr(model, Hamster.Dense(), 1, apply_soc=soc)[R]) for R in eachindex(G))))
        γ0 = copy(model.params)
        grad = Hamster.get_model_gradient(model, [1], reg, [G]; soc=soc)
        fd = [(loss(γ0 .+ 1e-4 .* (1:length(γ0) .== p)) - loss(γ0 .- 1e-4 .* (1:length(γ0) .== p))) / 2e-4 for p in eachindex(γ0)]
        model.params .= γ0
        @test grad ≈ fd rtol=1e-6
    end

    # Without update, no gradient, also not from the regularization (CPU and device path)
    model_fixed = EwaldOnsites([strc], [basis], comm, conf)
    reg_λ = Hamster.Regularization(conf, lambda=0.1)
    @test all(iszero, Hamster.get_model_gradient(model_fixed, [1], reg_λ, [get_hr(model_fixed, Hamster.Dense(), 1)]; soc=false))
    @test all(iszero, Hamster.get_model_gradient(model_fixed, [1], reg_λ, Hamster.RawModelGradient(ones(length(model_fixed.params)))))
    @test Hamster.get_model_gradient(model, [1], reg_λ, Hamster.RawModelGradient(zeros(length(model.params)))) ≈ Hamster.backward(reg_λ, model.params)

    # Coupling per species from the atom blocks (e.g. for a hyperparameter search over Pb_charge_scale)
    set_value!(conf, "charge_scale", "Ewald", 0.5)
    set_value!(conf, "charge_scale", "Pb", 0.3)
    per_species = EwaldOnsites([strc], [basis], comm, conf)
    for ((type, _), γ) in zip(per_species.coupling_labels, per_species.params)
        @test γ ≈ (Hamster.number_to_element(type) == "Pb" ? 0.3 : 0.5)
    end

    # Fitted coupling written to params.dat (after the TB and SOC parameters, which are kept) and read with init_params
    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], ["Pb"], [0.25], conf)   # params.dat as from TB and SOC
            Hamster.write_params(model, conf)
            _, _, soc_types, soc_params, _, ewald_types, ewald_params = Hamster.read_params("params.dat")
            @test soc_types == ["Pb"] && soc_params == [0.25]
            @test ewald_params ≈ model.params
            set_value!(conf, "init_params", "Ewald", joinpath(dir, "params.dat"))
            loaded = EwaldOnsites([strc], [basis], comm, conf)
            @test loaded.params ≈ model.params
            @test loaded.coupling_labels == model.coupling_labels
        end
    end
end

@testset "Ewald settings in the parameter file" begin
    @test Hamster.ewald_alpha("ewald", 5.5, 0) ≈ 4 / 5.5
    @test Hamster.ewald_alpha("wolf", 15.0, 0) ≈ 0.2
    @test Hamster.ewald_alpha("zahn", 15.0, 0.3) == 0.3

    # Zahn (damped shifted force): potential and its derivative vanish at the cutoff
    α, rc = 0.3, 9.0
    @test abs(Hamster.zahn_kernel(rc, α, rc)) < 1e-14
    h = 1e-6
    @test abs((Hamster.zahn_kernel(rc + h, α, rc) - Hamster.zahn_kernel(rc - h, α, rc)) / 2h) < 1e-8
    @test abs(Hamster.wolf_kernel(rc, α, rc)) < 1e-14

    function cspbbr3_conf()
        conf = get_empty_config()
        set_value!(conf, "orbitals", "Cs", "s")
        set_value!(conf, "orbitals", "Pb", "s px py pz")
        set_value!(conf, "orbitals", "Br", "px py pz")
        set_value!(conf, "qeff", "Cs", 1)
        set_value!(conf, "qeff", "Pb", 2)
        set_value!(conf, "qeff", "Br", -1)
        set_value!(conf, "poscar", joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"))
        set_value!(conf, "load_rllm", true)
        set_value!(conf, "rllm_file", joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"))
        set_value!(conf, "rcut", 5.5)
        set_value!(conf, "verbosity", 0)
        return conf
    end
    conf = cspbbr3_conf()
    set_value!(conf, "method", "Ewald", "wolf")
    set_value!(conf, "rcut", "Ewald", 18.0)
    strc = Structure(conf)
    basis = Basis(strc, conf)
    model = EwaldOnsites([strc], [basis], comm, conf)

    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], ["Pb"], [0.25], conf)
            Hamster.write_params(model, conf)
            header = Hamster.read_params("params.dat")[5]
            @test header["ewald_method"] == "wolf"
            @test parse(Float64, header["ewald_rcut"]) == 18.0
            @test parse(Float64, header["ewald_alpha"]) ≈ 3 / 18
            @test parse(Float64, header["ewald_qeff_Pb"]) == 2.0 && parse(Float64, header["ewald_qeff_Br"]) == -1.0
            @test Hamster.check_consistency(header, conf)

            # Not set in the config: taken from the file
            new = cspbbr3_conf()
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_ewald_method(new) == "wolf"
            @test Hamster.get_ewald_rcut(new) == 18.0 && Hamster.get_ewald_alpha(new) ≈ 3 / 18
            @test EwaldOnsites([strc], [basis], comm, new).potentials ≈ model.potentials

            # Set in the config and different: error, unless check_params = false
            different = cspbbr3_conf()
            set_value!(different, "init_params", "Ewald", "params.dat")
            set_value!(different, "rcut", "Ewald", 15.0)
            @test_throws ErrorException Hamster.apply_ewald_settings!(different)
            set_value!(different, "qeff", "Pb", 3)
            set_value!(different, "check_params", "Ewald", false)
            Hamster.apply_ewald_settings!(different)
            @test Hamster.get_ewald_rcut(different) == 15.0 && Hamster.get_qeff(different, "Pb") == 3.0

            # Same settings in the config: no error
            same = cspbbr3_conf()
            set_value!(same, "init_params", "Ewald", "params.dat")
            set_value!(same, "method", "Ewald", "wolf")
            set_value!(same, "rcut", "Ewald", 18)
            Hamster.apply_ewald_settings!(same)
            @test Hamster.get_ewald_alpha(same) ≈ 3 / 18

            # Ewald: rcut and alpha only affect the numerics and are not taken from the file
            ewald_conf = cspbbr3_conf()
            ewald = EwaldOnsites([strc], [basis], comm, ewald_conf)
            Hamster.write_params(ewald, ewald_conf)
            other = cspbbr3_conf()
            set_value!(other, "init_params", "Ewald", "params.dat")
            set_value!(other, "rcut", "Ewald", 8.0)
            Hamster.apply_ewald_settings!(other)
            @test Hamster.get_ewald_rcut(other) == 8.0
        end
    end

    # Wolf without rcut and alpha: from the size of the training cells in a fit, error otherwise
    @test Hamster.cell_size([2.0 0 0; 0 3.0 0; 0 0 4.0]) ≈ 4.0
    @test Hamster.cell_size([1.0 0.5 0; 0 1.0 0; 0 0 1.0]) ≈ 1.0     # widths 1/norm([1, -0.5]), 1 and 1
    default = cspbbr3_conf()
    set_value!(default, "method", "Ewald", "wolf")
    @test_throws ErrorException Hamster.apply_ewald_settings!(default, strcs=[strc])
    Hamster.apply_ewald_settings!(default, strcs=[strc], comm=comm, training=true)
    L = Hamster.cell_size(strc.lattice)
    @test Hamster.get_ewald_rcut(default) ≈ 1.5 * L
    @test Hamster.ewald_alpha("wolf", Hamster.get_ewald_rcut(default), Hamster.get_ewald_alpha(default)) ≈ 2 / L
    explicit = cspbbr3_conf()
    set_value!(explicit, "method", "Ewald", "wolf")
    set_value!(explicit, "rcut", "Ewald", 12.0)
    Hamster.apply_ewald_settings!(explicit, strcs=[strc], training=true)
    @test Hamster.get_ewald_rcut(explicit) == 12.0 && Hamster.ewald_alpha("wolf", 12.0, Hamster.get_ewald_alpha(explicit)) ≈ 0.25
    explicit_alpha = cspbbr3_conf()
    set_value!(explicit_alpha, "method", "Ewald", "wolf")
    set_value!(explicit_alpha, "alpha", "Ewald", 0.25)
    Hamster.apply_ewald_settings!(explicit_alpha, strcs=[strc], training=true)
    @test Hamster.get_ewald_alpha(explicit_alpha) == 0.25 && Hamster.get_ewald_rcut(explicit_alpha) ≈ 12.0
    only_rcut = cspbbr3_conf()
    set_value!(only_rcut, "method", "Ewald", "wolf")
    set_value!(only_rcut, "rcut", "Ewald", 15.0)
    Hamster.apply_ewald_settings!(only_rcut, strcs=[strc])                    # no fit: alpha = 3 / rcut when the model is built
    @test Hamster.ewald_alpha("wolf", Hamster.get_ewald_rcut(only_rcut), Hamster.get_ewald_alpha(only_rcut)) ≈ 0.2
end

@testset "Site-dependent charges" begin
    # MAPbBr3 primitive cell: Br 1-3, Pb 4, C 5, N 6, H 7-9 bonded to N, H 10-12 bonded to C; the C-N bond and the
    # N-H bonds cross the cell boundary
    function mapbbr3_conf(; sites=true)
        conf = get_empty_config()
        set_value!(conf, "orbitals", "Pb", "s px py pz")
        set_value!(conf, "orbitals", "Br", "px py pz")
        # neutral: with qeff_N, qeff_C (H = 0.239 is the fallback) or with one charge for all H atoms (0.2345)
        for (type, q) in (("Pb", 1.094), ("Br", -0.509), ("C", -0.254), ("N", -0.72), ("H", sites ? 0.239 : 0.2345))
            set_value!(conf, "qeff", type, q)
        end
        if sites
            set_value!(conf, "qeff_N", "H", 0.349)
            set_value!(conf, "qeff_C", "H", 0.12)
        end
        set_value!(conf, "poscar", joinpath(@__DIR__, "..", "model", "test_files/POSCAR_mapbbr3"))
        set_value!(conf, "rcut", 5.5)
        set_value!(conf, "method", "Ewald", "wolf")
        set_value!(conf, "rcut", "Ewald", 12.0)
        set_value!(conf, "verbosity", 0)
        return conf
    end
    conf = mapbbr3_conf()
    strc = Structure(conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)

    @test Hamster.site_charge_element("qeff_N") == "N" && Hamster.site_charge_element("qeff_br") == "Br"
    @test isnothing(Hamster.site_charge_element("qeff")) && isnothing(Hamster.site_charge_element("qeff_Xy"))
    @test Hamster.get_site_qeff(conf, "H") == ["C" => 0.12, "N" => 0.349]
    @test isempty(Hamster.get_site_qeff(conf, "Pb"))

    charges, sites = Hamster.get_site_charges(strc, conf)
    @test sites == ["Br", "Br", "Br", "Pb", "C", "N", "H(N)", "H(N)", "H(N)", "H(C)", "H(C)", "H(C)"]
    @test charges == [-0.509, -0.509, -0.509, 1.094, -0.254, -0.72, 0.349, 0.349, 0.349, 0.12, 0.12, 0.12]

    # Potentials with the site charges; without qeff_<element> the species charges as before
    basis = Basis(strc, conf)
    model = EwaldOnsites([strc], [basis], comm, conf)
    direct = Hamster.ewald_sum(pos, charges, strc.lattice, rcut=12.0, method="wolf", alpha=0.25).potentials[1:4]
    @test model.potentials[1] ≈ direct .- [mean(direct[1:3]), mean(direct[1:3]), mean(direct[1:3]), direct[4]]
    plain = mapbbr3_conf(sites=false)
    plain_charges, plain_sites = Hamster.get_site_charges(strc, plain)
    @test plain_sites == string.(Hamster.number_to_element.(Hamster.get_ion_types(strc.ions)))
    @test plain_charges == [Hamster.get_qeff(plain, s) for s in plain_sites]
    @test !(EwaldOnsites([strc], [basis], comm, plain).potentials[1] ≈ model.potentials[1])

    # No neighbour within site_rcut: the H atoms keep qeff and the cell is not neutral
    short = mapbbr3_conf()
    set_value!(short, "site_rcut", "Ewald", 0.5)
    @test Hamster.get_site_charges(strc, short)[2][7:12] == fill("H", 6)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, short)
    @test_throws ErrorException Hamster.check_neutrality([1.0, -0.5], ["Pb", "Br"])
    @test isnothing(Hamster.check_neutrality([1.0, -1.0], ["Pb", "Br"]))
    large = mapbbr3_conf()
    set_value!(large, "site_rcut", "Ewald", 6.0)
    @test_throws ErrorException Hamster.get_site_charges(strc, large)

    # Config check: qeff_<element> is a valid key of the atom blocks
    @test isempty(filter(m -> occursin("qeff_", m), Hamster.check_config_tags(conf)))
    set_value!(conf, "qeff_Xy", "H", 0.1)
    @test any(m -> occursin("qeff_xy", m), Hamster.check_config_tags(conf))

    mktempdir() do dir
        cd(dir) do
            # Summary in hamster.out
            touch("hamster.out")
            model = EwaldOnsites([strc], [basis], comm, mapbbr3_conf(), label="sites")
            out = read("hamster.out", String)
            @test occursin("site charges (sites)", out) && occursin("H(C) 0.12 (3)", out) && occursin("H(N) 0.349 (3)", out)

            # Parameter file: written as ewald_qeff_H_N and taken over by a config without them
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], ["Pb"], [0.25], mapbbr3_conf())
            Hamster.write_params(model, mapbbr3_conf())
            header = Hamster.read_params("params.dat")[5]
            @test parse(Float64, header["ewald_qeff_H_N"]) == 0.349 && parse(Float64, header["ewald_qeff_H_C"]) == 0.12
            new = mapbbr3_conf(sites=false)
            set_value!(new, "qeff", "H", 0.239)
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_site_qeff(new, "H") == ["C" => 0.12, "N" => 0.349]
            different = mapbbr3_conf()
            set_value!(different, "qeff_N", "H", 0.3)
            set_value!(different, "init_params", "Ewald", "params.dat")
            @test_throws ErrorException Hamster.apply_ewald_settings!(different)
        end
    end
end

@testset "Induced dipoles and couplings per orbital type" begin
    function cspbbr3_conf(; kwargs...)
        local conf = get_empty_config()
        for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
            set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
        end
        for (key, value) in ["poscar" => joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                             "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"), "verbosity" => 0]
            set_value!(conf, key, value)
        end
        for (key, value) in ["method" => "wolf", "rcut" => 8.0, "alpha" => 0.3]; set_value!(conf, key, "Ewald", value); end
        for (key, block, value) in values(kwargs); set_value!(conf, key, block, value); end
        return conf
    end
    conf = cspbbr3_conf(; (Symbol("pol_$e") => ("polarizability", e, p) for (e, p) in [("Pb", 2.75), ("Br", 1.5)])...)
    strc = Structure(conf); basis = Basis(strc, conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    types = Hamster.number_to_element.(Hamster.get_ion_types(strc.ions))

    for method in ("wolf", "zahn")
        groups = [t == "Pb" ? 1 : t == "Br" ? 2 : 0 for t in types]
        Φ = Hamster.induced_dipole_potentials(pos, q, strc.lattice, groups, 2; rcut=8.0, alpha=0.3, method=method)
        f = Hamster.get_field_kernel(method)
        images = [strc.lattice * [a, b, c] for a in -2:2 for b in -2:2 for c in -2:2]
        neighbours(i) = [(j, d, norm(d)) for j in eachindex(pos), T in images for d in (pos[i] - pos[j] - T,) if 1e-10 < norm(d) < 8.0]
        E = [sum((Hamster.ke * q[j] * f(r, 0.3, 8.0) / r * d for (j, d, r) in neighbours(i)), init=zeros(3)) for i in eachindex(pos)]
        Φ_direct = [sum((f(r, 0.3, 8.0) / r * dot(E[j], d) for (j, d, r) in neighbours(i) if groups[j] == g), init=0.0) for i in eachindex(pos), g in 1:2]
        @test Φ ≈ Φ_direct rtol=1e-10
        method == "wolf" && @test Hamster.induced_dipole_potentials(pos, q, strc.lattice, groups, 2; rcut=8.0, alpha=0.3, method="ewald",
                                                                    long_range_scale=0.0) ≈ Φ rtol=1e-10
    end

    groups = [t == "Pb" ? 1 : t == "Br" ? 2 : 0 for t in types]
    Φ_ewald(α, s=1.0) = Hamster.induced_dipole_potentials(pos, q, strc.lattice, groups, 2; rcut=3.6 / α, alpha=α, method="ewald",
                                                          mesh_spacing=0.3, long_range_scale=s)
    Φ_full = Φ_ewald(0.3)
    @test Φ_full ≈ Φ_ewald(0.45) rtol=1e-4
    @test !isapprox(Φ_full, Φ_ewald(0.3, 0.0), rtol=0.05)
    @test Φ_ewald(0.3, 1.0) - 3Φ_ewald(0.3, 2 / 3) + 3Φ_ewald(0.3, 1 / 3) - Φ_ewald(0.3, 0.0) ≈ zero(Φ_full) atol=1e-10

    screened = cspbbr3_conf(m=("method", "Ewald", "ewald"), e=("epsilon_inf", "Ewald", 2.0), pPb=("polarizability", "Pb", 2.75),
                            pBr=("polarizability", "Br", 1.5))
    ewald_model = EwaldOnsites([strc], [basis], comm, screened, write_summary=false)
    Φ_raw = Hamster.induced_dipole_potentials(pos, q, strc.lattice, [t == "Br" ? 1 : t == "Pb" ? 2 : 0 for t in types], 2; rcut=8.0, alpha=0.3,
                                              method="ewald", mesh_spacing=Hamster.get_ewald_mesh_spacing(screened), long_range_scale=0.5)
    for e in ("Cs", "Pb", "Br")
        w = types .== e
        @test ewald_model.dipole_potentials[1][w, :] ≈ Φ_raw[w, :] .- sum(Φ_raw[w, :], dims=1) ./ count(w) atol=1e-10
    end

    set_value!(conf, "charge_scale", "Ewald", 0.6); set_value!(conf, "charge_scale_p", "Pb", 0.3)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    set_value!(conf, "coupling", "Ewald", "orbital")
    model = EwaldOnsites([strc], [basis], comm, conf, update=true, update_polarizability=true)
    @test !EwaldOnsites([strc], [basis], comm, conf, update=true, write_summary=false).update_polarizability
    @test Hamster.number_to_element.(model.pol_labels) == ["Br", "Pb"] && collect(Hamster.polarizabilities(model)) ≈ [1.5, 2.75]
    @test Dict(model.coupling_labels .=> Hamster.couplings(model))[(Hamster.element_to_number("Pb"), 1)] ≈ 0.3
    @test all(abs(sum(model.dipole_potentials[1][types[model_atoms] .== e, t])) < 1e-10
              for model_atoms in (eachindex(types),) for e in ("Pb", "Br", "Cs") for t in 1:2)
    φ = model.potentials[1] .+ model.dipole_potentials[1] * collect(Hamster.polarizabilities(model))
    @test Hamster.site_potentials(model, 1) ≈ φ
    H = Matrix(get_hr(model, Hamster.Dense(), 1)[Hamster.findR0(strc.Rs)])
    labels, atoms = Hamster.orbital_labels(strc, basis)
    expected = [-(startswith(l, "Pb-p") ? 0.3 : 0.6) * φ[a] for (l, a) in zip(labels, atoms)]
    @test diag(H) ≈ expected && H ≈ Diagonal(expected)
    @test diag(Matrix(get_hr(model, Hamster.Dense(), 1, apply_soc=true)[Hamster.findR0(strc.Rs)])) ≈ repeat(expected, inner=2)

    model.params .= model.params .+ 0.05 .* (1:length(model.params))
    reg = Hamster.Regularization(conf, lambda=0.0)
    for soc in (false, true)
        Hr = get_hr(model, Hamster.Dense(), 1, apply_soc=soc)
        G = [randn(ComplexF64, size(H)) for H in Hr]
        loss(θ) = (model.params .= θ; real(sum(sum(G[R] .* get_hr(model, Hamster.Dense(), 1, apply_soc=soc)[R]) for R in eachindex(G))))
        θ0 = copy(model.params)
        grad = Hamster.get_model_gradient(model, [1], reg, [G]; soc=soc)
        fd = [(loss(θ0 .+ 1e-5 .* (eachindex(θ0) .== p)) - loss(θ0 .- 1e-5 .* (eachindex(θ0) .== p))) / 2e-5 for p in eachindex(θ0)]
        model.params .= θ0
        @test grad ≈ fd rtol=1e-6
        terms = Hamster.linear_terms(model, 1; soc=soc)
        v = Hamster.device_param_values(model)
        hr = zeros(size(Hr[1])); raw = zeros(length(v))
        for (key, col, val) in zip(terms.keys, terms.cols, terms.vals)
            hr[key[2], key[3]] += val * v[col]; raw[col] += val * real(G[key[1]][key[2], key[3]])
        end
        @test hr ≈ real(Matrix(Hr[Hamster.findR0(strc.Rs)]))
        @test Hamster.get_model_gradient(model, [1], reg, Hamster.RawModelGradient(raw); soc=soc) ≈ grad
    end

    fixed_pol = EwaldOnsites([strc], [basis], comm, conf, update=true, update_polarizability=false, write_summary=false)
    reg_λ = Hamster.Regularization(conf, lambda=0.1)
    g = Hamster.get_model_gradient(fixed_pol, [1], reg_λ, [get_hr(fixed_pol, Hamster.Dense(), 1)]; soc=false)
    @test all(iszero, g[end-1:end]) && any(!iszero, g[1:end-2])

    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf)
            Hamster.write_params(model, conf)
            text = read("params.dat", String)
            @test occursin(r"ewald_Pb_s\s", text) && occursin(r"ewald_Pb_p\s", text) && occursin(r"ewald_Br\s", text)
            @test occursin(r"polarizability_Pb\s", text) && occursin(r"polarizability_Br\s", text)
            @test_throws ErrorException EwaldOnsites([strc], [basis], comm, cspbbr3_conf(init=("init_params", "Ewald", joinpath(dir, "params.dat"))), write_summary=false)
            plain = cspbbr3_conf(c=("coupling", "Ewald", "orbital"), init=("init_params", "Ewald", joinpath(dir, "params.dat")))
            loaded = EwaldOnsites([strc], [basis], comm, plain, write_summary=false)
            @test loaded.pol_labels == model.pol_labels && loaded.coupling_labels == model.coupling_labels
            @test loaded.params ≈ model.params
            @test get_hr(loaded, Hamster.Dense(), 1)[Hamster.findR0(strc.Rs)] ≈ get_hr(model, Hamster.Dense(), 1)[Hamster.findR0(strc.Rs)]
            write("old.dat", replace(text, r"ewald_Pb_s\s+\S+\n" => "", r"ewald_Pb_p(\s+)" => s"ewald_Pb\1"))
            old = EwaldOnsites([strc], [basis], comm, cspbbr3_conf(c=("coupling", "Ewald", "orbital"), init=("init_params", "Ewald", joinpath(dir, "old.dat"))), write_summary=false)
            pb = findall(label -> Hamster.number_to_element(label[1]) == "Pb", old.coupling_labels)
            @test length(pb) == 2 && old.params[pb[1]] == old.params[pb[2]] ≈ model.params[pb[2]]
        end
    end

    bad = cspbbr3_conf(pol=("polarizability", "Pb", 1.0), m=("slab_axis", "Ewald", 3))
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, bad, write_summary=false)
    @test Hamster.get_field_kernel("ewald") === Hamster.get_field_kernel("wolf")

    species = EwaldOnsites([strc], [basis], comm, cspbbr3_conf(), write_summary=false)
    @test all(l -> l[2] == -1, species.coupling_labels) && length(species.coupling_labels) == 3
    global_conf = cspbbr3_conf(g=("coupling", "Ewald", "global"), s=("charge_scale", "Ewald", 0.7))
    global_model = EwaldOnsites([strc], [basis], comm, global_conf, update=true, write_summary=false)
    @test global_model.coupling_labels == [(0x00, -1)] && global_model.params[1] ≈ 0.7
    species.params .= 0.7
    @test get_hr(global_model, Hamster.Dense(), 1)[Hamster.findR0(strc.Rs)] ≈ get_hr(species, Hamster.Dense(), 1)[Hamster.findR0(strc.Rs)]
    Hr = get_hr(global_model, Hamster.Dense(), 1); G = [randn(ComplexF64, size(H)) for H in Hr]
    lossg(γ) = (global_model.params .= γ; real(sum(sum(G[R] .* get_hr(global_model, Hamster.Dense(), 1)[R]) for R in eachindex(G))))
    gg = Hamster.get_model_gradient(global_model, [1], Hamster.Regularization(global_conf, lambda=0.0), [G]; soc=false)
    @test gg[1] ≈ (lossg([0.7 + 1e-5]) - lossg([0.7 - 1e-5])) / 2e-5 rtol=1e-6
    global_model.params .= 0.7
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, cspbbr3_conf(g=("coupling", "Ewald", "global"), s=("charge_scale", "Pb", 0.5)), write_summary=false)
    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], global_conf)
            Hamster.write_params(global_model, global_conf)
            _, _, _, _, _, types, values = Hamster.read_params("params.dat")
            @test sort(types) == ["Br", "Cs", "Pb"] && all(≈(0.7), values)
            reread = EwaldOnsites([strc], [basis], comm, cspbbr3_conf(init=("init_params", "Ewald", joinpath(dir, "params.dat"))), write_summary=false)
            @test all(≈(0.7), reread.params)
        end
    end
end

@testset "Screened long range (epsilon_inf)" begin
    conf = get_empty_config()
    for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
        set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
    end
    for (key, value) in ["poscar" => joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                         "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"), "verbosity" => 0]
        set_value!(conf, key, value)
    end
    for (key, value) in ["method" => "ewald", "rcut" => 10.0, "alpha" => 0.3, "epsilon_inf" => 4.5]; set_value!(conf, key, "Ewald", value); end
    strc = Structure(conf); basis = Basis(strc, conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    types = Hamster.get_ion_types(strc.ions)

    full = Hamster.ewald_sum(pos, q, strc.lattice, rcut=10.0, alpha=0.3)
    short = Hamster.ewald_sum(pos, q, strc.lattice, rcut=10.0, alpha=0.3, include_long=false, subtract_self=false)
    screened = Hamster.ewald_sum(pos, q, strc.lattice, rcut=10.0, alpha=0.3, long_range_scale=1 / 4.5)
    @test screened.potentials ≈ short.potentials .+ (full.potentials .- short.potentials) ./ 4.5
    @test screened.energy ≈ short.energy + (full.energy - short.energy) / 4.5
    wolf = Hamster.ewald_sum(pos, q, strc.lattice, rcut=10.0, alpha=0.3, method="wolf")
    @test maximum(abs.(short.potentials .- wolf.potentials)) < 1e-3

    model = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    φ = copy(screened.potentials)
    for t in unique(types); φ[types .== t] .-= sum(φ[types .== t]) / count(==(t), types); end
    @test model.potentials[1] ≈ φ

    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, method="wolf", write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, epsilon_inf=0.0, write_summary=false)

    set_value!(conf, "polarizability", "Br", 1.5)
    polarizable = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    polarizable_wolf = EwaldOnsites([strc], [basis], comm, conf, method="wolf", epsilon_inf=1.0, write_summary=false)
    Φ = Hamster.induced_dipole_potentials(pos, q, strc.lattice, Int.(types .== Hamster.element_to_number("Br")), 1; rcut=10.0, alpha=0.3,
                                          method="ewald", mesh_spacing=Hamster.get_ewald_mesh_spacing(conf), long_range_scale=1 / 4.5)
    for t in unique(types); Φ[types .== t, :] .-= sum(Φ[types .== t, :]) / count(==(t), types); end
    @test polarizable.dipole_potentials[1] ≈ Φ
    @test !isapprox(polarizable.dipole_potentials[1], polarizable_wolf.dipole_potentials[1], rtol=0.01)

    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf)
            Hamster.write_params(model, conf)
            header = Hamster.read_params("params.dat")[5]
            @test parse(Float64, header["ewald_epsilon_inf"]) == 4.5 && parse(Float64, header["ewald_alpha"]) == 0.3
            new = get_empty_config()
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_ewald_epsilon_inf(new) == 4.5 && Hamster.get_ewald_alpha(new) == 0.3
            different = get_empty_config()
            set_value!(different, "init_params", "Ewald", "params.dat"); set_value!(different, "epsilon_inf", "Ewald", 5.0)
            @test_throws ErrorException Hamster.apply_ewald_settings!(different)

            plain = deepcopy(conf); set_value!(plain, "epsilon_inf", "Ewald", 1.0)
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], plain)
            Hamster.write_params(EwaldOnsites([strc], [basis], comm, plain, write_summary=false), plain)
            @test !haskey(Hamster.read_params("params.dat")[5], "ewald_epsilon_inf")
        end
    end
end

@testset "Long-range filter (screening_length)" begin
    conf = get_empty_config()
    for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
        set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
    end
    for (key, value) in ["poscar" => joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                         "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"), "verbosity" => 0]
        set_value!(conf, key, value)
    end
    α, ℓ = 0.3, 10.0; κ = 1 / ℓ
    for (key, value) in ["method" => "ewald", "rcut" => 10.0, "alpha" => α, "screening_length" => ℓ]; set_value!(conf, key, "Ewald", value); end
    strc = Structure(conf); basis = Basis(strc, conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    types = Hamster.get_ion_types(strc.ions)
    lat = strc.lattice; V = abs(det(lat))

    # self terms: closed forms against the integrals of the kernel 4π exp(-k²/4α²) / (k² + κ²)
    @test Hamster.ewald_self_potential(α) ≈ 2α / √π
    @test Hamster.ewald_self_dipole_field(α) ≈ 4α^3 / (3√π)
    @test Hamster.ewald_self_potential(α, κ) ≈ hquadrature(k -> 2 / π * exp(-k^2 / (4α^2)) * k^2 / (k^2 + κ^2), 0, 40)[1] rtol=1e-8
    @test Hamster.ewald_self_dipole_field(α, κ) ≈ hquadrature(k -> 2 / (3π) * exp(-k^2 / (4α^2)) * k^4 / (k^2 + κ^2), 0, 40)[1] rtol=1e-8

    # κ = 0 is the Coulomb sum
    full = Hamster.ewald_sum(pos, q, lat, rcut=10.0, alpha=α)
    @test Hamster.ewald_sum(pos, q, lat, rcut=10.0, alpha=α, kappa=0.0).potentials == full.potentials

    # change of the reciprocal-space sum by κ, directly over the reciprocal lattice (the real-space part is unchanged)
    B = 2π * inv(lat)'
    nmax = [ceil(Int, 12α / norm(B[:, d])) for d in 1:3]
    Gs = [B * [n1, n2, n3] for n1 in -nmax[1]:nmax[1], n2 in -nmax[2]:nmax[2], n3 in -nmax[3]:nmax[3] if (n1, n2, n3) ≠ (0, 0, 0)]
    Δw = [4π * exp(-dot(G, G) / (4α^2)) * (1 / (dot(G, G) + κ^2) - 1 / dot(G, G)) for G in Gs]
    S = [sum(q[j] * cis(-dot(G, pos[j])) for j in eachindex(pos)) for G in Gs]
    Δφ = [Hamster.ke / V * sum(Δw[g] * real(S[g] * cis(dot(Gs[g], pos[i]))) for g in eachindex(Gs)) for i in eachindex(pos)] .-
         Hamster.ke * (Hamster.ewald_self_potential(α, κ) - Hamster.ewald_self_potential(α)) .* q
    cut = Hamster.ewald_sum(pos, q, lat, rcut=10.0, alpha=α, kappa=κ)
    @test maximum(abs.(cut.potentials .- full.potentials .- Δφ)) < 1e-3
    @test cut.energy ≈ 0.5 * dot(q, cut.potentials) rtol=1e-6
    short = Hamster.ewald_sum(pos, q, lat, rcut=10.0, alpha=α, include_long=false, subtract_self=false)
    screened = Hamster.ewald_sum(pos, q, lat, rcut=10.0, alpha=α, kappa=κ, long_range_scale=0.5)
    @test screened.potentials ≈ short.potentials .+ 0.5 .* (cut.potentials .- short.potentials)

    # the same for the field of point dipoles (reciprocal part and self term)
    μ = [SVector(0.02 * sin(i), 0.02 * cos(2i), 0.02 * sin(3i)) for i in eachindex(pos)]
    P = [sum(μ[j] * cis(-dot(G, pos[j])) for j in eachindex(pos)) for G in Gs]
    ΔE = [Hamster.ke / V * sum(Δw[g] * real.(-im * Gs[g] * (-im * dot(Gs[g], P[g])) * cis(dot(Gs[g], pos[i]))) for g in eachindex(Gs)) +
          Hamster.ke * (Hamster.ewald_self_dipole_field(α, κ) - Hamster.ewald_self_dipole_field(α)) * μ[i] for i in eachindex(pos)]
    E0 = Hamster.ewald_dipole_field(pos, μ, lat; rcut=10.0, alpha=α)
    Eκ = Hamster.ewald_dipole_field(pos, μ, lat; rcut=10.0, alpha=α, kappa=κ)
    @test maximum(norm.(Eκ .- E0 .- ΔE)) < 1e-3 * maximum(norm.(ΔE))

    # induced dipoles: κ = 0 unchanged, κ > 0 changes them
    groups = Int.(types .== Hamster.element_to_number("Br"))
    Φ0 = Hamster.induced_dipole_potentials(pos, q, lat, groups, 1; rcut=10.0, alpha=α, method="ewald")
    @test Hamster.induced_dipole_potentials(pos, q, lat, groups, 1; rcut=10.0, alpha=α, method="ewald", kappa=0.0) == Φ0
    @test !(Hamster.induced_dipole_potentials(pos, q, lat, groups, 1; rcut=10.0, alpha=α, method="ewald", kappa=κ) ≈ Φ0)
    _, Φs0, _ = Hamster.self_consistent_dipoles(pos, q, lat, groups, [2.0]; rcut=10.0, alpha=α)
    _, Φsκ, _ = Hamster.self_consistent_dipoles(pos, q, lat, groups, [2.0]; rcut=10.0, alpha=α, kappa=κ)
    @test Hamster.self_consistent_dipoles(pos, q, lat, groups, [2.0]; rcut=10.0, alpha=α, kappa=0.0)[2] == Φs0
    @test !(Φsκ ≈ Φs0)

    # model: the centred potentials with the filter; invalid settings
    model = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    φ = copy(cut.potentials)
    for t in unique(types); φ[types .== t] .-= sum(φ[types .== t]) / count(==(t), types); end
    @test model.potentials[1] ≈ φ
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, screening_length=-1.0, write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf, method="wolf", write_summary=false)

    # parameter file: screening_length and α written to the header and taken over; a different length stops
    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf)
            Hamster.write_params(model, conf)
            header = Hamster.read_params("params.dat")[5]
            @test parse(Float64, header["ewald_screening_length"]) == ℓ && parse(Float64, header["ewald_alpha"]) == α
            new = get_empty_config()
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_ewald_screening_length(new) == ℓ && Hamster.get_ewald_alpha(new) == α
            different = get_empty_config()
            set_value!(different, "init_params", "Ewald", "params.dat"); set_value!(different, "screening_length", "Ewald", 20.0)
            @test_throws ErrorException Hamster.apply_ewald_settings!(different)

            plain = deepcopy(conf); set_value!(plain, "screening_length", "Ewald", 0.0)
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], plain)
            Hamster.write_params(EwaldOnsites([strc], [basis], comm, plain, write_summary=false), plain)
            @test !haskey(Hamster.read_params("params.dat")[5], "ewald_screening_length")
            added = get_empty_config()                 # a model fitted without the filter, used with it
            set_value!(added, "init_params", "Ewald", "params.dat"); set_value!(added, "screening_length", "Ewald", ℓ)
            @test_throws ErrorException Hamster.apply_ewald_settings!(added)
        end
    end
end

@testset "Self-consistent induced dipoles" begin
    function scf_conf(; kwargs...)
        local conf = get_empty_config()
        for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
            set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
        end
        for (key, value) in ["poscar" => joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                             "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"), "verbosity" => 0]
            set_value!(conf, key, value)
        end
        for (key, value) in ["method" => "ewald", "rcut" => 10.0, "alpha" => 0.3]; set_value!(conf, key, "Ewald", value); end
        set_value!(conf, "polarizability", "Pb", 2.75); set_value!(conf, "polarizability", "Br", 1.5)
        for (key, block, value) in values(kwargs); set_value!(conf, key, block, value); end
        return conf
    end
    conf = scf_conf()
    strc = Structure(conf); basis = Basis(strc, conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    ion_types = Hamster.get_ion_types(strc.ions)
    types = Hamster.number_to_element.(ion_types)
    groups = [t == "Pb" ? 1 : t == "Br" ? 2 : 0 for t in types]
    p = [2.75, 1.5]
    lat = strc.lattice
    N = length(pos)

    # Default is first order and bit-identical to the explicit tag
    m_default = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    m_first = EwaldOnsites([strc], [basis], comm, scf_conf(ind=("induced_dipoles", "Ewald", "first_order")), write_summary=false)
    @test m_default.induced_dipoles == "first_order"
    @test m_default.potentials == m_first.potentials && m_default.dipole_potentials == m_first.dipole_potentials
    @test m_default.params == m_first.params && size(m_default.dipole_potentials[1], 2) == 2
    @test get_hr(m_default, Hamster.Dense(), 1) == get_hr(m_first, Hamster.Dense(), 1)

    # alpha-independence of the self-consistent dipole potentials (real + reciprocal + self term together)
    Φscf(α) = Hamster.self_consistent_dipoles(pos, q, lat, groups, p; rcut=5 / α, alpha=α, mesh_spacing=0.2, dipole_tol=1e-12)[2]
    Φa, Φb = Φscf(0.25), Φscf(0.5)
    @test maximum(abs.(Φa .- Φb)) < 1e-5
    @test isapprox(Φa, Φb, rtol=1e-4)

    # Reference: field and dipole-dipole energy of fixed deterministic dipoles in a triclinic cell vs Ewalder.jl
    lat3 = [8.0 0.3 0.1; 0.2 7.5 0.4; 0.1 0.2 9.0]
    pos3 = [lat3 * [0.11 + 0.13 * sin(i), 0.17 + 0.11 * cos(2i), 0.23 + 0.09 * sin(3i)] for i in 1:6]
    μ3 = [SVector{3, Float64}(0.02 * sin(1.3i), 0.015 * cos(0.7i), 0.01 * sin(0.9i)) for i in 1:6]
    E3 = Hamster.ewald_dipole_field(pos3, μ3, lat3; rcut=6.0, alpha=0.6, mesh_spacing=0.25)
    Vec3 = SVector{3, Float64}
    sys3 = Ewalder.System(; latvecs=SVector{3, Vec3}(Tuple.(eachcol(lat3))), pos=[Vec3(r...) for r in pos3])
    h = 1e-6
    E3_ref = [begin
        e = zero(Vec3)
        for c in 1:3
            ec = Vec3(c == 1, c == 2, c == 3)
            μp = [i == k ? μ3[i] + h * ec : μ3[i] for i in 1:6]
            μm = [i == k ? μ3[i] - h * ec : μ3[i] for i in 1:6]
            e += -Hamster.ke * (Ewalder.energy(sys3; dipoles=μp) - Ewalder.energy(sys3; dipoles=μm)) / (2h) * ec
        end
        e
    end for k in 1:6]
    @test isapprox(E3, E3_ref, rtol=1e-4, atol=1e-8)
    U3 = -0.5 * sum(dot.(μ3, E3))
    @test isapprox(U3, Hamster.ke * Ewalder.energy(sys3; dipoles=μ3), rtol=1e-4)

    # Small-p limit: self-consistent - first order = O(p^2)
    p_small = [0.01275, 0.0075]
    Φ_first(pv) = Hamster.induced_dipole_potentials(pos, q, lat, groups, 2; rcut=10.0, alpha=0.3, mesh_spacing=0.5, method="ewald") * pv
    d(pv) = maximum(abs.(Hamster.self_consistent_dipoles(pos, q, lat, groups, pv; rcut=10.0, alpha=0.3, mesh_spacing=0.5)[2] .- Φ_first(pv)))
    @test 3.5 < d(p_small) / d(p_small ./ 2) < 4.5

    # Clausius-Mossotti: simple cubic lattice of identical polarizable points, long-wavelength charge modulation
    a, p0, q0 = 4.0, 2.0, 0.5
    function screening(n)
        latn = n * a * Matrix(1.0I, 3, 3)
        posn = [SVector{3, Float64}(i * a, j * a, k * a) for i in 0:n-1 for j in 0:n-1 for k in 0:n-1]
        k = 2π / (n * a)
        qn = [q0 * cos(k * r[1]) for r in posn]
        φ0 = Hamster.ewald_sum(posn, qn, latn; rcut=8.0, alpha=0.5, mesh_spacing=0.4).potentials
        _, Φn, _ = Hamster.self_consistent_dipoles(posn, qn, latn, ones(Int, length(posn)), [p0]; rcut=8.0, alpha=0.5,
                                                   mesh_spacing=0.4, dipole_tol=1e-10)
        φ = φ0 .+ Φn
        A(φv) = 2 / length(posn) * sum(φv[i] * cos(k * posn[i][1]) for i in eachindex(posn))
        return A(φ) / A(φ0)
    end
    ns = [8, 10, 12, 14]
    Rs = screening.(ns)
    kas2 = [(2π / n)^2 for n in ns]
    slope = cov(kas2, Rs) / var(kas2)
    R0 = mean(Rs) - slope * mean(kas2)          # extrapolation k -> 0
    x = 4π * p0 / (3 * a^3)
    @test abs(R0 - (1 - x) / (1 + 2x)) < 2e-3    # 1/eps of Clausius-Mossotti, eps = (1 + 2x)/(1 - x)
    @test all(<(1.0), Rs)                        # the dipoles screen the long range

    # Solver: converges, and errors beyond the polarization catastrophe
    _, _, it = Hamster.self_consistent_dipoles(pos, q, lat, groups, p; rcut=10.0, alpha=0.3, dipole_tol=1e-8)
    @test 0 < it ≤ 100
    @test_throws ErrorException Hamster.self_consistent_dipoles(pos, q, lat, groups, [50.0, 50.0]; rcut=10.0, alpha=0.3,
                                                                dipole_maxiter=20)

    # Integration in EwaldOnsites: the total dipole potential is merged into the potentials
    conf_scf = scf_conf(ind=("induced_dipoles", "Ewald", "self_consistent"))
    scf_model = EwaldOnsites([strc], [basis], comm, conf_scf, update=true, write_summary=false)
    @test scf_model.induced_dipoles == "self_consistent"
    @test size(scf_model.dipole_potentials[1], 2) == 0
    φ_raw = Hamster.ewald_sum(pos, q, lat; rcut=10.0, alpha=0.3, mesh_spacing=0.5, method="ewald").potentials
    _, Φ_scf, _ = Hamster.self_consistent_dipoles(pos, q, lat, groups, p; rcut=10.0, alpha=0.3, mesh_spacing=0.5)
    total = φ_raw .+ Φ_scf
    for t in unique(ion_types)
        w = ion_types .== t
        total[w] .-= mean(total[w])
    end
    @test scf_model.potentials[1] ≈ total atol=1e-10
    @test Hamster.site_potentials(scf_model, 1) == scf_model.potentials[1]
    Hr = get_hr(scf_model, Hamster.Dense(), 1)
    labels, atoms = Hamster.orbital_labels(strc, basis)
    γ = Hamster.couplings(scf_model); c = scf_model.coupling_per_strc[1]
    expected = [-γ[c[o]] * scf_model.potentials[1][atoms[o]] for o in eachindex(labels)]
    @test diag(Matrix(Hr[Hamster.findR0(strc.Rs)])) ≈ expected

    # Device path: linear in the couplings only, no polarizability gradient
    terms = Hamster.linear_terms(scf_model, 1; soc=false)
    v = Hamster.device_param_values(scf_model)
    @test length(v) == length(scf_model.coupling_labels)
    hr = zeros(size(Hr[Hamster.findR0(strc.Rs)]))
    raw = zeros(length(v))
    G = [randn(ComplexF64, size(H)) for H in Hr]
    for (key, col, val) in zip(terms.keys, terms.cols, terms.vals)
        hr[key[2], key[3]] += val * v[col]
        raw[col] += val * real(G[key[1]][key[2], key[3]])
    end
    @test hr ≈ real(Matrix(Hr[Hamster.findR0(strc.Rs)]))
    reg = Hamster.Regularization(conf, lambda=0.0)
    grad = Hamster.get_model_gradient(scf_model, [1], reg, [G]; soc=false)
    @test all(iszero, grad[length(γ)+1:end]) && any(!iszero, grad[1:length(γ)])
    @test Hamster.get_model_gradient(scf_model, [1], reg, Hamster.RawModelGradient(raw); soc=false) ≈ grad
    θ0 = copy(scf_model.params)
    loss(θ) = (scf_model.params .= θ; real(sum(sum(G[R] .* get_hr(scf_model, Hamster.Dense(), 1)[R]) for R in eachindex(G))))
    fd = [(loss(θ0 .+ 1e-5 .* (eachindex(θ0) .== i)) - loss(θ0 .- 1e-5 .* (eachindex(θ0) .== i))) / 2e-5 for i in eachindex(θ0)]
    scf_model.params .= θ0
    @test grad ≈ fd rtol=1e-6

    # Invalid combinations error
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, scf_conf(ind=("induced_dipoles", "Ewald", "self_consistent"),
        m=("method", "Ewald", "wolf")), write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, scf_conf(ind=("induced_dipoles", "Ewald", "self_consistent"),
        s=("slab_axis", "Ewald", 3)), write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, scf_conf(ind=("induced_dipoles", "Ewald", "self_consistent"),
        cl=("cluster", "Ewald", true)), write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, conf_scf, update_polarizability=true, write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc], [basis], comm, scf_conf(ind=("induced_dipoles", "Ewald", "scf")), write_summary=false)

    # Parameter file: polarizabilities and induced_dipoles round trip through params.dat
    mktempdir() do dir
        cd(dir) do
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf_scf)
            Hamster.write_params(scf_model, conf_scf)
            header = Hamster.read_params("params.dat")[5]
            @test header["ewald_induced_dipoles"] == "self_consistent"
            _, _, _, _, _, _, _, pol_types, pol_values = Hamster.read_params("params.dat")
            @test pol_types == ["Br", "Pb"] && pol_values ≈ [1.5, 2.75]
            new = scf_conf()
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_ewald_induced_dipoles(new) == "self_consistent"
            loaded = EwaldOnsites([strc], [basis], comm, new, write_summary=false)
            @test loaded.induced_dipoles == "self_consistent"
            @test loaded.params ≈ scf_model.params
            @test loaded.potentials == scf_model.potentials
            @test get_hr(loaded, Hamster.Dense(), 1) == get_hr(scf_model, Hamster.Dense(), 1)
            conflict = scf_conf(ind=("induced_dipoles", "Ewald", "first_order"))
            set_value!(conflict, "init_params", "Ewald", "params.dat")
            @test_throws ErrorException Hamster.apply_ewald_settings!(conflict)
            # first-order files have no ewald_induced_dipoles key: nothing is adopted
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf)
            Hamster.write_params(m_default, conf)
            @test !haskey(Hamster.read_params("params.dat")[5], "ewald_induced_dipoles")
            plain = scf_conf()
            set_value!(plain, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(plain)
            @test Hamster.get_ewald_induced_dipoles(plain) == "first_order"
        end
    end
end

@testset "Ewald centering = reference" begin
    function reference_conf(settings...)
        local conf = get_empty_config()
        for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
            set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
        end
        for (key, value) in ["poscar" => joinpath(@__DIR__, "..", "model", "test_files/POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                             "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat"), "verbosity" => 0]
            set_value!(conf, key, value)
        end
        for (key, block, value) in [("method", "Ewald", "wolf"), ("rcut", "Ewald", 10.0), ("alpha", "Ewald", 0.3),
                                    ("centering", "Ewald", "reference"), settings...]
            set_value!(conf, key, block, value)
        end
        return conf
    end
    conf = reference_conf()
    global_conf = reference_conf(("centering", "Ewald", "global"))
    strc = Structure(conf); basis = Basis(strc, conf)
    strc2 = deepcopy(strc)
    for (k, ion) in enumerate(strc2.ions)
        ion.dist = typeof(ion.dist)(0.08 * sin(k), 0.08 * cos(2k), 0.08 * sin(3k))
    end
    positions = reduce(hcat, Hamster.get_ion_positions(strc.ions, apply_distortion=true))
    strc3 = Structure(strc.Rs, 1.02 * positions, Hamster.get_ion_types(strc.ions), 1.02 * strc.lattice, conf)
    basis3 = Basis(strc3, conf)

    # In a fit, the means over the training structures, as for centering = global
    train = EwaldOnsites([strc, strc2], [basis, basis], comm, conf, training=true, write_summary=false)
    @test train.potentials == EwaldOnsites([strc, strc2], [basis, basis], comm, global_conf, write_summary=false).potentials
    @test sort(collect(keys(train.means))) == ["Br", "Cs", "Pb"]
    @test isempty(EwaldOnsites([strc], [basis], comm, reference_conf(("centering", "Ewald", "structure")), write_summary=false).means)

    # A structure gets the same onsites as in the fit, and an expanded cell keeps the shift of its mean potential
    @test EwaldOnsites([strc2], [basis], comm, conf, reference=train.means, write_summary=false).potentials[1] == train.potentials[2]
    @test !(EwaldOnsites([strc2], [basis], comm, global_conf, write_summary=false).potentials[1] ≈ train.potentials[2])
    expanded = EwaldOnsites([strc3], [basis3], comm, conf, reference=train.means, write_summary=false)
    types = expanded.types_per_strc[1]
    @test all(t -> abs(mean(expanded.potentials[1][types .== t])) > 1e-3, unique(types))

    # The validation set of a fit gets the means of the training set
    kw = (tb_model=false, ml_model=false, soc=false, write_summary=false)
    ham_train = EffectiveHamiltonian([strc, strc2], [basis, basis], comm, conf; training=true, kw...)
    ham_val = EffectiveHamiltonian([strc2], [basis], comm, conf; ewald_reference=Hamster.get_ewald_reference(ham_train), kw...)
    @test ham_val.models[1].potentials[1] == train.potentials[2]

    # No means, a missing species, slabs: errors
    @test_throws ErrorException EwaldOnsites([strc2], [basis], comm, conf, write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc2], [basis], comm, conf, reference=Dict("Cs" => 0.0, "Pb" => 0.0), write_summary=false)
    @test_throws ErrorException EwaldOnsites([strc2], [basis], comm, reference_conf(("slab_axis", "Ewald", 3)), training=true,
                                             write_summary=false)

    mktempdir() do dir
        cd(dir) do
            # params.dat: the means and centering = reference, adopted by later runs
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], conf)
            Hamster.write_params(train, conf)
            later = reference_conf(("init_params", "Ewald", "params.dat"))
            delete!(later.blocks["Ewald"], "centering")
            Hamster.apply_ewald_settings!(later)
            @test Hamster.get_ewald_centering(later) == "reference"
            @test EwaldOnsites([strc2], [basis], comm, later, write_summary=false).potentials[1] == train.potentials[2]
            @test_throws ErrorException Hamster.apply_ewald_settings!(reference_conf(("centering", "Ewald", "global"),
                                                                                     ("init_params", "Ewald", "params.dat")))
            # model file
            h5open("model.h5", "w") do file
                Hamster.save_model_parameters(file, train)
            end
            @test Hamster.model_reference_means(reference_conf(("model_file", "Options", "model.h5"))) == train.means

            # a fit with centering = global writes the means but not the centering
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], global_conf)
            Hamster.write_params(EwaldOnsites([strc, strc2], [basis, basis], comm, global_conf, write_summary=false), global_conf)
            @test !haskey(Hamster.read_params("params.dat")[5], "ewald_centering")
            @test EwaldOnsites([strc2], [basis], comm, reference_conf(("init_params", "Ewald", "params.dat")),
                               write_summary=false).potentials[1] == train.potentials[2]

            # summary: the source of the means and their shift
            touch("hamster.out")
            EwaldOnsites([strc3], [basis3], comm, conf, reference=train.means, label="expanded")
            out = read("hamster.out", String)
            @test occursin("(reference of training set)", out)
            @test occursin(r"σ_strc\s+mean\n", out)
        end
    end

    # First-order induced dipoles: one mean per species and dipole column, valid for any polarizabilities
    pol = reference_conf(("polarizability", "Pb", 2.75), ("polarizability", "Br", 1.5))
    train_pol = EwaldOnsites([strc, strc2], [basis, basis], comm, pol, training=true, write_summary=false)
    @test length(train_pol.means) == 9 && haskey(train_pol.means, "Cs_Pb")
    single_pol = EwaldOnsites([strc2], [basis], comm, pol, reference=train_pol.means, write_summary=false)
    @test single_pol.potentials[1] == train_pol.potentials[2]
    @test single_pol.dipole_potentials[1] == train_pol.dipole_potentials[2]
    @test_throws ErrorException EwaldOnsites([strc2], [basis], comm, pol, reference=train.means, write_summary=false)

    # Self-consistent induced dipoles: the means of the total potential
    scf = reference_conf(("method", "Ewald", "ewald"), ("induced_dipoles", "Ewald", "self_consistent"),
                         ("polarizability", "Pb", 2.75), ("polarizability", "Br", 1.5))
    train_scf = EwaldOnsites([strc, strc2], [basis, basis], comm, scf, training=true, write_summary=false)
    @test length(train_scf.means) == 3
    @test EwaldOnsites([strc2], [basis], comm, scf, reference=train_scf.means,
                       write_summary=false).potentials[1] ≈ train_scf.potentials[2] atol=1e-10
end

@testset "Compensation species" begin
    # cubic CsPbBr3 (n × n × n) with one Br removed, slightly distorted
    function perovskite_vacancy(n; a=5.9)
        pos = Vector{Float64}[]; types = UInt8[]; q = Float64[]
        for i in 0:n-1, j in 0:n-1, k in 0:n-1
            o = a .* [i, j, k]
            push!(pos, o .+ a .* [0.5, 0.5, 0.5]); push!(types, 0x37); push!(q, 1.02)
            push!(pos, o); push!(types, 0x52); push!(q, 1.248)
            for d in ([0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5])
                push!(pos, o .+ a .* d); push!(types, 0x23); push!(q, -0.756)
            end
        end
        v = findfirst(==(0x23), types); keep = setdiff(eachindex(pos), [v])
        shifted = [pos[i] .+ 0.03 .* [sin(1.3i), cos(0.7i), sin(2.1i)] for i in keep]
        return shifted, types[keep], q[keep], a * n * Matrix(1.0I, 3, 3), pos[v]
    end
    for n in (2, 3)
        pos, types, q, lat, vacancy = perovskite_vacancy(n)
        Q = sum(q)
        distance(r) = norm(r - vacancy - lat * round.(lat \ (r - vacancy)))
        c = Hamster.local_compensation(pos, types, q, lat; species=[0x52])
        pb = findall(!iszero, c)
        @test length(pb) == 2 && all(==(0x52), types[pb]) && all(distance(pos[i]) < 3.2 for i in pb)
        @test c[pb] ≈ fill(-Q / 2, 2)
        @test Hamster.compensation_charges("local", pos, types, q, lat; species=[0x52]) == c
        # all species (n = 3): the 2 Pb and the 4 Cs next to the vacancy miss one Br each
        c_all = Hamster.local_compensation(pos, types, q, lat)
        n == 3 && @test count(!iszero, c_all) == 6 && c_all[pb] ≈ fill(-Q / 6, 2) && count(==(0x37), types[findall(!iszero, c_all)]) == 4
        @test_throws ErrorException Hamster.local_compensation(pos, types, q, lat; species=[0x2a])
    end

    mktempdir() do dir
        pos, types, q, lat, _ = perovskite_vacancy(3)
        order = vcat(findall(==(0x37), types), findall(==(0x52), types), findall(==(0x23), types))
        open(joinpath(dir, "POSCAR"), "w") do io
            println(io, "CsPbBr3 with a Br vacancy\n1.0")
            foreach(r -> println(io, join(r, " ")), eachrow(lat'))
            println(io, "Cs Pb Br\n", join([count(==(t), types) for t in (0x37, 0x52, 0x23)], " "), "\nCartesian")
            foreach(i -> println(io, join(pos[i], " ")), order)
        end
        function vacancy_conf(; species="Pb", kwargs...)
            local conf = get_empty_config()
            for (element, orbitals, q) in [("Cs", "s", 1.02), ("Pb", "s px py pz", 1.248), ("Br", "px py pz", -0.756)]
                set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
            end
            for (key, value) in ["poscar" => joinpath(dir, "POSCAR"), "load_rllm" => true, "rcut" => 5.5, "verbosity" => 0,
                                 "rllm_file" => joinpath(@__DIR__, "..", "model", "test_files/rllm_cspbbr3.dat")]
                set_value!(conf, key, value)
            end
            for (key, value) in ["method" => "wolf", "rcut" => 8.0, "alpha" => 0.3, "charge_compensation" => "local",
                                 "centering" => "structure"]
                set_value!(conf, key, "Ewald", value)
            end
            isnothing(species) || set_value!(conf, "compensation_species", "Ewald", species)
            for (key, block, value) in values(kwargs); set_value!(conf, key, block, value); end
            return conf
        end
        conf = vacancy_conf()
        strc = Structure(conf); basis = Basis(strc, conf)
        @test Hamster.get_ewald_compensation_species(conf) == ["Pb"]
        model = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)

        # the potentials are those of the effective charges with the compensating charge on the two Pb next to the vacancy
        spos = Hamster.get_ion_positions(strc.ions, apply_distortion=true); stypes = Hamster.get_ion_types(strc.ions)
        sq = Hamster.get_site_charges(strc, conf)[1]
        c = Hamster.local_compensation(Hamster.get_ion_positions(strc.ions, apply_distortion=false), stypes, sq, strc.lattice;
                                       species=[0x52])
        @test count(!iszero, c) == 2
        φ = Hamster.ewald_sum(spos, sq .+ c, strc.lattice; rcut=8.0, alpha=0.3, method="wolf").potentials
        φ .-= [mean(φ[stypes .== t]) for t in stypes]
        @test model.potentials[1] ≈ φ atol=1e-10
        model_all = EwaldOnsites([strc], [basis], comm, vacancy_conf(species=nothing), write_summary=false)
        @test !(model_all.potentials[1] ≈ model.potentials[1])

        cd(dir) do
            write("hamster.out", "")
            EwaldOnsites([strc], [basis], comm, conf)
            @test occursin("on atoms with missing neighbors of Pb", read("hamster.out", String))
        end
        @test_throws ErrorException EwaldOnsites([strc], [basis], comm, vacancy_conf(g=("charge_compensation", "Ewald", "global")),
                                                 write_summary=false)
    end
end
