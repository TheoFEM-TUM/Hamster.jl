envsk_path = joinpath(@__DIR__, "..", "model", "test_files")

function envsk_test_config(; features=true)
    conf = get_empty_config()
    for (key, value) in ["poscar" => joinpath(envsk_path, "POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                         "rllm_file" => joinpath(envsk_path, "rllm_cspbbr3.dat"), "verbosity" => 0]
        set_value!(conf, key, value)
    end
    for (element, orbitals) in [("Cs", "s"), ("Pb", "s px py pz"), ("Br", "px py pz")]
        set_value!(conf, "orbitals", element, orbitals)
    end
    set_value!(conf, "method", "ML", "envsk")
    set_value!(conf, "update", "ML", true)
    if features
        for (key, value) in ["envsk_radial" => 5, "envsk_angular" => 2, "envsk_kernel" => 3]
            set_value!(conf, key, "ML", value)
        end
    end
    return conf
end

# Structure of the config (reference) with deterministic displacements, rotated by `rot`
function envsk_test_structure(conf, rot=I(3))
    strc = Structure(conf)
    rs = reduce(hcat, [ion.pos for ion in strc.ions])
    δ = reduce(hcat, [0.1 .* [sin(1.3i), cos(2.1i), sin(0.7i + 1)] for i in eachindex(strc.ions)])
    return Structure(strc.Rs, rot * rs, rot * δ, [ion.type for ion in strc.ions], rot * strc.lattice, conf)
end

function envsk_test_ham(conf, strc=envsk_test_structure(conf); basis=nothing)
    ham = EffectiveHamiltonian([strc], [Basis(strc, conf)], comm, conf, rank=rank, nranks=nranks, write_summary=false,
                               ml_data_points=basis)
    return ham, ham.models[2]
end

envsk_test_params(model) = 0.01 .* sin.(1:length(model.params))
envsk_maxdiff(As, Bs) = maximum(maximum(abs.(A .- B)) for (A, B) in zip(As, Bs))

@testset "EnvSK neighbors and features" begin
    conf = envsk_test_config()
    for rot in (I(3), [cos(0.7) -sin(0.7) 0; sin(0.7) cos(0.7) 0; 0 0 1])
        strc = envsk_test_structure(conf, rot)
        x = [SVector{3, Float64}(ion.pos - ion.dist) for ion in strc.ions]
        nbrs = Hamster.envsk_neighbors(x, strc.lattice, 5.5)
        L = strc.lattice
        brute = [count(norm(x[j] - L * [a, b, c] - x[i]) < 5.5 && !(i == j && a == b == c == 0)
                       for j in eachindex(x), a in -1:1, b in -1:1, c in -1:1) for i in eachindex(x)]
        @test length.(nbrs) == brute
    end
    strc = envsk_test_structure(conf)

    ham, model = envsk_test_ham(conf, strc)
    @test model isa EnvSKModel
    nsp = 3
    @test model.layout[1:3] == [3nsp + nsp * (nsp + 1) ÷ 2, 5, 2 * 2 * nsp]
    @test 0 < model.layout[4] ≤ 3 * 6
    # Radial B-splines are a partition of unity on [rlo, rhi]
    o = model.layout[1]
    @test all(sum(model.strcs[1].Φ[o+1:o+5, :], dims=1) .≈ 1)
    # Crystal field: dipole, quadrupole, s and p monopole (2 radial functions) per species pair; coefficients only where
    # they enter an onsite block (the dipole only for Pb, the only center with s and p orbitals)
    @test model.ncf == 4 * 2 * nsp^2
    @test model.cfidx == sort(unique(model.strcs[1].cf_c))
    dipole_centers = unique((c - 1) ÷ (2nsp) + 1 for c in model.cfidx if c ≤ 2nsp^2)
    @test model.basis.species[dipole_centers] == [82]
    # Weights: no onsite TB parameters, no difference features of Br-Br bonds, kernel features only of their species pair
    U = falses(sum(model.layout), length(model.tb.params)); U[model.uidx] .= true
    labels = string.(model.tb.param_labels)
    @test !any(U[:, [startswith(l, "NN0") for l in labels]])
    BrBr = findfirst(l -> occursin("Br+Br", l) && !startswith(l, "NN0"), labels)
    @test !any(U[nsp+1:2nsp, BrBr]) && any(U[1:nsp, BrBr])
    o = sum(model.layout[1:3])
    @test count(U[o+1:end, BrBr]) == count(m -> model.basis.ktypes[:, m] == [35, 35], axes(model.basis.ktypes, 2))

    # Sparse kernel block: only the kernel points of the species pair of a bond; the bond corrections equal those of the
    # dense feature matrix
    data = model.strcs[1]; nk = model.layout[4]
    Φ = [data.Φ; zeros(nk, data.nbonds)]
    for b in 1:data.nbonds, (t, k) in enumerate(data.kptr[b]:data.kptr[b+1]-1)
        Φ[o + data.kfirst[b] + t - 1, b] = data.kval[k]
    end
    @test length(data.kval) < nk * data.nbonds ÷ 2
    set_params!(model, envsk_test_params(model))
    u = Hamster.envsk_weights(model)[:, model.tb.params_per_strc[1]]
    @test Hamster.envsk_bond_values(model, 1) ≈ transpose(u) * Φ
end

@testset "EnvSK Hamiltonian" begin
    conf = envsk_test_config()
    ham, model = envsk_test_ham(conf)
    @test all(H -> iszero(H), get_hr(model, Hamster.Dense(), 1))
    set_params!(model, envsk_test_params(model))
    Hr = get_hr(model, Hamster.Dense(), 1)
    @test maximum(H -> maximum(abs, H), Hr) > 1e-3
    @test envsk_maxdiff(Matrix.(get_hr(model, Hamster.Sparse(), 1)), Hr) < 1e-14
    k = [0.1, 0.2, 0.3]
    Hk = get_hamiltonian(ham, 1, k)[1]
    @test maximum(abs, Hk - Hk') < 1e-12

    # Covariance: the eigenvalues of the rotated structure are the same (up to the rounding of the angles in the
    # geometry tensor, also without EnvSK)
    rot = [cos(0.7) -sin(0.7) 0; sin(0.7) cos(0.7) 0; 0 0 1] * [1 0 0; 0 cos(0.4) -sin(0.4); 0 sin(0.4) cos(0.4)]
    ham_rot, model_rot = envsk_test_ham(conf, envsk_test_structure(conf, rot), basis=model.basis)
    set_params!(model_rot, envsk_test_params(model))
    E = eigvals(Hermitian(Hk)); E_rot = eigvals(Hermitian(get_hamiltonian(ham_rot, 1, k)[1]))
    set_params!(model, zero(model.params)); E0 = eigvals(Hermitian(get_hamiltonian(ham, 1, k)[1]))
    @test maximum(abs, E - E0) > 1e-3
    @test maximum(abs, E - E_rot) < 1e-4
end

@testset "EnvSK gradients and linear terms" begin
    for soc in (false, true)
        conf = envsk_test_config()
        soc && set_value!(conf, "soc", true)
        ham, model = envsk_test_ham(conf)
        set_params!(model, envsk_test_params(model))
        Hr = get_hr(model, Hamster.Dense(), 1, apply_soc=soc)
        N = size(Hr[1], 1)
        G = [[complex(sin(0.3i + 0.7j + 1.1R), cos(0.2i - 0.5j)) for i in 1:N, j in 1:N] for R in eachindex(Hr)]
        loss(θ) = (set_params!(model, θ); sum(real(sum(G[R] .* get_hr(model, Hamster.Dense(), 1, apply_soc=soc)[R])) for R in eachindex(G)))
        θ = envsk_test_params(model)
        grad = Hamster.get_model_gradient(model, [1], Regularization(0.0, 0.0, 2), [G], soc=soc)
        # Only parameters that enter the Hamiltonian
        @test all(!iszero, grad)
        # The loss is linear in the parameters
        idx = round.(Int, range(1, length(θ), length=12))
        @test grad[idx] ≈ [loss(θ + Float64.(1:length(θ) .== i)) - loss(θ) for i in idx] atol=1e-10
        set_params!(model, θ)

        # Linear terms of the device path
        terms = Hamster.linear_terms(model, 1, soc=soc)
        p = Hamster.structure_param_values(model, 1)
        H_terms = [zeros(ComplexF64, N, N) for _ in eachindex(Hr)]
        g_local = zeros(terms.nparams)
        for (key, c, v) in zip(terms.keys, terms.cols, terms.vals)
            H_terms[key[1]][key[2], key[3]] += v * p[c]
            g_local[c] += real(v * G[key[1]][key[2], key[3]])
        end
        @test envsk_maxdiff(H_terms, Hr) < 1e-14
        @test Hamster.structure_param_gradient(model, 1, g_local) ≈ grad
    end
end

@testset "EnvSK parameter file" begin
    mktempdir() do dir
        conf = envsk_test_config()
        strc = envsk_test_structure(conf)
        ham, model = envsk_test_ham(conf, strc)
        set_params!(model, envsk_test_params(model))
        filename = joinpath(dir, "envsk_params")
        write_params(model, conf, filename=filename)
        @test isfile(filename * ".h5")

        # Settings that are not in the ML block are taken from the file
        conf2 = envsk_test_config(features=false)
        set_value!(conf2, "init_params", "ML", filename * ".h5")
        ham2, model2 = envsk_test_ham(conf2, strc)
        @test Hamster.get_ml_envsk_kernel(conf2) == 3
        @test Hamster.get_ml_envsk_angular(conf2) == 2
        @test model2.basis.kpoints == model.basis.kpoints
        @test envsk_maxdiff(get_hr(model2, Hamster.Dense(), 1), get_hr(model, Hamster.Dense(), 1)) == 0

        # Copy to a model of other structures with the same basis (e.g. the validation set)
        ham3 = EffectiveHamiltonian([strc], [Basis(strc, conf)], comm, conf, rank=rank, nranks=nranks, write_summary=false,
                                    ml_data_points=Hamster.get_ml_data_points(ham, conf))
        copy_params!(ham3.models[2], model)
        @test ham3.models[2].params == model.params

        # Settings that are set and differ raise an error
        conf3 = envsk_test_config()
        set_value!(conf3, "init_params", "ML", filename)
        set_value!(conf3, "envsk_angular", "ML", 3)
        @test_throws "envsk_angular" Hamster.apply_envsk_settings!(conf3)
        set_value!(conf3, "init_params", "ML", "ones")
        @test_throws "starts at zero" Hamster.envsk_parameter_file(conf3)
    end
end

@testset "EnvSK settings" begin
    conf = envsk_test_config(features=false)
    set_value!(conf, "envsk_kernel", "ML", 0)
    @test_throws "envsk_kernel" Hamster.check_envsk_settings(conf)
    conf = envsk_test_config(features=false)
    set_value!(conf, "envsk_radial", "ML", 2)
    @test_throws "at least 4" Hamster.check_envsk_settings(conf)
    conf = envsk_test_config(features=false)
    set_value!(conf, "mode", "ML", "expand")
    @test_throws "expand" Hamster.check_envsk_settings(conf)
    conf = envsk_test_config(features=false)
    set_value!(conf, "npoints", "ML", 10)
    @test_logs (:warn, r"ignores the kernel-model tags npoints") Hamster.check_envsk_settings(conf)
end
