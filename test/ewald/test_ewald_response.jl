using JLArrays

response_path = joinpath(@__DIR__, "..", "model", "test_files")

function response_test_config(; charge_response="none", method="ewald", rcut=9.0, alpha=0.35, polarizable=false, qeff=true,
                              reference="fit", slab_axis=0, cluster=false)
    conf = get_empty_config()
    for (key, value) in ["poscar" => joinpath(response_path, "POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                         "rllm_file" => joinpath(response_path, "rllm_cspbbr3.dat"), "sp_mode" => true, "verbosity" => 0, "ewald" => true]
        set_value!(conf, key, value)
    end
    for (element, orbitals, q, n) in [("Cs", "s", 1, 0.05), ("Pb", "s px py pz", 2, 2.2), ("Br", "px py pz", -1, 5.9)]
        set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, qeff ? q : 0)
        charge_response == "scc" && reference == "fit" && set_value!(conf, "reference_electrons", element, n)
    end
    for (key, value) in ["method" => method, "rcut" => rcut, "alpha" => alpha, "charge_response" => charge_response,
                         "slab_axis" => slab_axis, "cluster" => cluster, "dipole_tol" => 1e-12, "scc_tol" => 1e-8,
                         "scc_coupling" => 0.3, "scc_klength" => 12.0, "scc_reference" => reference]
        set_value!(conf, key, "Ewald", value)
    end
    if charge_response == "sqe"
        for (key, value) in ["bond_hardness_Pb_Br" => 20.0, "bond_rcut_Pb_Br" => 4.5, "bond_hardness_Cs_Br" => 40.0, "bond_rcut_Cs_Br" => 5.5]
            set_value!(conf, key, "Ewald", value)
        end
    end
    if polarizable
        set_value!(conf, "polarizability", "Pb", 2.5); set_value!(conf, "polarizability", "Br", 1.5)
        set_value!(conf, "induced_dipoles", "Ewald", "self_consistent")
    end
    return conf
end

function response_test_structure()
    conf = response_test_config()
    strc = Structure(conf)
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    return strc, pos, q
end

# full response matrix (charges and dipoles, Gaussian charges of the widths σ): ∂E/∂q = potential, ∂E/∂μ = −field
function response_matrix(op, σ)
    N = length(op.pos); M = zeros(4N, 4N)
    for c in 1:4N
        q = zeros(N); μ = zeros(SVector{3, Float64}, N)
        c ≤ N ? (q[c] = 1) : (μ[(c - N - 1) ÷ 3 + 1] = SVector{3, Float64}(ntuple(d -> d == (c - N - 1) % 3 + 1 ? 1.0 : 0.0, 3)))
        φ = zeros(N); E = zeros(SVector{3, Float64}, N)
        Hamster.response_fields!(φ, E, op, q, μ; gauss=(q, σ))
        M[1:N, c] = φ
        for i in 1:N; M[N+3i-2:N+3i, c] = -E[i]; end
    end
    return M
end

@testset "Response operator" begin
    strc, pos, q = response_test_structure()
    N = length(pos); lat = strc.lattice
    zeroE = zeros(SVector{3, Float64}, N)
    for (method, rc, α, β, κ) in [("ewald", 9.0, 0.35, 0.6, 0.0), ("ewald", 9.0, 0.35, 1.0, 0.1), ("wolf", 11.0, 0.25, 1.0, 0.0),
                                  ("zahn", 11.0, 0.25, 1.0, 0.0)]
        op = Hamster.ResponseOperator(pos, lat; method=method, rcut=rc, alpha=α, long_range_scale=β, kappa=κ)
        φ = zeros(N)
        Hamster.response_fields!(φ, copy(zeroE), op, q, nothing)
        @test φ ≈ Hamster.ewald_sum(pos, q, lat; rcut=rc, alpha=α, method=method, long_range_scale=β, kappa=κ).potentials atol=1e-12
    end

    # self-consistent dipoles without response charges = self_consistent_dipoles
    types = Hamster.get_ion_types(strc.ions)
    groups = [t == 82 ? 1 : t == 35 ? 2 : 0 for t in types]; p = [4.0, 3.0]
    op = Hamster.ResponseOperator(pos, lat; method="ewald", rcut=9.0, alpha=0.35, long_range_scale=0.6)
    cr = Hamster.ChargeResponse(op, ones(N), [g > 0 ? p[g] : 0.0 for g in groups], Hamster.ResponseBond[]; tol=1e-11, maxiter=300)
    φ0 = Hamster.ewald_sum(pos, q, lat; rcut=9.0, alpha=0.35, long_range_scale=0.6).potentials
    E0 = copy(zeroE); Hamster.response_fields!(zeros(N), E0, op, q, nothing)
    x, _, μ, _ = Hamster.solve_response!(cr, φ0, E0)
    μref, Φ, _ = Hamster.self_consistent_dipoles(pos, q, lat, groups, p; rcut=9.0, alpha=0.35, long_range_scale=0.6, dipole_tol=1e-11)
    @test x ≈ Φ atol=1e-9
    @test μ ≈ μref atol=1e-9

    # slab and cluster terms: as slab_potentials and cluster_potentials (Wolf slab: up to a constant, on the height grid)
    for method in ("ewald", "wolf")
        opS = Hamster.ResponseOperator(pos, lat; method=method, rcut=11.0, alpha=0.25, slab_axis=3, slab_scale=0.7)
        opP = Hamster.ResponseOperator(pos, lat; method=method, rcut=11.0, alpha=0.25)
        a = zeros(N); b = zeros(N)
        Hamster.response_fields!(a, copy(zeroE), opS, q, nothing); Hamster.response_fields!(b, copy(zeroE), opP, q, nothing)
        ref = 0.7 .* Hamster.slab_potentials(pos, q, lat, 3; method=method, alpha=0.25)
        d = (a .- b) .- ref
        @test maximum(abs, d .- mean(d)) < 1e-5
    end
    opC = Hamster.ResponseOperator(pos, lat; method="ewald", rcut=9.0, alpha=0.35, long_range_scale=0.5, cluster=true)
    a = zeros(N); b = zeros(N)
    Hamster.response_fields!(a, copy(zeroE), opC, q, nothing); Hamster.response_fields!(b, copy(zeroE), op, q, nothing)
    @test (a .- b) ≈ 0.5 .* Hamster.cluster_potentials(pos, q, lat; method="ewald") .+
                     Hamster.ewald_sum(pos, q, lat; rcut=9.0, alpha=0.35, long_range_scale=0.5).potentials .- b atol=1e-10

    # symmetric and, for the charges, positive definite for all methods and boundary conditions
    σ = [t == 82 ? 1.1 : t == 55 ? 0.9 : 1.3 for t in types]
    for (method, slab, cl, β) in [("ewald", 0, false, 0.6), ("ewald", 3, false, 1.0), ("ewald", 0, true, 0.7), ("wolf", 0, false, 1.0),
                                  ("zahn", 0, false, 1.0), ("wolf", 3, false, 1.0)]
        M = response_matrix(Hamster.ResponseOperator(pos, lat; method=method, rcut=11.0, alpha=0.3, long_range_scale=β,
                                                     slab_axis=slab, cluster=cl), σ)
        @test maximum(abs, M .- M') < 1e-12 * maximum(abs, M)
        @test minimum(eigvals(Symmetric(M[1:N, 1:N]))) > 0
    end

    # field of a charge = −gradient of its potential (Zahn: real-space kernel, finite differences in the position of the charge)
    opZ = Hamster.ResponseOperator(pos, lat; method="zahn", rcut=11.0, alpha=0.25)
    qi = zeros(N); qi[1] = 1.0
    E = copy(zeroE); Hamster.response_fields!(zeros(N), E, opZ, qi, nothing)
    h = 1e-5
    for d in 1:3
        shifted(s) = (p2 = copy(pos); p2[2] = pos[2] .+ s .* [d == c ? h : 0.0 for c in 1:3]; p2)
        φp = zeros(N); φm = zeros(N)
        Hamster.response_fields!(φp, copy(zeroE), Hamster.ResponseOperator(shifted(1), lat; method="zahn", rcut=11.0, alpha=0.25), qi, nothing)
        Hamster.response_fields!(φm, copy(zeroE), Hamster.ResponseOperator(shifted(-1), lat; method="zahn", rcut=11.0, alpha=0.25), qi, nothing)
        @test E[2][d] ≈ -(φp[2] - φm[2]) / (2h) atol=1e-6
    end
end

@testset "Split-charge equilibration" begin
    strc = Structure(response_test_config()); basis = Basis(strc, response_test_config())
    model(conf) = EwaldOnsites([strc], [basis], comm, conf, write_summary=false)
    none = model(response_test_config(polarizable=true))
    sqe = model(response_test_config(charge_response="sqe", polarizable=true))
    @test sqe.charge_response == "sqe" && size(sqe.dipole_potentials[1], 2) == 0
    @test maximum(abs, sqe.potentials[1] .- none.potentials[1]) > 1e-3

    # infinitely hard bonds: no charge transfer, the self-consistent dipoles alone
    stiff = response_test_config(charge_response="sqe", polarizable=true)
    set_value!(stiff, "bond_hardness_Pb_Br", "Ewald", 1e12); set_value!(stiff, "bond_hardness_Cs_Br", "Ewald", 1e12)
    @test model(stiff).potentials[1] ≈ none.potentials[1] atol=1e-8

    # split charges are neutral and follow the bond-length term
    conf = response_test_config(charge_response="sqe")
    pos = Hamster.get_ion_positions(strc.ions, apply_distortion=true)
    q, _ = Hamster.get_site_charges(strc, conf, positions=pos)
    φ0 = Hamster.ewald_sum(pos, q, strc.lattice; rcut=9.0, alpha=0.35).potentials
    _, cr, info = Hamster.response_potentials(strc, conf, pos, q, q, φ0, UInt8[], Float64[]; method="ewald", rcut=9.0, alpha=0.35,
                                              mesh_spacing=0.5, epsilon_inf=1.0, slab_axis=0, slab_scale=1.0, cluster=false,
                                              charge_response="sqe")
    @test info.nbonds == count(b -> true, cr.bonds) && info.nbonds > 0
    _, δq, _, _ = Hamster.solve_response!(cr, φ0, zeros(SVector{3, Float64}, length(pos)))
    @test abs(sum(δq)) < 1e-10
    sloped = response_test_config(charge_response="sqe")
    set_value!(sloped, "bond_slope_Pb_Br", "Ewald", 2.0); set_value!(sloped, "bond_length_Pb_Br", "Ewald", 2.95)
    @test maximum(abs, model(sloped).potentials[1] .- model(response_test_config(charge_response="sqe")).potentials[1]) > 1e-4

    # slabs, clusters, Wolf and Zahn
    for kw in [(method="wolf", rcut=11.0, alpha=0.25, slab_axis=3), (method="zahn", rcut=11.0, alpha=0.25), (cluster=true,),
               (slab_axis=3,)]
        m = model(response_test_config(; charge_response="sqe", polarizable=true, kw...))
        @test all(isfinite, m.potentials[1])
    end

    # settings that exclude each other, and the bond tags in the config check
    first_order = response_test_config(charge_response="sqe", polarizable=true); set_value!(first_order, "induced_dipoles", "Ewald", "first_order")
    @test_throws ErrorException model(first_order)
    @test_throws ErrorException model(response_test_config(charge_response="sqe") |> c -> (delete!(c.blocks["Ewald"], "bond_rcut_pb_br"); c))
    noslope = response_test_config(charge_response="sqe"); set_value!(noslope, "bond_slope_Pb_Br", "Ewald", 1.0)
    @test_throws ErrorException model(noslope)
    @test_throws ErrorException model(response_test_config(charge_response="xyz"))
    @test isempty(filter(m -> occursin("bond_", m), Hamster.check_config_tags(response_test_config(charge_response="sqe"))))
    @test Hamster.bond_tag("bond_hardness_Br_Pb") == ("hardness", "Br", "Pb")
    @test isnothing(Hamster.bond_tag("bond_hardness_Xx_Pb"))
end

@testset "Self-consistent charges" begin
    ks = [0.0 0.5; 0.0 0.0; 0.0 0.25]
    function scc_ham(conf; device=nothing)
        strc = Structure(conf); basis = Basis(strc, conf)
        return EffectiveHamiltonian([strc], [basis], comm, conf, device=device)
    end
    function self_consistency(ham)
        ewald = Hamster.scc_model(ham); sc = ewald.scc[1]
        Hk = get_hamiltonian(ham, 1, sc.ks; scc=false)
        n, _, _ = Hamster.atom_electrons(Hk, zeros(Hamster.hamiltonian_size(Hk)), sc, ewald.scc_settings; spin=2)
        δq = zeros(Hamster.natoms(sc.cr.op)); δq[sc.ions] .= sc.nref .- n
        return maximum(abs, ewald.scc_settings.coupling .* Hamster.charge_potential!(sc.cr, δq)[sc.ions] .- ewald.scc_potentials[1])
    end
    for kw in [(;), (polarizable=true,), (reference="atoms", qeff=false), (method="wolf", rcut=11.0, alpha=0.25, slab_axis=3)]
        ham = scc_ham(response_test_config(; charge_response="scc", kw...))
        Es, _ = diagonalize(get_hamiltonian(ham, 1, ks))
        ewald = Hamster.scc_model(ham)
        @test ewald.scc[1].niter < ewald.scc_settings.maxiter
        @test maximum(abs, ewald.scc_potentials[1]) > 1e-3
        @test self_consistency(ham) < 1e-6
        # converged solution is kept while the parameters do not change
        n = ewald.scc[1].niter; get_hamiltonian(ham, 1, ks); @test ewald.scc[1].niter == n
    end

    # vanishing coupling: no shift
    conf = response_test_config(charge_response="scc"); set_value!(conf, "scc_coupling", "Ewald", 1e-9)
    ham = scc_ham(conf); get_hamiltonian(ham, 1, ks)
    @test maximum(abs, Hamster.scc_model(ham).scc_potentials[1]) < 1e-6

    # Chebyshev electrons with probes that separate all atoms = exact electrons
    ham = scc_ham(response_test_config(charge_response="scc"))
    ewald = Hamster.scc_model(ham); sc = ewald.scc[1]; s = ewald.scc_settings
    Hk = get_hamiltonian(ham, 1, sc.ks; scc=false)
    settings(solver) = Hamster.SCCSettings(s.coupling, s.reference, s.tol, s.maxiter, s.mixing, s.history, s.temperature, solver,
                                           s.exact_max_orbitals, 30.0, 4, s.klength)
    shift = 0.1 .* sin.(1:Hamster.hamiltonian_size(Hk))
    ne, μe, _ = Hamster.atom_electrons(Hk, shift, sc, settings("exact"); spin=2)
    nc, μc, _ = Hamster.atom_electrons(Hk, shift, sc, settings("chebyshev"); spin=2)
    @test sc.probes.ncolors == length(sc.ions)
    @test all(allunique(reduce(vcat, sc.probes.orbitals[blk])) for blk in sc.probes.blocks)
    @test nc ≈ ne atol=1e-7
    @test μc ≈ μe atol=1e-7
    @test sum(ne) ≈ sc.nelec
    colors, _ = Hamster.probe_colors(sc.positions, sc.lattice, 6.0)
    @test all(colors[i] ≠ colors[j] for i in eachindex(colors), j in eachindex(colors)
              if i < j && minimum(norm(sc.positions[i] - sc.positions[j] - sc.lattice * [a, b, c]) for a in -1:1, b in -1:1, c in -1:1) < 6.0)

    # device path (JLArray) = CPU, also for the gradient of the couplings in a fit step
    conf = response_test_config(charge_response="scc", polarizable=true)
    set_value!(conf, "update", "Ewald", true)
    ham_cpu = scc_ham(conf); ham_dev = scc_ham(conf, device=ArrayDevice(JLArray))
    Ec, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks)); Ed, _ = diagonalize(get_hamiltonian(ham_dev, 1, ks))
    @test Ec ≈ Ed atol=1e-8
    @test Hamster.scc_model(ham_cpu).scc_potentials[1] ≈ Hamster.scc_model(ham_dev).scc_potentials[1] atol=1e-8
    loss = Loss(2); reg = Regularization(conf)
    data = Hamster.EigData(ks, Ec .+ 0.1)
    _, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data); _, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
    i = findfirst(m -> m isa EwaldOnsites, ham_cpu.models)
    g_cpu = Hamster.get_model_gradient(ham_cpu.models[i], [1], reg, [Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)]; soc=false)
    g_dev = Hamster.get_model_gradient(ham_dev.models[i], [1], reg,
                                       Hamster.model_gradient_input([Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)], i); soc=false)
    @test g_cpu ≈ g_dev atol=1e-8

    # reference electrons of a fit: species means of the training structures without the self-consistent charges
    conf = response_test_config(charge_response="scc")
    for el in ("Pb", "Cs", "Br"); delete!(conf.blocks[el], "reference_electrons"); end
    ham = scc_ham(conf)
    @test_throws ErrorException get_hamiltonian(ham, 1, ks)
    Hamster.init_scc_reference!(ham, comm, conf)
    ewald = Hamster.scc_model(ham)
    @test sum(ewald.scc[1].nref) ≈ ewald.scc[1].nelec
    @test Hamster.get_reference_electrons(conf, "Pb") ≈ ewald.reference_electrons[0x52]
    @test Hamster.get_scc_reference(ham) == ewald.reference_electrons

    # parameter file: charge response and reference electrons in the header, taken over by a later run
    mktempdir() do dir
        cd(dir) do
            conf = response_test_config(charge_response="scc")
            strc = Structure(conf); basis = Basis(strc, conf)
            Hamster.write_params(Hamster.ParameterLabel[], Float64[], ["Pb"], [0.25], conf)
            Hamster.write_params(EwaldOnsites([strc], [basis], comm, conf, write_summary=false), conf)
            header = Hamster.read_params("params.dat")[5]
            @test header["ewald_charge_response"] == "scc"
            @test parse(Float64, header["ewald_reference_electrons_Pb"]) == 2.2
            new = response_test_config()
            for el in ("Pb", "Cs", "Br"); delete!(new.blocks[el], "reference_electrons"); end
            delete!(new.blocks["Ewald"], "charge_response")
            set_value!(new, "init_params", "Ewald", "params.dat")
            Hamster.apply_ewald_settings!(new)
            @test Hamster.get_ewald_charge_response(new) == "scc"
            @test Hamster.get_reference_electrons(new, "Br") == 5.9
        end
    end
    @test_throws ErrorException scc_ham(response_test_config(charge_response="scc", reference="atoms"))
end

@testset "Charge response in the model summary" begin
    for (response, text) in [("sqe", "split-charge equilibration"), ("scc", "self-consistent charges")]
        conf = response_test_config(charge_response=response, polarizable=true)
        strc = Structure(conf); basis = Basis(strc, conf)
        mktempdir() do dir
            cd(dir) do
                touch("hamster.out")
                EwaldOnsites([strc], [basis], comm, conf)
                summary = read("hamster.out", String)
                @test occursin(text, summary)
                @test occursin("charge widths σ", summary)
                response == "sqe" && @test occursin("Br-Pb κ 20", replace(summary, r"\s+" => " "))
                response == "scc" && @test occursin("reference electrons", summary)
            end
        end
    end
end
