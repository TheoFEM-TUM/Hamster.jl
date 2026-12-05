@testset "GaAs SOC" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_gaas.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "update", "SOC", true)
    set_value!(conf, "verbosity", 0)

    strc = Structure(conf); basis = Basis(strc, conf)
    eff_ham = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    ks = read_from_file(joinpath(path, "kpoints.dat"))
    Hk = get_hamiltonian(eff_ham, 1, ks)
    Es_nsoc, vs = diagonalize(Hk)

    @test length(eff_ham.models) == 2
    @test size(Es_nsoc, 1) == 16

    _, Es_dft, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_soc"), 16)
    L_nsoc = mean(abs.(Es_nsoc .- Es_dft))

    set_value!(conf, "init_params", "SOC", joinpath(path, "params.dat"))
    eff_ham_soc = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    ks = read_from_file(joinpath(path, "kpoints.dat"))
    Hk_soc = get_hamiltonian(eff_ham_soc, 1, ks)
    Es_soc, vs = diagonalize(Hk_soc)
    L_soc = mean(abs.(Es_soc .- Es_dft))
    @test L_soc < L_nsoc
end

@testset "CsPbBr3 SOC" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))
    # ML model with zero parameters: ml_params.dat has the 8-dimensional data points of an older descriptor
    set_value!(conf, "init_params", "ML", "zeros")
    set_value!(conf, "init_params", "SOC", "zeros")
    set_value!(conf, "verbosity", 0)

    strc = Structure(conf); basis = Basis(strc, conf)
    eff_ham = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    ks, Es_dft, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
    Hk = get_hamiltonian(eff_ham, 1, ks)
    Es_nsoc, vs = diagonalize(Hk)

    @test length(eff_ham.models) == 3

    L_nsoc = mean(abs.(Es_nsoc .- Es_dft[27:54, :]))

    set_value!(conf, "init_params", "SOC", joinpath(path, "params_cspbbr3.dat"))
    eff_ham_soc = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    Hk_soc = get_hamiltonian(eff_ham_soc, 1, ks)
    Es_soc, vs = diagonalize(Hk_soc)
    L_soc = mean(abs.(Es_soc .- Es_dft[27:54, :]))
    @test L_soc < L_nsoc
end

@testset "CsPbBr3 SOC Orbital Order" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))
    # ML model with zero parameters: ml_params.dat has the 8-dimensional data points of an older descriptor
    set_value!(conf, "init_params", "ML", "zeros")
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "init_params", "SOC", joinpath(path, "params_cspbbr3.dat"))

    strc = Structure(conf); basis = Basis(strc, conf)
    eff_ham = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    ks, Es_dft, _ = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))
    Hk_1 = get_hamiltonian(eff_ham, 1, ks)
    Es_1, vs = diagonalize(Hk_1)

    @test length(eff_ham.models) == 3

    set_value!(conf, "orbitals", "Pb", "s py px pz"); set_value!(conf, "orbitals", "Br", "py px pz")
    strc_2 = Structure(conf); basis_2 = Basis(strc_2, conf)
    eff_ham_2 = EffectiveHamiltonian([strc_2], [basis_2], comm, conf, rank=rank, nranks=nranks)
    Hk_2 = get_hamiltonian(eff_ham_2, 1, ks)
    Es_2, vs = diagonalize(Hk_2)

    @test mean(abs.(Es_1 .- Es_2)) < 1e-10
end
@testset "TB gradient with SOC matches finite differences" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    set_value!(conf, "init_params", joinpath(path, "params_cspbbr3.dat"))
    set_value!(conf, "init_params", "SOC", joinpath(path, "params_cspbbr3.dat"))
    set_value!(conf, "verbosity", 0)
    strc = Structure(conf); basis = Basis(strc, conf)
    # Only the TB and SOC models (the gradient of the TB parameters is tested)
    ham = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks, ml_model=false)
    ks = Hamster.read_eigenval(joinpath(path, "EIGENVAL_cspbbr3"))[1][:, 1:4]

    # Linear loss L = Σ w E with different weights for the two states of a Kramers pair (the spin-off-diagonal blocks
    # of dL/dHr do not cancel); dL/dE = w, so the loss functions of the optimizer are not needed
    Es, vs = diagonalize(get_hamiltonian(ham, 1, ks))
    w = sin.(reshape(1:length(Es), size(Es)))
    L() = sum(w .* diagonalize(get_hamiltonian(ham, 1, ks))[1])
    dL_dHr = Hamster.get_loss_gradient_hr(w, vs, ham.Rs[1], ks, ham.sp_mode, ham.sp_iterators[1])
    tb = ham.models[findfirst(m -> m isa TBModel, ham.models)]
    grad = Hamster.get_model_gradient(tb.hs[1], dL_dHr; soc=true)
    for (v, p) in enumerate(tb.params_per_strc[1])
        p0 = tb.params[p]; δ = 1e-5
        tb.params[p] = p0 + δ; L_plus = L()
        tb.params[p] = p0 - δ; L_minus = L()
        tb.params[p] = p0
        @test grad[v] ≈ (L_plus - L_minus) / 2δ atol=1e-7
    end
end

@testset "Frozen SOC parameters get no gradient from the regularization" begin
    path = joinpath(@__DIR__, "test_files/")
    conf = get_config(filename=joinpath(path, "hconf_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_gaas.dat"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "init_params", "SOC", joinpath(path, "params.dat"))
    set_value!(conf, "verbosity", 0)
    strc = Structure(conf); basis = Basis(strc, conf)
    reg = Hamster.Regularization(conf, lambda=0.1)
    for update in (false, true)
        model = Hamster.SOCModel([strc], [basis], comm, conf, update_soc=update)
        @test any(!iszero, Hamster.backward(reg, model.params))
        dL_dHr = [zero(H) for H in Hamster.get_hr(model, Hamster.Dense(), 1)]
        grad_cpu = Hamster.get_model_gradient(model, [1], reg, [dL_dHr])
        grad_dev = Hamster.get_model_gradient(model, [1], reg, Hamster.RawModelGradient(zeros(length(model.params))))
        expected = update ? Hamster.backward(reg, model.params) : zeros(length(model.params))
        @test grad_cpu ≈ expected
        @test grad_dev ≈ expected
    end
end

@testset "SOC parameters from a file with other elements" begin
    mktempdir() do dir
        file = joinpath(dir, "params.dat")
        write(file, "NN1_Ga+Ga_ssσ  2.5\nγ_Ga  0.3\nγ_Pb  1.2\n")
        types = Hamster.element_to_number.(["Ga", "As"])
        # Pb is not in the structures (ignored), As is not in the file (starts from zero, with a warning)
        params = @test_logs (:warn, r"No SOC parameter for As") Hamster.init_soc_params(types, initas=file)
        @test params == [0.3, 0.0]
        @test_logs Hamster.init_soc_params(types, initas=file, warn=false)
        @test Hamster.init_soc_params(types, initas="zeros") == zeros(2)
    end
end
