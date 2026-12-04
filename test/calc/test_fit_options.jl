# Options of the fits from the universal training: learning rate schedule, primitive-cell systems (pc_weight, pc_only),
# energy offsets, the reported loss and the gradient with ls_weight, shuffled batches, fits to data without band edges.
# The fits are small (GaAs primitive cell or two small systems, a few iterations). Early stopping is tested in
# test_optimization.jl, the hyperparameter optimization objective in test_hyperopt.jl.
@isdefined(write_universal_eig_file) || include("universal_helpers.jl")

"""
    gaas_test_config(; data, niter=5)

Config of a fit of the GaAs primitive cell (TB) to the eigenvalue data `data`.
"""
function gaas_test_config(; data, niter=5)
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "sp_mode", false)
    set_value!(conf, "train_data", "Optimizer", data)
    set_value!(conf, "niter", "Optimizer", niter)
    return conf
end

"""
    write_gaas_h5(file; shift=0.0, band_edges=false)

Eigenvalues of the GaAs primitive cell in an HDF5 file (pc mode), shifted by `shift` eV, with the valence band maximum
(`N_VBM = 4`) if `band_edges`.
"""
function write_gaas_h5(file; shift=0.0, band_edges=false)
    ks, Es, _ = Hamster.read_eigenval(joinpath(@__DIR__, "test_files", "EIGENVAL_gaas"))
    h5open(file, "w") do f
        f["kpoints"] = ks; f["eigenvalues"] = reshape(Es .+ shift, size(Es)..., 1)
        band_edges && (f["N_VBM"] = 4)
    end
end

@testset "Learning rate schedule" begin
    lr(iter, Niter; warmup_ratio=0.0, batch_id=1) = Hamster.learning_rate(iter, Niter, lr=0.1, lr_min=0.01,
                                                                          warmup_ratio=warmup_ratio, batch_id=batch_id)
    cosine(m, Niter) = 0.01 + 0.045 * (1 + cos(π * m / Niter))
    # Without warm-up (default), the schedule of main: the rate is updated after every batch, so the first batch of
    # iteration k uses the rate of iteration k - 1 and the others that of iteration k
    @test Hamster.get_warmup_ratio(get_empty_config()) == 0
    @test lr(1, 10) ≈ 0.1
    @test lr(1, 10, batch_id=2) ≈ cosine(1, 10)
    @test lr(6, 10) ≈ cosine(5, 10) && lr(6, 10, batch_id=3) ≈ cosine(6, 10)
    @test lr(10, 10, batch_id=2) ≈ 0.01
    @test all(diff([lr(i, 10) for i in 1:10]) .< 0)
    # Warm-up during the first 40 % of the iterations: exponential from lr_warmup (lr_min / 100) to lr, then the cosine
    # decay, the same for all batches
    rates = [lr(i, 10, warmup_ratio=0.4) for i in 1:10]
    @test all(diff(rates[1:4]) .> 0) && rates[1] < 0.01 && rates[4] ≈ 0.1
    @test all(diff(rates[4:end]) .< 0) && rates[end] ≈ 0.01
    @test lr(5, 10, warmup_ratio=0.4, batch_id=2) == rates[5]
    @test Hamster.learning_rate(0, 10, lr=0.1, lr_min=0.01, warmup_ratio=0.4, lr_start=0.05) ≈ 0.05
    @test Hamster.get_lr_warmup(get_empty_config()) ≈ Hamster.get_lr_min(get_empty_config()) / 100
    # A single iteration uses lr (no division by zero)
    @test lr(1, 1) ≈ 0.1 && lr(1, 1, warmup_ratio=0.5) ≈ 0.1
end

@testset "Defaults of the per-structure fits" begin
    conf = get_empty_config()
    @test !Hamster.get_ls_weight(conf) && !Hamster.get_system_ls_weight(conf)
    @test !Hamster.get_auto_band_weights(conf) && !Hamster.get_auto_kpoint_weights(conf)
    @test Hamster.get_gap_weight(conf) == 1
    @test Hamster.get_val_ratio(conf) == 0
    set_value!(conf, "val_data", "Optimizer", "EIGENVAL")
    @test Hamster.get_validate(conf) && Hamster.get_val_ratio(conf) == 0.2
    @test !Hamster.get_pc_only(get_empty_config()) && !Hamster.get_pc_only_val(get_empty_config())
end

@testset "Systems, offsets and weights of the per-structure losses" begin
    @test Hamster.is_pc_system("CsPbBr3_PC") && !Hamster.is_pc_system("CsPbBr3") && !Hamster.is_pc_system("PC")
    @test Hamster.decide_system("CsPbBr3_PC", "system") == "CsPbBr3"
    @test Hamster.decide_system("CsPbBr3", "system") == "CsPbBr3"
    @test Hamster.decide_system("CsPbBr3", "one") == "one_system"
    @test Hamster.decide_system("CsPbBr3", "individual") == "individual"
    @test Hamster.get_weight_per_structure(Dict("gaas" => [1, 2], "gaas_PC" => [1]), pc_weight=6.0) ==
          Dict("gaas" => 1, "gaas_PC" => 6.0)
    means = Hamster.average_system_offsets([("a", 0.1), ("a", 0.3), ("b", 1.0)], MPI.COMM_SELF)
    @test means["a"] ≈ 0.2 && means["b"] ≈ 1.0

    # The onsite shift moves the diagonal onsite parameters (and the offsets) by the mean offset over the systems
    conf = gaas_test_config(data=joinpath(@__DIR__, "test_files", "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(@__DIR__, "test_files", "params.dat"))
    set_value!(conf, "verbosity", 0)
    strc = Structure(conf); basis = Basis(strc, conf)
    ham = EffectiveHamiltonian([strc], [basis], MPI.COMM_SELF, conf)
    tb = ham.models[1]
    params_0 = copy(tb.params)
    losses = [Loss(1) for _ in 1:3]
    for (l, system, offset) in zip(losses, ("a", "a", "b"), (0.2, 0.2, 0.6)); l.system = system; l.offset = offset; end
    Hamster.shift_onsite_params!(ham, losses, MPI.COMM_SELF, verbosity=0)
    diagonal = [label.nnlabel == 0 && label.overlap_label[3] == 0 for label in tb.param_labels]
    @test any(diagonal)
    @test tb.params[diagonal] ≈ params_0[diagonal] .- 0.4          # mean of the system means 0.2 and 0.6
    @test tb.params[.!diagonal] == params_0[.!diagonal]
    @test [l.offset for l in losses] ≈ [-0.2, -0.2, 0.2]
end

@testset "Reported losses and gradient weights" begin
    # Per system: the mean of the structure losses (pc_weight only weights the total); band gap errors only of the
    # structures with band edges
    prof = HamsterProfiler(3, Niter=2, Nbatch=1)
    Hamster.record_system_losses!(prof.L_train_system, prof.L_train_system_MAE, prof.L_train_system_BG, (1, 2),
                                  ["A_PC", "A", "A"], [1.0, 2.0, 4.0], [0.1, 0.2, 0.3], [NaN, 0.5, 1.5], MPI.COMM_SELF,
                                  shape=size(prof.L_train))
    @test prof.L_train_system["A"][1, 2] ≈ 3 && prof.L_train_system_BG["A"][1, 2] ≈ 1
    @test prof.L_train_system_MAE["A_PC"][1, 2] ≈ 0.1 && isnan(prof.L_train_system_BG["A_PC"][1, 2])
    @test prof.L_train_system["A"][1, 1] == 0
    # In total: weighted with pc_weight, the band gap error only over the structures with band edges
    L, MAE, BG = Hamster.weighted_means([1.0, 2.0, 4.0], [0.1, 0.2, 0.3], [NaN, 0.5, 1.5], [2.0, 1.0, 1.0], 4.0, MPI.COMM_SELF)
    @test L ≈ 2 && MAE ≈ 0.175 && BG ≈ 1
    @test isnan(Hamster.weighted_means([1.0], [0.1], [NaN], [1.0], 1.0, MPI.COMM_SELF)[3])
    # The loss with the structure weights of system_ls_weight (normalized by the summed pc_weight), MAE and BG without
    L, MAE, BG = Hamster.weighted_means([1.0, 2.0, 4.0], [0.1, 0.2, 0.3], [NaN, 0.5, 1.5], [2.0, 1.0, 1.0], 4.0, MPI.COMM_SELF,
                                        loss_weights=[1.0, 1.0, 2.0])
    @test L ≈ 2.75 && MAE ≈ 0.175 && BG ≈ 1

    # With ls_weight, the gradient is that of the loss with the relative error weights held fixed (finite differences)
    Nε, Nk = 4, 6
    y, ŷ = rand(Nε, Nk), rand(Nε, Nk)
    wE, wk = rand(Nε) .+ 0.5, rand(Nk) .+ 0.5
    for n in (1, 2)
        l = Loss(copy(wE), copy(wk), n, 0.0, false, 1.0, "A", 0, 0.0, 1.0; ls_weight=true)
        w = Hamster.error_weights(l, abs.(y - ŷ))
        frozen(y′) = wE' * (abs.(y′ - ŷ) .^ n .* w) * wk / (sum(wE) * sum(wk))
        @test Hamster.forward(l, y, ŷ) ≈ frozen(y)
        @test Hamster.backward(l, y, ŷ) ≈ FiniteDiff.finite_difference_gradient(frozen, y)
        # The reported loss is the minimized one, with the error weights
        @test Hamster.forward(y, l, Hamster.EigData(rand(3, Nk), ŷ))[1] ≈ frozen(y)
    end
end

@testset "Finite-difference gradient of the TB parameters" begin
    # Without ls_weight, the gradient of the fit is the derivative of the reported loss (MSE, offsets on)
    conf = gaas_test_config(data=joinpath(@__DIR__, "test_files", "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(@__DIR__, "test_files", "params.dat"))
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "offset", "Optimizer", true)
    strc = Structure(conf); basis = Basis(strc, conf)
    ham = EffectiveHamiltonian([strc], [basis], MPI.COMM_SELF, conf)
    # Generic k-points (no degenerate eigenvalues, whose derivatives are not defined) and noisy reference eigenvalues
    ks = [0.1 0.3 0.45; 0.2 0.1 0.15; 0.05 0.4 0.3]
    Es, _ = diagonalize(get_hamiltonian(ham, 1, ks))
    data = Hamster.EigData(ks, Es .+ 0.1 .* randn(size(Es)))
    loss = Hamster.Losses([size(Es, 1)], [size(Es, 2)], [0], [0], [1], [""], conf, loss="MSE")[1]
    loss.offset = 0.3                                   # a fixed (system) offset, as in the steps after offset_step
    _, cache = Hamster.forward(ham, 1, loss, data)
    dL_dHr = Hamster.backward(ham, 1, loss, data, cache)
    tb = ham.models[1]
    grad = Hamster.get_model_gradient(tb, [1], Hamster.Regularization(0.0, 0.0, 2), [dL_dHr])
    params = get_params(tb)
    for p in unique(round.(Int64, range(1, length(params), length=5)))
        p0 = params[p]; δ = 1e-6
        params[p] = p0 + δ; L_plus = Hamster.forward(ham, 1, loss, data)[1]
        params[p] = p0 - δ; L_minus = Hamster.forward(ham, 1, loss, data)[1]
        params[p] = p0
        @test grad[p] ≈ (L_plus - L_minus) / 2δ atol=1e-6
    end
end

@testset "Primitive-cell systems (pc_weight, pc_only)" begin
    # Sampling: _PC systems have one configuration, only with pc_weight or pc_only; pc_only leaves out the supercells
    conf = get_empty_config()
    set_value!(conf, "train_mode", "Optimizer", "universal")
    kw = (Nconf=2, Nconf_max=3, validate=true, val_ratio=0.0)
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight=0.0)[1] == Int64[]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight=2.0)[1] == [1]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_only=true)[1] == [1]
    @test length(Hamster.get_config_index_sample("gaas", conf; kw..., pc_weight=2.0)[1]) == 2
    @test length(Hamster.get_config_index_sample("gaas", conf; kw..., pc_weight=1e6)[1]) == 2   # no sentinel any more
    @test Hamster.get_config_index_sample("gaas", conf; kw..., pc_only=true)[1] == Int64[]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight_val=2.0)[2] == [1]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight_val=0.0)[2] == Int64[]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_only_val=true)[2] == [1]
    # The old sentinel is reported
    set_value!(conf, "pc_weight", "Supercell", 1e6)
    @test_logs (:warn, r"pc_only = true") Hamster.warn_pc_weight_sentinel(conf)
    set_value!(conf, "pc_only", "Supercell", true)
    @test_logs Hamster.warn_pc_weight_sentinel(conf)

    # A universal fit with a supercell system and its primitive cell
    mktempdir() do dir
        cd(dir) do
            write_universal_strc_file_configs("strc.h5", nconf=2)
            write_universal_eig_file("eig.h5", nconf=2, band_edges=true)
            # gaas_PC: the primitive cell of gaas (one configuration)
            for (file, keys) in (("strc.h5", ("rs_atom", "configs", "lattice", "atom_types")), ("eig.h5", ("kpoints", "eigenvalues", "N_VBM")))
                h5open(file, "r+") do f
                    g = create_group(f, "gaas_PC")
                    for key in keys
                        value = read(f["gaas/$key"])
                        g[key] = key ∈ ("configs", "eigenvalues") ? value[:, :, 1:1] : value
                    end
                end
            end
            function fit(; pc_weight=0.0, pc_only=false)
                conf = universal_fit_config("strc.h5", "eig.h5")
                set_value!(conf, "pc_weight", "Supercell", pc_weight)
                set_value!(conf, "pc_only", "Supercell", pc_only)
                @test ("gaas_PC" ∈ Hamster.get_systems(conf)) == (pc_weight > 0 || pc_only)
                prof = Hamster.main(comm, conf, rank=rank)
                @test all(isfinite, prof.L_train) && all(isfinite, prof.L_train_BG)
                return h5open(f -> Dict(s => read(f["$s/train_config_inds"]) for s in keys(f) if haskey(f[s], "train_config_inds")),
                              "hamster_out.h5")
            end
            inds = fit()
            @test !haskey(inds, "gaas_PC") && length(inds["gaas"]) == 2
            inds = fit(pc_weight=1.0)
            @test inds["gaas_PC"] == [1] && length(inds["gaas"]) == 2 && length(inds["cspbbr3"]) == 2
            inds = fit(pc_only=true)                                # only the primitive cells
            @test inds["gaas_PC"] == [1] && isempty(inds["gaas"]) && isempty(inds["cspbbr3"])
        end
    end
end

@testset "Shuffled batches" begin
    mktempdir() do dir
        cd(dir) do
            write_universal_strc_file_configs("strc.h5", nconf=2)
            write_universal_eig_file("eig.h5", nconf=2)
            fit(shuffle) = Hamster.main(comm, universal_fit_config("strc.h5", "eig.h5", nbatch=2, shuffle=shuffle), rank=rank)
            ordered, shuffled = fit(false), fit(true)
            @test size(shuffled.L_train) == (2, 3) && all(isfinite, shuffled.L_train)
            # The same structures in every iteration, only the batches differ: the same loss before the first update
            @test sum(shuffled.L_train[:, 1]) ≈ sum(ordered.L_train[:, 1]) rtol=0.5
            # Reproducible with the seed
            @test fit(true).L_train ≈ shuffled.L_train
        end
    end
end

@testset "Energy offsets in the fit" begin
    # Reference eigenvalues shifted by 3 eV: with the offset, the shift costs nothing
    mktempdir() do dir
        cd(dir) do
            write_gaas_h5("shifted.h5", shift=3.0)
            function fit(; kwargs...)
                conf = gaas_test_config(data="shifted.h5", niter=10)
                for (key, value) in kwargs; set_value!(conf, string(key), "Optimizer", value); end
                return Hamster.main(comm, conf, rank=rank)
            end
            no_offset = fit(offset=false)
            with_offset = fit(offset=true, onsite_shift="none")
            @test all(isfinite, with_offset.L_train) && all(isfinite, no_offset.L_train)
            # onsite_shift = end: the same fit, the onsite parameters shifted once after it; verbosity 2 prints the steps
            params_none = Hamster.read_params("params.dat")[2]
            conf = gaas_test_config(data="shifted.h5", niter=10)
            set_value!(conf, "offset", "Optimizer", true); set_value!(conf, "onsite_shift", "Optimizer", "end")
            set_value!(conf, "verbosity", 2)
            shifted_end = Ref{Any}()
            out = @capture_out shifted_end[] = Hamster.main(comm, conf, rank=rank)
            @test shifted_end[].L_train ≈ with_offset.L_train
            @test Hamster.read_params("params.dat")[2] ≠ params_none
            @test occursin("Learning rate:", out) && occursin("Forward time:", out) && occursin("Onsite shift:", out)
            @test mean(with_offset.L_train[:, end]) < mean(no_offset.L_train[:, end])
            # The onsite shift moves the TB spectrum onto the reference (without changing the loss of the shifted errors)
            shifted = fit(offset=true, onsite_shift="step")
            @test mean(shifted.L_train[:, end]) < mean(no_offset.L_train[:, end])
            # One offset per structure, recomputed in every evaluation; offsets frozen after the first iteration
            @test all(isfinite, fit(offset=true, offset_mode="individual").L_train)
            @test all(isfinite, fit(offset=true, offset_step=1).L_train)
        end
    end
end

@testset "Fits to data with and without band edges" begin
    mktempdir() do dir
        cd(dir) do
            # EIGENVAL data: no N_VBM, so no band gap error
            prof = Hamster.main(comm, gaas_test_config(data=joinpath(@__DIR__, "test_files", "EIGENVAL_gaas"), niter=3), rank=rank)
            @test all(isfinite, prof.L_train) && all(isfinite, prof.L_train_MAE)
            @test all(isnan, prof.L_train_BG)
            # With N_VBM, the band gap error is recorded; ls_weight and system_ls_weight weight the loss, not the
            # eigenvalues, so the MAE and band gap error of the first step (before any update) are the same
            write_gaas_h5("edges.h5", band_edges=true)
            fit(weighted) = Hamster.main(comm, begin
                conf = gaas_test_config(data="edges.h5", niter=2)
                set_value!(conf, "init_params", joinpath(@__DIR__, "test_files", "params.dat"))
                set_value!(conf, "ls_weight", "Optimizer", weighted)
                set_value!(conf, "system_ls_weight", "Optimizer", weighted)
                conf
            end, rank=rank)
            plain, weighted = fit(false), fit(true)
            @test all(isfinite, plain.L_train_BG)
            @test plain.L_train_MAE[1, 1] ≈ weighted.L_train_MAE[1, 1]
            @test !(plain.L_train[1, 1] ≈ weighted.L_train[1, 1])           # the reported loss includes the weights
            @test plain.L_train_BG[1, 1] ≈ weighted.L_train_BG[1, 1]
        end
    end
end

@testset "Training indices of a system with fewer structures than requested (reindex)" begin
    mktempdir() do dir
        cd(dir) do
            conf = gaas_test_config(data="unused.h5")
            set_value!(conf, "verbosity", 0)
            # pc mode has one structure: the requested indices 1:3 become 1:1 with reindex, else they are kept
            local_inds = Dict("" => [1, 2, 3])
            _, strcs, bases = Hamster.build_hamiltonian(conf, comm, local_inds, mode="pc", reindex=true, write_summary=false)
            @test length(strcs) == length(bases) == 1 && local_inds[""] == [1]
            local_inds = Dict("" => [1, 2, 3])
            Hamster.build_hamiltonian(conf, comm, local_inds, mode="pc", write_summary=false)
            @test local_inds[""] == [1, 2, 3]
        end
    end
end
