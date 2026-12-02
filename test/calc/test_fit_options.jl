# Options of the fits from the universal training (ML_features branch): primitive-cell systems (pc_weight), energy
# offsets, early stopping, learning rate schedule, fits to data without band edges, the precompile workload.
# The fits are small (GaAs primitive cell or two small systems, a few iterations).
@isdefined(classic_loss!) || include("loss_helpers.jl")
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
    lr(iter, Niter; warmup_ratio=0.0) = Hamster.learning_rate(iter, Niter, lr=0.1, lr_min=0.01, warmup_ratio=warmup_ratio)
    # Without warm-up: cosine decay from lr to lr_min
    @test lr(1, 11) ≈ 0.1 && lr(11, 11) ≈ 0.01 && lr(6, 11) ≈ 0.055
    @test all(diff([lr(i, 11) for i in 1:11]) .< 0)
    # Warm-up during the first 40 % of the iterations: exponential from lr_min / 100 to lr, then the cosine decay
    rates = [lr(i, 10, warmup_ratio=0.4) for i in 1:10]
    @test all(diff(rates[1:4]) .> 0) && rates[1] < 0.01 && rates[4] ≈ 0.1
    @test all(diff(rates[4:end]) .< 0) && rates[end] ≈ 0.01
    # A single iteration uses lr (no division by zero)
    @test lr(1, 1) ≈ 0.1
end

@testset "Systems, offsets and weights of the per-structure losses" begin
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

@testset "Primitive-cell systems (pc_weight)" begin
    # Sampling: _PC systems have one configuration, only with pc_weight; above 100000, only the primitive cells
    conf = get_empty_config()
    set_value!(conf, "train_mode", "Optimizer", "universal")
    kw = (Nconf=2, Nconf_max=3, validate=true, val_ratio=0.0)
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight=0.0)[1] == Int64[]
    @test Hamster.get_config_index_sample("gaas_PC", conf; kw..., pc_weight=2.0)[1] == [1]
    @test length(Hamster.get_config_index_sample("gaas", conf; kw..., pc_weight=2.0)[1]) == 2
    @test Hamster.get_config_index_sample("gaas", conf; kw..., pc_weight=1e6)[1] == Int64[]
    @test Hamster.get_val_config_index_sample("gaas_PC", conf; Nconf=2, Nconf_max=3, validate=true, pc_weight_val=2.0) == [1]
    @test Hamster.get_val_config_index_sample("gaas_PC", conf; Nconf=2, Nconf_max=3, validate=true, pc_weight_val=0.0) == Int64[]

    # A universal fit with a supercell system and its primitive cell
    path = joinpath(@__DIR__, "test_files")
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
            function fit(pc_weight)
                conf = get_config(filename=joinpath(path, "hconf_universal"))
                set_value!(conf, "rllm_file", joinpath(path, "rllm_universal.dat"))
                set_value!(conf, "xdatcar", "Supercell", "strc.h5")
                set_value!(conf, "train_data", "Optimizer", "eig.h5")
                set_value!(conf, "Nconf", "Supercell", 2); set_value!(conf, "Nconf_max", "Supercell", 2)
                set_value!(conf, "pc_weight", "Supercell", pc_weight)
                set_value!(conf, "niter", "Optimizer", 3)
                @test ("gaas_PC" ∈ Hamster.get_systems(conf)) == (pc_weight > 0)
                prof = Hamster.main(comm, conf, rank=rank)
                @test all(isfinite, prof.L_train)
                return h5open(f -> Dict(s => read(f["$s/train_config_inds"]) for s in keys(f) if haskey(f[s], "train_config_inds")),
                              "hamster_out.h5")
            end
            inds = fit(0.0)
            @test !haskey(inds, "gaas_PC") && length(inds["gaas"]) == 2
            inds = fit(1.0)
            @test inds["gaas_PC"] == [1] && length(inds["gaas"]) == 2 && length(inds["cspbbr3"]) == 2
            inds = fit(1e6)                                   # only the primitive cells
            @test inds["gaas_PC"] == [1] && isempty(inds["gaas"]) && isempty(inds["cspbbr3"])
        end
    end
end

@testset "Energy offsets in the fit" begin
    # Reference eigenvalues shifted by 3 eV: with the offset, the shift costs nothing
    mktempdir() do dir
        cd(dir) do
            write_gaas_h5("shifted.h5", shift=3.0)
            function fit(; kwargs...)
                conf = classic_loss!(gaas_test_config(data="shifted.h5", niter=20))
                for (key, value) in kwargs; set_value!(conf, string(key), "Optimizer", value); end
                return Hamster.main(comm, conf, rank=rank)
            end
            no_offset = fit(offset=false)
            with_offset = fit(offset=true, onsite_shift="none")
            @test all(isfinite, with_offset.L_train) && all(isfinite, no_offset.L_train)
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

@testset "Early stopping" begin
    mktempdir() do dir
        cd(dir) do
            eigenval = joinpath(@__DIR__, "test_files", "EIGENVAL_gaas")
            # A learning rate far too large: the validation loss does not improve, the fit stops after the patience
            conf = classic_loss!(gaas_test_config(data=eigenval, niter=30))
            set_value!(conf, "val_data", "Optimizer", eigenval)
            set_value!(conf, "lr", "Optimizer", 50.0)
            set_value!(conf, "early_stopping", "Optimizer", 2)
            set_value!(conf, "restore_best", "Optimizer", true)
            set_value!(conf, "verbosity", 1)
            out = @capture_out begin
                global prof_es = Hamster.main(comm, conf, rank=rank)
            end
            iters = count(i -> !iszero(prof_es.L_train[1, i]), axes(prof_es.L_train, 2))
            @test iters < 30
            @test occursin("Early stopping at iteration $iters", out)
            @test occursin("Restored the parameters of iteration", out)
            @test Hamster.get_val_metric(prof_es, 1, "loss") == prof_es.L_val[1]
            @test_throws ErrorException Hamster.get_val_metric(prof_es, 1, "gap")
        end
    end
end

@testset "Fits to data without band edges" begin
    # EIGENVAL data: no N_VBM, so no band gap; the default loss (offsets, relative weights) runs with wE and wk
    mktempdir() do dir
        cd(dir) do
            prof = Hamster.main(comm, gaas_test_config(data=joinpath(@__DIR__, "test_files", "EIGENVAL_gaas"), niter=3), rank=rank)
            @test all(isfinite, prof.L_train) && all(isfinite, prof.L_train_MAE)
            @test all(isnan, prof.L_train_BG)
        end
    end

    # ML parameter files of an older descriptor (8 dimensions) are a clear error
    mktempdir() do dir
        file = joinpath(dir, "ml_old.dat")
        write(file, "begin unknown\n  rcut = 7.0\nend\n\n0.5 " * join(fill("0.1", 8), " ") * "\n")
        @test_throws r"have 8 dimensions, but the ML descriptor has 9" Hamster.read_ml_params(get_empty_config(), filename=file)
    end
end

@testset "Precompile workload" begin
    # The configurations of the precompile workload run without errors (a failing one would break the precompilation)
    data = joinpath(pkgdir(Hamster), "src", "precompile")
    mktempdir() do dir
        kpoints = [0.0 0.25 0.5; 0.0 0.0 0.5; 0.0 0.25 0.5]
        Hamster.write_precompile_eigenval(joinpath(dir, "EIGENVAL"), 8, kpoints)
        Hamster.write_precompile_md_data(dir, data)
        for (n, text) in enumerate(Hamster.precompile_configs(dir, data))
            run_dir = mkpath(joinpath(dir, "run$n"))
            write(joinpath(run_dir, "hconf"), text)
            ok = cd(run_dir) do
                redirect_stdout(devnull) do
                    Hamster.run_main(comm, get_config(filename=joinpath(run_dir, "hconf")), rank=rank, nranks=nranks)
                end
                true
            end
            @test ok
        end
    end
end
