using JLArrays
@isdefined(chebyshev_test_matrix) || include(joinpath(@__DIR__, "..", "model", "chebyshev_helpers.jl"))

device_path = joinpath(@__DIR__, "..", "calc", "test_files")
device_soc_path = joinpath(@__DIR__, "..", "soc", "test_files")

function get_device_test_config(; sp_mode=false, sp_diag=false, sim_mat=false)
    conf = get_config(filename=joinpath(device_path, "hconf_ml"))
    set_value!(conf, "poscar", joinpath(device_path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(device_path, "rllm.dat"))
    set_value!(conf, "init_params", joinpath(device_path, "params.dat"))
    set_value!(conf, "init_params", "ML", "rand")
    set_value!(conf, "update", "ML", true)
    set_value!(conf, "update_tb", "Optimizer", true)
    set_value!(conf, "sp_mode", sp_mode)
    set_value!(conf, "sp_diag", sp_diag)
    set_value!(conf, "sim_mat", "ML", sim_mat)
    return conf
end

function get_soc_device_test_config()
    conf = get_config(filename=joinpath(device_soc_path, "hconf_gaas"))
    set_value!(conf, "rllm_file", joinpath(device_soc_path, "rllm_gaas.dat"))
    set_value!(conf, "poscar", joinpath(device_soc_path, "POSCAR_gaas"))
    set_value!(conf, "init_params", joinpath(device_soc_path, "params.dat"))
    set_value!(conf, "init_params", "SOC", joinpath(device_soc_path, "params.dat"))
    set_value!(conf, "update", "SOC", true)
    set_value!(conf, "verbosity", 0)
    return conf
end

# Build the CPU reference and device Hamiltonians for the same structure. Seeding before each construction
# ensures that both models sample the same ML data points and random ML parameters.
function get_device_test_hams(conf, device)
    strc = Structure(conf); basis = Basis(strc, conf)
    Hamster.Random.seed!(1234)
    ham_cpu = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks)
    Hamster.Random.seed!(1234)
    ham_dev = EffectiveHamiltonian([strc], [basis], comm, conf, rank=rank, nranks=nranks, device=device)
    return ham_cpu, ham_dev
end

# Dense real-space Hamiltonian from the device entries
function get_dense_device_hr(ham, index)
    ctx = ham.device_ctx; lmap = ctx.maps[index]
    hr = Array(Hamster.get_device_hr(lmap, Hamster.device_params(ham, ctx)))
    I, J, Ridx = Array(lmap.I), Array(lmap.J), Array(lmap.Ridx)
    Hr = [zeros(ComplexF64, lmap.Nε, lmap.Nε) for _ in 1:lmap.NR]
    for e in eachindex(hr)
        Hr[Ridx[e]][I[e], J[e]] += hr[e]
    end
    return Hr
end

maxdiff(As, Bs) = maximum(maximum(abs.(A .- B)) for (A, B) in zip(As, Bs))

function get_device_loss(ham, index, loss, data)
    return Hamster.forward(ham, index, loss, data)[1]
end

# Generic k-points without degenerate eigenvalues, such that eigenvalue gradients are well-defined
ks_device_test = [0.1 0.3 0.45; 0.2 0.1 0.15; 0.05 0.4 0.3]

@testset "Device linear map reproduces Hr and Hk" begin
    for (sp_mode, sim_mat) in [(false, false), (true, false), (true, true)], device in [ArrayDevice(Array), ArrayDevice(JLArray)]
        conf = get_device_test_config(sp_mode=sp_mode, sim_mat=sim_mat)
        ham_cpu, ham_dev = get_device_test_hams(conf, device)
        @test ham_dev.device_ctx isa Hamster.DeviceContext
        @test isnothing(ham_cpu.device_ctx)

        Hr_cpu = Matrix.(get_hr(ham_cpu, 1))
        Hr_dev = get_dense_device_hr(ham_dev, 1)
        @test maxdiff(Hr_cpu, Hr_dev) < 1e-10

        Hk_cpu = Matrix.(get_hamiltonian(ham_cpu, 1, ks_device_test))
        Hk_dev = get_hamiltonian(ham_dev, 1, ks_device_test)
        @test Hk_dev isa Hamster.DeviceHk
        @test Hamster.hamiltonian_dim(Hk_dev) == size(Hk_cpu[1], 1)
        @test maxdiff(Hk_cpu, Hamster.host_hamiltonians(Hk_dev)) < 1e-10
        @test maxdiff(Hk_cpu, [Array(Hamster.densify(Hk_dev))[:, :, k] for k in 1:3]) < 1e-10

        Es_cpu, _ = diagonalize(Hk_cpu)
        Es_dev, vs_dev = diagonalize(Hk_dev)
        @test Es_cpu ≈ Es_dev atol=1e-8
        @test vs_dev isa Array{ComplexF64, 3}
    end
end

@testset "Device gradients match CPU gradients" begin
    for sim_mat in [false, true], device in [ArrayDevice(Array), ArrayDevice(JLArray)]
        conf = get_device_test_config(sp_mode=true, sim_mat=sim_mat)
        ham_cpu, ham_dev = get_device_test_hams(conf, device)
        loss = Loss(2); reg = Regularization(conf)

        Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
        data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))

        L_cpu, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data)
        L_dev, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
        @test L_cpu ≈ L_dev

        dL_dHr = Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)
        g_dev = Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)
        @test g_dev isa Hamster.DeviceParamGradient
        for (model_index, model) in enumerate(ham_cpu.models)
            grad_cpu = Hamster.get_model_gradient(model, [1], reg, [dL_dHr])
            grad_dev = Hamster.get_model_gradient(ham_dev.models[model_index], [1], reg, Hamster.model_gradient_input([g_dev], model_index))
            @test grad_cpu ≈ grad_dev atol=1e-8
        end
    end
end

@testset "Device loss and gradients with weights of the data match CPU" begin
    conf = get_device_test_config(sp_mode=true, sim_mat=false)
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    loss = Loss(2); reg = Regularization(conf)
    Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
    W = reshape(collect(range(0.0, 2.0, length=length(Es))), size(Es))
    data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* reshape(cos.(1:length(Es)), size(Es)), W)
    L_cpu, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data)
    L_dev, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
    @test L_cpu ≈ L_dev
    @test !(L_cpu ≈ Hamster.forward(ham_cpu, 1, loss, Hamster.EigData(ks_device_test, data.Es))[1])
    dL_dHr = Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)
    g_dev = Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)
    for (model_index, model) in enumerate(ham_cpu.models)
        grad_cpu = Hamster.get_model_gradient(model, [1], reg, [dL_dHr])
        grad_dev = Hamster.get_model_gradient(ham_dev.models[model_index], [1], reg, Hamster.model_gradient_input([g_dev], model_index))
        @test grad_cpu ≈ grad_dev atol=1e-8
    end
end

@testset "Device loss and gradients with energy offset match CPU" begin
    conf = get_device_test_config(sp_mode=true, sim_mat=false)
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    reg = Regularization(conf)
    Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
    data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))
    data_shifted = Hamster.EigData(ks_device_test, data.Es .+ 2.0)

    # offset_mode = system: the stored per-system offset is subtracted on the device as on the CPU
    # Per-structure loss: (wE, wk, n, offset, offset_flag, pc_weight, system, N_VBM, min_delta, gap_weight)
    loss = Loss(ones(size(Es, 1)), ones(size(Es, 2)), 1, 0.7, true, 1.0, "system", 0, 0.0, 1.0; ls_weight=false)
    L_cpu, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data)
    L_dev, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
    @test L_cpu ≈ L_dev
    dL_dHr = Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)
    g_dev = Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)
    for (model_index, model) in enumerate(ham_cpu.models)
        grad_cpu = Hamster.get_model_gradient(model, [1], reg, [dL_dHr])
        grad_dev = Hamster.get_model_gradient(ham_dev.models[model_index], [1], reg, Hamster.model_gradient_input([g_dev], model_index))
        @test grad_cpu ≈ grad_dev atol=1e-8
    end

    # offset_mode = individual: a constant shift of the reference eigenvalues costs nothing on the device either
    loss_ind = Loss(ones(size(Es, 1)), ones(size(Es, 2)), 1, 0.0, true, 1.0, "individual", 0, 0.0, 1.0; ls_weight=false)
    @test Hamster.forward(ham_dev, 1, loss_ind, data_shifted)[1] ≈ Hamster.forward(ham_dev, 1, loss_ind, data)[1]
    @test Hamster.forward(ham_cpu, 1, loss_ind, data_shifted)[1] ≈ Hamster.forward(ham_cpu, 1, loss_ind, data)[1]
end

@testset "Device gradient of the Ewald coupling matches CPU" begin
    # Distorted CsPbBr3 cell (inequivalent Br sites, so that the centered potentials do not vanish), TB + Ewald
    path = joinpath(@__DIR__, "..", "model", "test_files")
    conf = get_empty_config()
    for (key, value) in ["poscar" => joinpath(path, "POSCAR_cspbbr3_distorted"), "load_rllm" => true, "rcut" => 5.5,
                         "rllm_file" => joinpath(path, "rllm_cspbbr3.dat"), "sp_mode" => true, "verbosity" => 0, "ewald" => true]
        set_value!(conf, key, value)
    end
    for (element, orbitals, q) in [("Cs", "s", 1), ("Pb", "s px py pz", 2), ("Br", "px py pz", -1)]
        set_value!(conf, "orbitals", element, orbitals); set_value!(conf, "qeff", element, q)
    end
    set_value!(conf, "update", "Ewald", true)
    set_value!(conf, "charge_scale", "Br", 0.7)
    for polarizable in (false, true)
        if polarizable
            for (key, value) in ["method" => "wolf", "rcut" => 8.0, "alpha" => 0.3]; set_value!(conf, key, "Ewald", value); end
            set_value!(conf, "polarizability", "Pb", 2.5); set_value!(conf, "polarizability", "Br", 1.5)
            set_value!(conf, "charge_scale_p", "Pb", 0.4); set_value!(conf, "coupling", "Ewald", "orbital")
            set_value!(conf, "update_polarizability", "Ewald", true)
        end
        ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
        @test maxdiff(Matrix.(get_hr(ham_cpu, 1)), get_dense_device_hr(ham_dev, 1)) < 1e-10
        loss = Loss(2); reg = Regularization(conf)
        Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
        data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))
        _, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data)
        _, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
        dL_dHr = Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)
        g_dev = Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)
        i = findfirst(m -> m isa EwaldOnsites, ham_cpu.models)
        @test length(ham_cpu.models[i].pol_labels) == (polarizable ? 2 : 0)
        grad_cpu = Hamster.get_model_gradient(ham_cpu.models[i], [1], reg, [dL_dHr]; soc=ham_cpu.soc)
        grad_dev = Hamster.get_model_gradient(ham_dev.models[i], [1], reg, Hamster.model_gradient_input([g_dev], i); soc=ham_dev.soc)
        @test all(!iszero, grad_cpu)
        @test grad_cpu ≈ grad_dev atol=1e-8
    end

    # Self-consistent induced dipoles (method = ewald): shifts linear in the couplings only (no p gradient), device matches CPU
    for (key, value) in ["method" => "ewald", "rcut" => 10.0, "alpha" => 0.3, "induced_dipoles" => "self_consistent"]
        set_value!(conf, key, "Ewald", value)
    end
    set_value!(conf, "update_polarizability", "Ewald", false)
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    @test maxdiff(Matrix.(get_hr(ham_cpu, 1)), get_dense_device_hr(ham_dev, 1)) < 1e-10
    i = findfirst(m -> m isa EwaldOnsites, ham_cpu.models)
    @test ham_cpu.models[i].induced_dipoles == "self_consistent" && size(ham_cpu.models[i].dipole_potentials[1], 2) == 0
    loss = Loss(2); reg = Regularization(conf)
    Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
    data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))
    _, cache_cpu = Hamster.forward(ham_cpu, 1, loss, data)
    _, cache_dev = Hamster.forward(ham_dev, 1, loss, data)
    dL_dHr = Hamster.backward(ham_cpu, 1, loss, data, cache_cpu, conf)
    g_dev = Hamster.backward(ham_dev, 1, loss, data, cache_dev, conf)
    grad_cpu = Hamster.get_model_gradient(ham_cpu.models[i], [1], reg, [dL_dHr]; soc=ham_cpu.soc)
    grad_dev = Hamster.get_model_gradient(ham_dev.models[i], [1], reg, Hamster.model_gradient_input([g_dev], i); soc=ham_dev.soc)
    nc = length(ham_cpu.models[i].coupling_labels)
    @test all(!iszero, grad_cpu[1:nc]) && all(iszero, grad_cpu[nc+1:end])
    @test grad_cpu ≈ grad_dev atol=1e-8
end

@testset "Device gradients with SOC match finite differences" begin
    conf = get_soc_device_test_config()
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    @test maxdiff(Matrix.(get_hr(ham_cpu, 1)), get_dense_device_hr(ham_dev, 1)) < 1e-10

    loss = Loss(2)
    Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
    data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))
    _, cache = Hamster.forward(ham_dev, 1, loss, data)
    g_dev = Hamster.backward(ham_dev, 1, loss, data, cache)

    for (model_index, model) in enumerate(ham_dev.models)
        params = get_params(model)
        for p in unique(round.(Int64, range(1, length(params), length=4)))
            p0 = params[p]; δ = 1e-6
            params[p] = p0 + δ; L_plus = get_device_loss(ham_dev, 1, loss, data)
            params[p] = p0 - δ; L_minus = get_device_loss(ham_dev, 1, loss, data)
            params[p] = p0
            @test g_dev.grads[model_index][p] ≈ (L_plus - L_minus) / 2δ atol=1e-5
        end
    end
end

@testset "Device sparse diagonalization" begin
    for method in ["krylov-schur", "chebyshev"]
        conf = get_device_test_config(sp_mode=true, sp_diag=true)
        set_value!(conf, "neig", 4)
        set_value!(conf, "eig_target", 0.5)
        set_value!(conf, "eigsolver", method)
        ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))

        Hk_cpu = get_hamiltonian(ham_cpu, 1, ks_device_test)
        Es_full, _ = diagonalize(Matrix.(Hk_cpu))
        Hk_dev = get_hamiltonian(ham_dev, 1, ks_device_test)
        @test Hamster.host_hamiltonians(Hk_dev) isa Vector{<:SparseMatrixCSC}
        Es_dev, vs_dev = diagonalize(Hk_dev, Neig=4, target=0.5, method=method)
        for k in axes(Es_full, 2)
            Es_closest = sort(Es_full[sortperm(abs.(Es_full[:, k] .- 0.5))[1:4], k])
            @test Es_dev[:, k] ≈ Es_closest atol=1e-6
            @test norm(Hk_cpu[k] * vs_dev[:, :, k] .- transpose(Es_dev[:, k]) .* vs_dev[:, :, k]) < 1e-6
        end
        @test issorted(Es_dev[:, 1])
        @test size(vs_dev) == (size(Es_full, 1), 4, 3)
    end
end

@testset "Device Chebyshev eigensolver" begin
    # The device kernel (CSR) gives the same block products and eigenpairs as the threaded CPU kernel (Hermitian CSC)
    H = chebyshev_test_matrix(5)
    Ht = sparse(transpose(H))                        # CSC of the transpose = CSR of H
    op = Hamster.CSRBlockOperator(JLArray(Int32.(Ht.colptr)), JLArray(Int32.(Ht.rowval)), JLArray(Ht.nzval))
    X = randn(ComplexF64, 3, size(H, 1)); Z = randn(ComplexF64, 3, size(H, 1))
    Y = JLArray(similar(X))
    Hamster.block_matvec!(Y, op, JLArray(X), 2.0, 0.5, -1.5, JLArray(Z))
    @test Array(Y) ≈ 2 .* (transpose(H * transpose(X)) .- 0.5 .* X) .- 1.5 .* Z
    Es, V, _ = Hamster.chebyshev_eigen(op, JLArray(ComplexF64[;;]), size(H, 1), 6, target=0.0)
    @test V isa JLArray
    @test Es ≈ closest_eigenvalues(eigvals(Hermitian(Matrix(H))), 6, 0.0) atol=1e-8
end

@testset "Device training step matches CPU training step" begin
    for device in [ArrayDevice(Array), ArrayDevice(JLArray)]
        conf = get_device_test_config(sp_mode=true)
        ham_cpu, ham_dev = get_device_test_hams(conf, device)
        Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
        train_data = [Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))]
        prof_cpu = HamsterProfiler(3, conf); prof_dev = HamsterProfiler(3, conf)
        optim_cpu = GDOptimizer(size(Es)..., conf); optim_dev = GDOptimizer(size(Es)..., conf)

        Hamster.train_step!(ham_cpu, [1], optim_cpu, train_data, prof_cpu, 1, 1, comm, conf)
        Hamster.train_step!(ham_dev, [1], optim_dev, train_data, prof_dev, 1, 1, comm, conf)
        @test prof_cpu.L_train[1, 1] ≈ prof_dev.L_train[1, 1]
        for (model_cpu, model_dev) in zip(ham_cpu.models, ham_dev.models)
            @test get_params(model_cpu) ≈ get_params(model_dev) atol=1e-10
        end
    end
end

@testset "Device path with fixed TB parameters of a structure (target_directory)" begin
    mktempdir() do dir
        conf = get_config(filename=joinpath(device_path, "hconf"))
        set_value!(conf, "poscar", joinpath(device_path, "POSCAR_gaas"))
        set_value!(conf, "rllm_file", joinpath(device_path, "rllm.dat"))
        set_value!(conf, "verbosity", 0)
        strc = Structure(conf); basis = Basis(strc, conf)
        labels = basis.parameters
        Hamster.write_params(labels, collect(1.0:length(labels)) ./ length(labels), get_empty_config(), filename=joinpath(dir, "params"))
        # Structure 2 with the parameters of dir: constant contributions to the device Hamiltonian
        hams = [EffectiveHamiltonian([strc, strc], [basis, basis], comm, conf, rank=rank, nranks=nranks, subdirs=["missing", dir], device=device)
                for device in (nothing, ArrayDevice(Array))]
        ham_cpu, ham_dev = hams
        @test any(block -> block isa Hamster.DeviceConstantBlock, ham_dev.device_ctx.maps[2].blocks)
        for index in 1:2
            @test maxdiff(Matrix.(get_hr(ham_cpu, index)), get_dense_device_hr(ham_dev, index)) < 1e-10
        end
        # Gradients: none from the fixed structure; the gradients of a batch are summed per model
        loss = Loss(2)
        grads = map(1:2) do index
            Es, _ = diagonalize(get_hamiltonian(ham_cpu, index, ks_device_test))
            data = Hamster.EigData(ks_device_test, Es .+ 0.1)
            _, cache = Hamster.forward(ham_dev, index, loss, data)
            g = Hamster.device_backward(ham_dev, index, loss, data, cache)
            @test g.grads[1] ≈ Hamster.backward(ham_dev, index, loss, data, cache, conf).grads[1]
            g
        end
        @test iszero(grads[2].grads[1]) && !iszero(grads[1].grads[1])
        @test Hamster.model_gradient_input(grads, 1).grad ≈ grads[1].grads[1]
    end
end

@testset "Device selection" begin
    conf = get_empty_config()
    @test Hamster.init_device(conf) isa CPUDevice
    @test Hamster.uses_device_path(Hamster.init_device(conf)) == false
    set_value!(conf, "device", "tpu")
    @test_throws ErrorException Hamster.init_device(conf)
    if isempty(methods(Hamster.gpu_device))
        set_value!(conf, "device", "gpu")
        @test_throws ErrorException Hamster.init_device(conf)
    end
end

@testset "Device selection errors and helpers" begin
    @test_throws ErrorException Hamster.init_device(device="tpu")
    @test 0 ≤ Hamster.get_node_local_rank(comm) < MPI.Comm_size(comm)
    H = [rand(ComplexF64, 2, 2)]
    @test Hamster.host_hamiltonians(H) === H
end

@testset "Number of GPUs of the ranks" begin
    conf = get_empty_config()
    @test Hamster.get_num_gpus(conf, comm, "node") == 0                  # device = cpu
    # Without the CUDA extension, gpu_count is defined here: the distinct (node, GPU) pairs of the ranks
    if isempty(methods(Hamster.gpu_count))
        # One stub that returns the number of GPUs stored in `ngpus_stub` (a method defined once: redefining it would
        # warn with --warn-overwrite=yes, as in CI)
        ngpus_stub = Ref(2)
        try
            @eval Hamster.gpu_count() = $ngpus_stub[]
            # (methods defined in this testset: called in the latest world)
            num_gpus() = Base.invokelatest(Hamster.get_num_gpus, conf, comm, "node"; device="gpu")
            ngpus = num_gpus()
            rank == 0 && @test ngpus == min(nranks, 2)
            ngpus_stub[] = 0
            @test num_gpus() == 0
        finally
            isempty(methods(Hamster.gpu_count)) || Base.delete_method(first(methods(Hamster.gpu_count)))
        end
        @test isempty(methods(Hamster.gpu_count))
    end
end

@testset "Device SOC parameter gradient and Hr output" begin
    conf = get_soc_device_test_config()
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    loss = Loss(2); reg = Regularization(conf)
    Es, _ = diagonalize(get_hamiltonian(ham_cpu, 1, ks_device_test))
    data = Hamster.EigData(ks_device_test, Es .+ 0.1 .* randn(size(Es)))
    _, cache = Hamster.forward(ham_dev, 1, loss, data)
    g_dev = Hamster.backward(ham_dev, 1, loss, data, cache, conf)
    i = findfirst(m -> m isa Hamster.SOCModel, ham_dev.models)
    grad = Hamster.get_model_gradient(ham_dev.models[i], [1], reg, Hamster.model_gradient_input([g_dev], i))
    @test grad ≈ g_dev.grads[i] .+ Hamster.backward(reg, ham_dev.models[i].params)

    # Real-space Hamiltonian written from the device path
    mktempdir() do dir
        cd(dir) do
            mkdir("tmp")
            Hamster.get_hamiltonian(ham_dev, 1, ks_device_test, comm, write_hr=true, rank=0, nranks=1)
            @test isfile(joinpath("tmp", "ham_0.h5"))
            Hr, _ = Hamster.read_ham(nothing, 1, filename=joinpath("tmp", "ham_0.h5"), space="r")
            @test maximum(maximum(abs.(Matrix(a) .- Matrix(b))) for (a, b) in zip(Hr, get_hr(ham_cpu, 1))) < 1e-10
        end
    end
end

@testset "Localization analysis of a device Hamiltonian matches CPU" begin
    conf = get_device_test_config(sp_mode=true, sp_diag=true)
    ham_cpu, ham_dev = get_device_test_hams(conf, ArrayDevice(JLArray))
    ks = zeros(3, 1)
    Hk_cpu = get_hamiltonian(ham_cpu, 1, ks)
    Hk_dev = get_hamiltonian(ham_dev, 1, ks)
    Es_cpu, vs_cpu = diagonalize(Hk_cpu, Neig=6, target=0.0, method="shift-invert", vectors=true)
    Es_dev, vs_dev = diagonalize(Hk_dev, Neig=6, target=0.0, method="shift-invert", vectors=true)
    @test Es_dev ≈ Es_cpu atol = 1e-10
    strc = Structure(conf); basis = Basis(strc, conf)
    _, atoms = Hamster.orbital_labels(strc, basis, soc=ham_cpu.soc)
    elements = [Hamster.number_to_element(ion.type) for ion in strc.ions]
    volume = abs(det(strc.lattice))
    r_cpu = Hamster.analyze_localization(Es_cpu, vs_cpu, atoms, elements, volume, 0.0, neig=6)
    r_dev = Hamster.analyze_localization(Es_dev, vs_dev, atoms, elements, volume, 0.0, neig=6)
    @test r_dev.energies ≈ r_cpu.energies atol = 1e-10
    @test r_dev.participation_ratio ≈ r_cpu.participation_ratio atol = 1e-10
    @test r_dev.species_weight ≈ r_cpu.species_weight atol = 1e-10
    @test r_dev.species_counts == r_cpu.species_counts
    @test isequal(r_dev.gap, r_cpu.gap)
end
