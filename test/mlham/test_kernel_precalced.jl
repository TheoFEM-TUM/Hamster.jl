@testset "HamiltonianKernelPrecalced smoke" begin
    point = SVector{ND, Float64}(zeros(ND))
    second_point = SVector{ND, Float64}(1.0, zeros(ND - 1)...)
    descriptor = sparse([1, 1], [1, 2], [point, second_point], 2, 2)
    conf = get_empty_config()
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "key_dims", "ML", 0)  # no key dimensions: all data points share the key (0,)
    base_kernel = HamiltonianKernel([2.0, 3.0], [point, second_point], 0.5, [[descriptor]], true)
    kernel = Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf)

    @test get_params(kernel) == [2.0, 3.0]
    @test kernel.kp.datapoints == [point, second_point]
    @test kernel.kp.key_ranges == Dict((0,) => 1:2)
    @test kernel.kp.weights == [1, 1]
    @test kernel.sms[1].sim_params == 0.5

    expected = [2.0 * Hamster.exp_sim(point, point, σ=0.5) + 3.0 * Hamster.exp_sim(second_point, point, σ=0.5),
                2.0 * Hamster.exp_sim(point, second_point, σ=0.5) + 3.0 * Hamster.exp_sim(second_point, second_point, σ=0.5)]
    expected_matrix = [expected[1] expected[2]; 0.0 0.0]
    @test get_hr(kernel, Hamster.Dense(), 1)[1] ≈ expected_matrix rtol=1e-6
    @test Matrix(get_hr(kernel, Hamster.Sparse(), 1)[1]) ≈ expected_matrix rtol=1e-6

    set_params!(kernel, [4.0, 5.0])
    @test get_params(kernel) == [4.0, 5.0]
    copy_params!(kernel, Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf))
    @test get_params(kernel) == [2.0, 3.0]

    # The multiplicities of the data points weight the gradient
    @test Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf, weights=[3, 1]).kp.weights == [3, 1]
end

@testset "Precalced ML Parameter" begin
    conf = get_empty_config()
    set_value!(conf, "rcut", "ML", 5.0)
    set_value!(conf, "sim_params", "ML", 0.2)
    set_value!(conf, "env_scale", "ML", 0.8)
    set_value!(conf, "apply_distortion", "ML", false)
    set_value!(conf, "overlap_scale", "ML", 1.0)      # random data points: nonzero overlap types
    set_value!(conf, "verbosity", 0)

    # The first three dimensions are the key of a data point
    set_value!(conf, "key_dims", "ML", "1 2 3")
    data_points = [SVector{ND, Float64}(1, 31, isodd(i) ? 31 : 33, rand(ND - 3)...) for i in 1:10]
    params = rand(10)
    base_kernel = HamiltonianKernel(params, data_points, 0.2, [], false)
    kernel = Hamster.HamiltonianKernelPrecalced(base_kernel, 0, String[], conf)
    @test sort(collect(zip(kernel.params, kernel.kp.datapoints))) == sort(collect(zip(params, data_points)))

    # The parameters are written in the order of the sorted kernel points
    write_params(kernel, conf)
    params_1, data_points_1 = Hamster.read_ml_params(conf)
    @test params_1 == kernel.params
    @test data_points_1 ≈ kernel.kp.datapoints   # written unscaled (environment / env_scale) and scaled again
    rm("ml_params.dat")
end

@testset "CsPbBr3 precalced and on-the-fly kernels" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "init_params", "ML", "rand")
    set_value!(conf, "init_params", "zeros")
    set_value!(conf, "verbosity", 0)
    strc = Structure(conf)
    basis = Basis(strc, conf)
    model = TBModel([strc], [basis], comm, conf)

    # sim_mat = true: precalculated similarity matrix, sim_mat = false (default): similarities to all data points on the fly
    @test !Hamster.get_ml_sim_mat(conf)
    set_value!(conf, "sim_mat", "ML", true)
    @test HamiltonianKernel([strc], [basis], model, comm, conf) isa Hamster.HamiltonianKernelPrecalced
    set_value!(conf, "sim_mat", "ML", false)
    @test !Hamster.get_ml_sim_mat(conf)
    base_kernel = HamiltonianKernel([strc], [basis], model, comm, conf)
    @test base_kernel isa HamiltonianKernel

    kernel = Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf)
    for k in (base_kernel, kernel)
        Hk = get_hamiltonian(get_hr(k, Hamster.Dense(), 1), strc.Rs, zeros(3, 1))
        @test abs(sum(Hk[1] .- Hermitian(Hk[1]))) < 1e-7
    end
    # The descriptor of the matrix element (i, j) at R equals the one of (j, i) at -R, also with the overlap type
    Rinv = [findfirst(R⃗ -> R⃗ == -strc.Rs[:, R], eachcol(strc.Rs)) for R in axes(strc.Rs, 2)]
    for overlap_scale in (0.0, 1.0)
        dR = Hamster.get_tb_descriptor(model.hs[1], model.params, strc, basis, conf, overlap_scale=overlap_scale)
        @test all(sum(abs.(dR[R][i, j] .- dR[Rinv[R]][j, i])) < 1e-5 for R in axes(strc.Rs, 2) for i in 1:14 for j in i:14)
    end

    # Without key buckets and similarity cutoff, the precalculated similarities reproduce the on-the-fly kernel
    # (up to the Float32 precision of the stored similarities)
    set_value!(conf, "key_dims", "ML", 0)
    set_value!(conf, "sim_tol", "ML", 0.0)
    kernel = Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf)
    for mode in (Hamster.Dense(), Hamster.Sparse())
        @test all(isapprox.(Matrix.(get_hr(base_kernel, mode, 1)), Matrix.(get_hr(kernel, mode, 1)), rtol=1e-6))
    end
    base_kernel.update = kernel.update = true
    dL_dHr = [[sprand(ComplexF64, size(H)..., 0.5) .+ H for H in get_hr(base_kernel, Hamster.Sparse(), 1)]]
    reg = Hamster.Regularization(conf)
    perm = [findfirst(==(x), base_kernel.data_points) for x in kernel.kp.datapoints]
    @test Hamster.get_model_gradient(kernel, [1], reg, dL_dHr) ≈ Hamster.get_model_gradient(base_kernel, [1], reg, dL_dHr)[perm] rtol=1e-6

    # Writing the SimMats to file (batch by batch) and reading them back reproduces them exactly
    sms = [kernel.sms[1], Hamster.get_empty_simmat(kernel.sms[1]), kernel.sms[1]]
    file = joinpath(mktempdir(), "simmat_test.h5")
    write_simmat(sms[1:2], filename=file)
    write_simmat(sms[3:3], filename=file, append=true)
    same(a, b) = a.feature_shape == b.feature_shape && a.sim_params == b.sim_params && length(a.blocks) == length(b.blocks) &&
                 all(getfield(x, f) == getfield(y, f) for (x, y) in zip(a.blocks, b.blocks) for f in fieldnames(Hamster.SimMatBlock))
    @test all(same.(read_simmat(filename=file), sms))
    @test same(read_simmat_index(3, filename=file), sms[3])
    @test Hamster.nnz(kernel.sms[1]) > 0 && Hamster.simmat_bytes(kernel.sms[1]) == 16 * Hamster.nentries(kernel.sms[1]) + 8 * Hamster.nnz(kernel.sms[1])
end

@testset "On-the-fly kernel in the device code path" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
    set_value!(conf, "init_params", "ML", "rand")
    set_value!(conf, "init_params", "zeros")
    set_value!(conf, "verbosity", 0)
    set_value!(conf, "sim_mat", "ML", false)
    strc = Structure(conf)
    basis = Basis(strc, conf)
    ham = EffectiveHamiltonian([strc], [basis], comm, conf, device=Hamster.ArrayDevice(Array))
    kernel = ham.models[2]
    @test kernel isa HamiltonianKernel
    lmap = ham.device_ctx.maps[1]
    block = only(b for b in lmap.blocks if b.model_index == 2)
    @test block isa Hamster.DeviceKernelBlock

    # Eigenvalues: device path (Gaussian kernel on the device) vs. host path (get_hr)
    ks = [0.0 0.5 0.25; 0.0 0.0 0.25; 0.0 0.5 0.0]
    Es_device = sort(first(Hamster.device_diagonalize(ham, 1, ks)), dims=1)
    Hr = reduce((x, y) -> x .+ y, [get_hr(model, Hamster.Dense(), 1) for model in ham.models])
    Es_host = reduce(hcat, [eigvals(Hermitian(Matrix(H))) for H in get_hamiltonian(Hr, ham.Rs[1], ks)])
    @test Es_device ≈ Es_host atol=1e-8

    # Parameter gradient of the device kernel block vs. host gradient for the same dL/dHr
    kernel.update = true
    dL_dHr = [[sprand(ComplexF64, size(H)..., 0.5) .+ H for H in get_hr(kernel, Hamster.Sparse(), 1)]]
    G = [dL_dHr[1][lmap.Ridx[e]][lmap.I[e], lmap.J[e]] for e in eachindex(lmap.I)]
    reg = Hamster.Regularization(conf, lambda=0.0)
    @test Hamster.parameter_gradient(block, G) ≈ Hamster.get_model_gradient(kernel, [1], reg, dL_dHr)
end

@testset "Precalced ML header" begin
    mktempdir() do dir
        conf = get_empty_config()
        set_value!(conf, "rcut", 5.5)
        set_value!(conf, "rcut_pair_selection", "frame")
        set_value!(conf, "rcut_Pb_Pb", 0)
        set_value!(conf, "key_dims", "ML", "1 2")
        set_value!(conf, "sim_params", "ML", 0.1)
        point = SVector{ND, Float64}((1:ND) ./ 10)
        base_kernel = HamiltonianKernel([1.0], [point], 0.1, [], false)
        write_params(base_kernel, conf, filename=joinpath(dir, "plain"))
        write_params(Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["test"], conf), conf,
                     filename=joinpath(dir, "precalced"))
        @test read(joinpath(dir, "precalced.dat"), String) == read(joinpath(dir, "plain.dat"), String)

        header = Hamster.read_ml_header(joinpath(dir, "precalced.dat"))
        @test header["rcut_pair_selection"] == "frame" && header["rcut_pb_pb"] == "0.0" && header["key_dims"] == "1 2"
        Hamster.check_ml_settings(conf, joinpath(dir, "precalced.dat"))
    end
end

@testset "SimMats computed batch by batch (nbatch > 1) and loaded on demand" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
            set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
            set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
            set_value!(conf, "init_params", "ML", "rand")
            set_value!(conf, "init_params", "zeros")
            set_value!(conf, "verbosity", 0)
            set_value!(conf, "sim_mat", "ML", false)
            strc = Structure(conf)
            basis = Basis(strc, conf)
            model = TBModel([strc, strc], [basis, basis], comm, conf)
            base_kernel = HamiltonianKernel([strc, strc], [basis, basis], model, comm, conf)
            reference = Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["a", "b"], conf)

            # nbatch = 2: the SimMats are written to the file of the kernel and dropped; with verbosity, the coverage of
            # every structure is logged to ml_coverage.txt
            set_value!(conf, "nbatch", "Supercell", 2)
            set_value!(conf, "verbosity", 1)
            kernel = Logging.with_logger(NullLogger()) do
                Hamster.HamiltonianKernelPrecalced(base_kernel, 0, ["a", "b"], conf, simmat_prefix="simmat_batched")
            end
            @test kernel.simmat_file == Hamster.simmat_filename(0, prefix="simmat_batched") && isfile(kernel.simmat_file)
            @test all(sm -> Hamster.nnz(sm) == 0, kernel.sms)
            @test count(contains("(batched): Finished kernel features for mat"), readlines("ml_coverage.txt")) == 2
            same(a, b) = a.feature_shape == b.feature_shape && length(a.blocks) == length(b.blocks) &&
                         all(getfield(x, f) == getfield(y, f) for (x, y) in zip(a.blocks, b.blocks) for f in fieldnames(Hamster.SimMatBlock))
            Hamster.load_simmats!(kernel, [2])
            @test same(kernel.sms[2], reference.sms[2]) && Hamster.nnz(kernel.sms[1]) == 0
            @test Matrix.(get_hr(kernel, Hamster.Dense(), 2)) ≈ Matrix.(get_hr(reference, Hamster.Dense(), 2))
            Hamster.unload_simmats!(kernel, [2])
            @test Hamster.nnz(kernel.sms[2]) == 0

            # Kernel without a file name of its own: the SimMat file of rank 0; an empty block has no entries
            kernel_5 = Hamster.HamiltonianKernelPrecalced(kernel.params, kernel.kp, kernel.sim_params, kernel.update, kernel.sms)
            @test kernel_5.simmat_file == Hamster.simmat_filename(0)
            @test Hamster.nentries(Hamster.SimMatBlock()) == 0

            # The same for the precalced kernels of an EffectiveHamiltonian (batches of a fit)
            set_value!(conf, "sim_mat", "ML", true)
            set_value!(conf, "verbosity", 0)
            ham = EffectiveHamiltonian([strc, strc], [basis, basis], comm, conf)
            ml = only(filter(m -> m isa Hamster.HamiltonianKernelPrecalced, collect(ham.models)))
            @test all(sm -> Hamster.nnz(sm) == 0, ml.sms)
            Hamster.load_simmats!(ham, [1, 2])
            @test all(sm -> Hamster.nnz(sm) > 0, ml.sms)
            Hamster.unload_simmats!(ham, [1])
            @test Hamster.nnz(ml.sms[1]) == 0 && Hamster.nnz(ml.sms[2]) > 0
        end
    end
end
