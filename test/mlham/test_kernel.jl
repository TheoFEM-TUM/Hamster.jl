@testset "HamiltonianKernel Tests" begin
    # Define test inputs
    ws = [0.5, 1.0, 1.5]
    xs = [[1.0], [2.0], [3.0]]
    σ = 0.1
    
    # Test 1: test exp_sim function
    @test Hamster.exp_sim([1.0], [1.0], σ=0.1) ≈ 1.0
    @test Hamster.exp_sim([1.0], [2.0], σ=0.1) < 1.0
    @test Hamster.exp_sim([1.0], [3.0], σ=0.1) < Hamster.exp_sim([1.0], [2.0], σ=0.1)
end

@testset "HamiltonianKernel smoke" begin
    point = SVector{ND, Float64}(zeros(ND))
    second_point = SVector{ND, Float64}(1.0, zeros(ND - 1)...)
    descriptor = sparse([1, 1], [1, 2], [point, second_point], 2, 2)
    conf = get_empty_config()
    @test !Hamster.get_ml_sim_mat(conf)  # similarities evaluated on the fly by default with one system (as main)
    kernel = HamiltonianKernel([2.0, 3.0], [point, second_point], 0.5, [[descriptor]], true)

    expected = [2.0 * Hamster.exp_sim(point, point, σ=0.5) + 3.0 * Hamster.exp_sim(second_point, point, σ=0.5),
                2.0 * Hamster.exp_sim(point, second_point, σ=0.5) + 3.0 * Hamster.exp_sim(second_point, second_point, σ=0.5)]
    expected_matrix = [expected[1] expected[2]; 0.0 0.0]
    @test get_hr(kernel, Hamster.Dense(), 1)[1] ≈ expected_matrix
    @test Matrix(get_hr(kernel, Hamster.Sparse(), 1)[1]) ≈ expected_matrix

    # Gradient: dL/dw_n = Σ_ij dL/dH_ij * exp_sim(x_n, h_ij) (without regularization)
    dL_dHr = [[sparse([1, 1], [1, 2], ComplexF64[1.0, 2.0], 2, 2)]]
    grad = Hamster.get_model_gradient(kernel, [1], Hamster.Regularization(conf, lambda=0.0), dL_dHr)
    expected_grad = map([point, second_point]) do x
        1.0 * Hamster.exp_sim(x, point, σ=0.5) + 2.0 * Hamster.exp_sim(x, second_point, σ=0.5)
    end
    @test grad ≈ expected_grad

    set_params!(kernel, [4.0, 5.0])
    @test get_params(kernel) == [4.0, 5.0]
    @test_throws ErrorException set_params!(kernel, [1.0])
    copy_params!(kernel, HamiltonianKernel([2.0, 3.0], [point, second_point], 0.5, [[descriptor]], true))
    @test get_params(kernel) == [2.0, 3.0]
end

@testset "ML Parameter" begin
    conf = get_empty_config()
    set_value!(conf, "rcut", "ML", 5.0)
    set_value!(conf, "sim_params", "ML", 0.2)
    set_value!(conf, "env_scale", "ML", 0.8)
    set_value!(conf, "apply_distortion", "ML", false)
    set_value!(conf, "overlap_scale", "ML", 1.0)      # random data points: nonzero overlap types

    N = 10
    params = rand(10)
    data_points = [SVector{ND, Float64}(rand(ND)) for i in 1:N]

    kernel = HamiltonianKernel(params, data_points, 0.2, [], false)
    write_params(kernel, conf)

    # Test 1: test parameter read and write
    params_1, data_points_1 = Hamster.read_ml_params(conf)
    @test params_1 == params
    @test data_points_1 ≈ data_points   # written unscaled (environment / env_scale) and scaled again

    # Test 2: test parameter initialization
    # set_value!(conf, "init_params", "ML", "zeros") [default]
    params_2, data_points_2 = Hamster.init_ml_params!(data_points, conf)
    @test all(x->x==0, params_2)
    @test data_points_2 == data_points

    set_value!(conf, "init_params", "ML", "ones")
    params_3, data_points_3 = Hamster.init_ml_params!(data_points, conf)
    @test all(x->x==1, params_3)
    @test data_points_3== data_points

    set_value!(conf, "init_params", "ML", "random")
    params_4, data_points_4 = Hamster.init_ml_params!(data_points, conf)
    @test std(params_4) > 0
    @test data_points_4 == data_points

    data_points_dummy = [SVector{ND, Float64}(rand(ND)) for i in 1:N+1]
    set_value!(conf, "init_params", "ML", "ml_params.dat")
    params_5, data_points_5 = Hamster.init_ml_params!(data_points_dummy, conf)
    @test params_5 == params
    @test data_points_5 ≈ data_points   # written unscaled and scaled again

    # Test expand mode
    set_value!(conf, "mode", "ML", "expand")
    set_value!(conf, "init_params", "ML", "zeros")
    params_6, data_points_6 = Hamster.init_ml_params!(data_points_dummy, conf)
    @test length(params_6) == 21
    @test length(data_points_6) == 21
    @test params_6[1:10] == params
    @test params_6[11:21] == zeros(11)
    @test data_points_6[1:10] ≈ data_points
    @test data_points_6[11:21] == data_points_dummy

    rm("ml_params.dat")
end

@testset "CsPbBr3 Hermitian Hamiltonian" begin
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

    # Precalculated similarity matrices (sim_mat = true) and similarities evaluated on the fly (sim_mat = false, default)
    set_value!(conf, "sim_mat", "ML", true)
    precalced = HamiltonianKernel([strc], [basis], model, comm, conf)
    @test precalced isa Hamster.HamiltonianKernelPrecalced
    Hk = get_hamiltonian(get_hr(precalced, Hamster.Dense(), 1), strc.Rs, zeros(3, 1))
    @test abs(sum(Hk[1] .- Hermitian(Hk[1]))) < 1e-7

    set_value!(conf, "sim_mat", "ML", false)
    kernel = HamiltonianKernel([strc], [basis], model, comm, conf)
    Hr = get_hr(kernel, Hamster.Dense(), 1)
    Hk = get_hamiltonian(Hr, strc.Rs, zeros(3, 1))
    @test abs(sum(Hk[1] .- Hermitian(Hk[1]))) < 1e-7

    dR = kernel.structure_descriptors[1]
    dishermitian = Bool[]
    for R in axes(strc.Rs, 2)
        R⁻ = findfirst(R⃗-> R⃗ == -strc.Rs[:, R], eachcol(strc.Rs))
        for i in 1:14, j in i:14
            Δd = sum(abs.(dR[R][i, j] .- dR[R⁻][j, i]))
            push!(dishermitian, Δd < 1e-5)
            if Δd > 1e-5
                println("$i $j $(dR[R][i, j])")
                println("$i $j $(dR[R⁻][j, i])")
                @show dR[R][i, j] .- dR[R⁻][j, i]
                println("---")
            end
        end
    end
    @test all(dishermitian)
end
@testset "Settings in the header of the ML parameter file" begin
    mktempdir() do dir
        file = joinpath(dir, "ml_fit")
        fitted = get_empty_config()
        for (key, value) in (("rcut", 5.5), ("sim_params", 0.2), ("strc_scale", 0.7), ("apply_distance_distortion", true),
                             ("key_dims", "1 3"))
            set_value!(fitted, key, "ML", value)
        end
        # data points without overlap type (overlap_scale = 0, default)
        kernel = HamiltonianKernel([1.0, 2.0], [SVector{ND}([0.0; fill(0.1, ND - 1)]), SVector{ND}([0.0; fill(0.3, ND - 1)])], 0.2, [], false)
        write_params(kernel, fitted, filename=file)
        header = Hamster.read_ml_header(file)
        @test Set(keys(header)) == Set(vcat(lowercase.(Hamster.ML_HEADER_TAGS), "rcut_pair_selection", "scaled_data_points"))   # + Options tag of the pair set
        @test header["key_dims"] == "1 3" && header["strc_scale"] == "0.7" && header["rcut_pair_selection"] == "reference"

        # Settings not in the ML block are taken from the file
        conf = get_empty_config()
        set_value!(conf, "init_params", "ML", file * ".dat")
        Hamster.apply_ml_settings!(conf)
        @test Hamster.get_ml_sim_params(conf) == 0.2 && Hamster.get_ml_strc_scale(conf) == 0.7
        @test Hamster.get_ml_apply_distance_distortion(conf) && Hamster.get_ml_key_dims(conf) == [1, 3]
        @test Hamster.read_ml_params(conf, filename=file)[1] == [1.0, 2.0]

        # Settings in the ML block must agree (up to rounding)
        set_value!(conf, "sim_params", "ML", 0.2 + 1e-14)
        Hamster.apply_ml_settings!(conf)
        set_value!(conf, "sim_params", "ML", 0.3)
        @test_throws r"fitted with sim_params = 0.2, but sim_params = 0.3" Hamster.apply_ml_settings!(conf)
        @test_throws r"fitted with sim_params = 0.2" Hamster.read_ml_params(conf, filename=file)

        # Files with the header of earlier versions keep the defaults for the missing settings
        write(file * "_old.dat", "begin unknown\n  rcut = 5.5\n  sim_params = 0.2\n  env_scale = 1.0\n" *
                                 "  apply_distortion = false\n  apply_orthogonality = false\nend\n\n1.0 0.0 " * join(fill("0.1", ND - 1), " ") * "\n")
        old = get_empty_config()
        set_value!(old, "init_params", "ML", file * "_old.dat")
        Hamster.apply_ml_settings!(old)
        @test Hamster.get_ml_strc_scale(old) == 1.0 && Hamster.get_ml_sim_params(old) == 0.2
        @test Hamster.read_ml_params(old, filename=file * "_old")[1] == [1.0]

        # overlap_scale is stored in the header: data points with overlap types are read with the overlap_scale of the fit
        with_ids = get_empty_config()
        set_value!(with_ids, "overlap_scale", "ML", 1.0)
        write_params(HamiltonianKernel([1.0], [SVector{ND}([3.0; fill(0.1, ND - 1)])], 0.1, [], false), with_ids, filename=file * "_ids")
        @test Hamster.read_ml_header(file * "_ids.dat")["overlap_scale"] == "1.0"
        ids = get_empty_config()
        set_value!(ids, "init_params", "ML", file * "_ids.dat")
        Hamster.apply_ml_settings!(ids)
        @test Hamster.get_ml_overlap_scale(ids) == 1.0
        @test Hamster.read_ml_params(ids, filename=file * "_ids")[2] == [SVector{ND}([3.0; fill(0.1, ND - 1)])]
        # Headers of ML_features_GPU (overlap_scale, no apply_distortion_scaling): fitted with the unscaled descriptor
        write(file * "_gpu.dat", "begin unknown\n  rcut = 5.5\n  overlap_scale = 1.0\nend\n\n1.0 3.0 " * join(fill("0.1", ND - 1), " ") * "\n")
        @test Hamster.read_ml_header(file * "_gpu")["apply_distortion_scaling"] == "false"
        gpu = get_empty_config()
        set_value!(gpu, "init_params", "ML", file * "_gpu.dat")
        Hamster.apply_ml_settings!(gpu)
        @test !Hamster.get_ml_apply_distortion_scaling(gpu) && Hamster.get_ml_overlap_scale(gpu) == 1.0
        @test Hamster.get_ml_key_dims(gpu) == [1, 2, 3]   # the keys of ML_features_GPU
        @test Hamster.descriptor_scales(gpu) == ones(ND)    # unscaled descriptor: scaled and unscaled data points agree
        @test Hamster.get_ml_key_dims(get_empty_config()) == Int64[]   # default: no keys (as main)
        @test !haskey(Hamster.read_ml_header(file * "_old"), "apply_distortion_scaling")   # main's header: default (true)
        @test Hamster.read_ml_header(file * "_ids")["apply_distortion_scaling"] == "true"
        # ... and not with overlap_scale = 0 (a header without overlap_scale)
        write(file * "_ids_old.dat", "begin unknown\nend\n\n1.0 3.0 " * join(fill("0.1", ND - 1), " ") * "\n")
        @test_throws r"have overlap types .* but overlap_scale = 0" Hamster.read_ml_params(get_empty_config(), filename=file * "_ids_old")

        # Headers of main (no overlap_scale): key_dims of the 8-dimensional descriptor, shifted past the overlap type
        write(file * "_main_keys.dat", "begin unknown\n  rcut = 5.5\n  sim_params = 0.2\n  apply_distortion = false\n" *
                                       "  key_dims = 1 2\n  rcut_pair_selection = reference\nend\n\n1.0 " *
                                       join(fill("0.1", ND - 1), " ") * "\n")
        @test Hamster.read_ml_header(file * "_main_keys")["key_dims"] == "2 3"
        main_keys = get_empty_config()
        set_value!(main_keys, "init_params", "ML", file * "_main_keys.dat")
        Hamster.apply_ml_settings!(main_keys)
        @test Hamster.get_ml_key_dims(main_keys) == [2, 3]   # the atomic numbers, as in main
        @test Hamster.read_ml_params(main_keys, filename=file * "_main_keys") == ([1.0], [SVector{ND}([0.0; fill(0.1, ND - 1)])])
        set_value!(main_keys, "key_dims", "ML", "1 2")   # the numbering of main in the ML block
        @test_throws r"fitted with key_dims = 2 3, but key_dims = 1 2" Hamster.read_ml_params(main_keys, filename=file * "_main_keys")
        # ... headers with overlap_scale (this version) are not shifted
        @test Hamster.read_ml_header(file)["key_dims"] == "1 3"
        @test !haskey(Hamster.read_ml_header(file * "_old"), "key_dims")   # main without keys: none

        # Data points of the 8-dimensional descriptor (without the overlap type): overlap type 0 with overlap_scale = 0
        write(file * "_8d.dat", "begin unknown\nend\n\n1.5 " * join(fill("0.2", 8), " ") * "\n")
        @test Hamster.read_ml_params(get_empty_config(), filename=file * "_8d") == ([1.5], [SVector{ND}([0.0; fill(0.2, ND - 1)])])
        @test_throws r"files without the overlap type need overlap_scale = 0" Hamster.read_ml_params(ids, filename=file * "_8d")
        write(file * "_7d.dat", "begin unknown\nend\n\n1.5 " * join(fill("0.2", 7), " ") * "\n")
        @test_throws r"another version of the descriptor" Hamster.read_ml_params(get_empty_config(), filename=file * "_7d")
    end
end

@testset "Scaled and unscaled data points in the ML parameter file (scaled_data_points)" begin
    # Data points of a fit with main (apply_distortion = true, rcut = 5.5, env_scale = 1.6, 8 dimensions): scaled as the
    # descriptor, without scaled_data_points in the header
    main_file = joinpath(@__DIR__, "test_files", "ml_params_main_scaled.dat")
    rows = [parse.(Float64, split(line)) for line in eachline(main_file) if length(split(line)) == ND]
    @test length(rows) == 28 && !haskey(Hamster.read_ml_header(main_file), "scaled_data_points")
    conf = get_empty_config()
    set_value!(conf, "init_params", "ML", main_file)
    Hamster.apply_ml_settings!(conf)
    @test Hamster.get_ml_apply_distortion(conf) && Hamster.get_ml_rcut(conf) == 5.5 && Hamster.get_ml_env_scale(conf) == 1.6
    @test !Hamster.get_ml_scaled_data_points(conf)   # default: written unscaled (not taken from the file)
    scales = Hamster.descriptor_scales(conf)
    @test scales ≈ [1, 1, 1, 1 / 5.5, 1 / 2π, 1 / 2π, 1 / 2π, 1.6, 1.6]
    @test Hamster.descriptor_scales(get_empty_config()) == ones(ND)   # no distortion tag, env_scale = 1

    # Read as scaled: the data points are the rows of the file (with overlap type 0)
    params, points = Hamster.read_ml_params(conf, filename=main_file)
    @test params == first.(rows)
    @test points == [SVector{ND}([0.0; row[2:end]]) for row in rows]
    # distance / rcut (the distorted distance can exceed rcut, the pairs are selected by the undistorted one), angles / 2π
    @test all(p -> 0 ≤ p[4] < 1.5 && all(0 .≤ p[5:7] .≤ 0.5), points) && any(p -> p[4] > 1, points)

    data_rows(file) = [parse.(Float64, split(line))[2:end] for line in eachline(file) if length(split(line)) == ND + 1]
    mktempdir() do dir
        # Written unscaled (default): distances in Å, angles in radians, environment / env_scale
        file = joinpath(dir, "unscaled")
        write_params((params, points), conf, filename=file)
        @test Hamster.read_ml_header(file)["scaled_data_points"] == "false"
        written = data_rows(file * ".dat")
        @test written ≈ [collect(p) ./ scales for p in points]
        @test any(w -> w[5] ≈ π / 2, written) && all(w -> 0 ≤ w[4] < 1.5 * 5.5, written) && any(w -> w[4] > 5.5, written)
        @test [w[2:3] for w in written] == [row[2:3] for row in rows]   # atomic numbers unchanged
        # ... and read scaled again: the same model as the file of main
        params_u, points_u = Hamster.read_ml_params(conf, filename=file)
        @test params_u == params && points_u ≈ points
        @test maximum(maximum(abs.(points_u[k] - points[k])) for k in eachindex(points)) < 1e-14

        # Written scaled (scaled_data_points = true): the numbers of the file of main
        set_value!(conf, "scaled_data_points", "ML", true)
        file = joinpath(dir, "scaled")
        write_params((params, points), conf, filename=file)
        @test Hamster.read_ml_header(file)["scaled_data_points"] == "true"
        @test data_rows(file * ".dat") == [[0.0; row[2:end]] for row in rows]
        @test Hamster.read_ml_params(conf, filename=file) == (params, points)

        # The file decides how it is read, not the tag (the settings of the descriptor must agree)
        set_value!(conf, "scaled_data_points", "ML", false)
        @test Hamster.read_ml_params(conf, filename=file)[2] == points
        set_value!(conf, "scaled_data_points", "ML", true)
        @test Hamster.read_ml_params(conf, filename=joinpath(dir, "unscaled"))[2] ≈ points

        # Zero scaling factors (strc_scale = 0) cannot be undone: written scaled, with a warning
        zero_scale = get_empty_config()
        set_value!(zero_scale, "apply_distortion", "ML", true)
        set_value!(zero_scale, "strc_scale", "ML", 0.0)
        file = joinpath(dir, "zero_scale")
        @test_logs (:warn, r"cannot be unscaled") write_params(([1.0], [points[5]]), zero_scale, filename=file)
        @test Hamster.read_ml_header(file)["scaled_data_points"] == "true"
        @test data_rows(file * ".dat") == [collect(points[5])]
    end
end

@testset "Data points sampled per descriptor key (sample_strat = split)" begin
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
            set_value!(conf, "ncluster", "ML", 6)
            set_value!(conf, "npoints", "ML", 30)
            strc = Structure(conf)
            basis = Basis(strc, conf)
            model = TBModel([strc], [basis], comm, conf)
            for overlap_scale in [0, 1]
                set_value!(conf, "sample_strat", "ML", "split")
                set_value!(conf, "overlap_scale", "ML", overlap_scale)
                descriptors = reduce(vcat, [collect(nonzeros(D)) for D in Hamster.get_tb_descriptor(model.hs[1], model.params, strc, basis, conf)])
                kernel = @suppress Logging.with_logger(() -> HamiltonianKernel([strc], [basis], model, comm, conf), NullLogger())
                # Merged duplicates: every data point once, all of them descriptors of the structure
                @test allunique(kernel.data_points) && length(kernel.data_points) == length(kernel.params)
                @test all(x -> any(y -> isapprox(x, y, atol=1e-5), descriptors), kernel.data_points)
                @test all(x -> x[1] == 0, kernel.data_points) == (overlap_scale == 0)
                Hk = get_hamiltonian(get_hr(kernel, Hamster.Dense(), 1), strc.Rs, zeros(3, 1))
                @test abs(sum(Hk[1] .- Hermitian(Hk[1]))) < 1e-7
                @test isfile("ml_params_temp.dat")
            end
            # The same data points with the same seed (the seed tag, else 1234), independent of the random numbers before
            set_value!(conf, "seed", 3)
            points(conf) = (@suppress Logging.with_logger(() -> HamiltonianKernel([strc], [basis], model, comm, conf), NullLogger())).data_points
            @test sort(points(conf)) == sort(points(conf))
            # k-means of ParallelKMeans (kernel_strat ≠ Sampling): the keys of a rank one after the other; verbosity 2
            # prints the sampling time and the numbers of data points
            set_value!(conf, "kernel_strat", "ML", "Hamerly")
            set_value!(conf, "verbosity", 2)
            hamerly = Ref{Any}()
            out = @capture_out hamerly[] = Logging.with_logger(() -> HamiltonianKernel([strc], [basis], model, comm, conf), NullLogger())
            descriptors = reduce(vcat, [collect(nonzeros(D)) for D in Hamster.get_tb_descriptor(model.hs[1], model.params, strc, basis, conf)])
            @test !isempty(hamerly[].data_points) && allunique(hamerly[].data_points)
            @test all(x -> any(y -> isapprox(x, y, atol=1e-5), descriptors), hamerly[].data_points)
            @test occursin("Sampling data points using split strategy finished", out) && occursin("Npoints_local sampled:", out)
            set_value!(conf, "kernel_strat", "ML", "Sampling")
            set_value!(conf, "verbosity", 0)
            # only_sample: the data points are written, then the run stops on all ranks
            set_value!(conf, "only_sample", true)
            @test_throws r"only_sample = true" @suppress HamiltonianKernel([strc], [basis], model, comm, conf)
            @test isfile("ml_params_sample.dat")
            set_value!(conf, "only_sample", false)
            set_value!(conf, "sample_strat", "ML", "random")
            @test_throws r"unknown, use cluster or split" HamiltonianKernel([strc], [basis], model, comm, conf)
        end
    end
end

@testset "Data points without parameters in a directory" begin
    mktempdir() do dir
        points = [SVector{ND}([0.0; fill(0.1, ND - 1)]), SVector{ND}([0.0; fill(0.3, ND - 1)])]
        @suppress Hamster.write_datapoints(points, dir, filename="points")
        params, read_points = Hamster.read_ml_params(dir, filename="points")
        @test params == zeros(2) && read_points == points
    end
end

@testset "Validation kernel with the data points of an expanded training kernel (mode = expand)" begin
    path = joinpath(@__DIR__, "test_files")
    mktempdir() do dir
        cd(dir) do
            conf = get_config(filename = joinpath(path, "hconf_cspbbr3"))
            set_value!(conf, "poscar", joinpath(path, "POSCAR_CsPbBr3"))
            set_value!(conf, "rllm_file", joinpath(path, "rllm_cspbbr3.dat"))
            set_value!(conf, "init_params", "zeros")
            set_value!(conf, "verbosity", 0)
            set_value!(conf, "ncluster", "ML", 4)
            set_value!(conf, "npoints", "ML", 8)
            strc = Structure(conf)
            basis = Basis(strc, conf)
            model = TBModel([strc], [basis], comm, conf)
            # The old model: three data points in old_ml.dat, put in front of the new ones
            old_points = [SVector{ND}([0.0; Float64(k); fill(0.1k, ND - 2)]) for k in 1:3]
            write_params(HamiltonianKernel([1.0, 2.0, 3.0], old_points, 0.2, [], false), conf, filename="old_ml")
            set_value!(conf, "mode", "ML", "expand")
            set_value!(conf, "filename", "ML", "old_ml")
            for sim_mat in (false, true)
                set_value!(conf, "sim_mat", "ML", sim_mat)
                train = @suppress HamiltonianKernel([strc], [basis], model, comm, conf)
                train_points = train isa HamiltonianKernel ? train.data_points : train.kp.datapoints
                @test train_points[1:3] == old_points || Set(old_points) ⊆ Set(train_points)
                @test length(Hamster.get_params(train)) == length(train_points) > 3
                # The validation kernel uses the data points of the training kernel as they are (not expanded again)
                val = @suppress HamiltonianKernel([strc], [basis], model, comm, conf, data_points=train_points, write_summary=false)
                @test length(Hamster.get_params(val)) == length(train_points)
                copy_params!(val, train)
                @test Hamster.get_params(val) == Hamster.get_params(train)
                @test_throws ErrorException Hamster.set_params!(val, zeros(length(train_points) + 3))
            end
        end
    end
end
