@testset "Band index selection" begin

    @test Hamster.get_band_indices(17, 5, Int[], 1) ==
            [17, 18, 19, 20, 21]

    @test Hamster.get_band_indices(17, 5, Int[], 4) ==
                [17, 18, 19, 20, 21]

    @test Hamster.get_band_indices(17, 5, [13], 1) ==
            [13, 17, 18, 19, 20]

    @test Hamster.get_band_indices(17, 32, [13], 8, mode="md") ==
            vcat(collect(97:104), collect(129:152))

    @test Hamster.get_band_indices(10, 12, [2, 5], 2, mode="md") ==
            vcat(collect(3:4), collect(9:10), collect(19:26))

    @test Hamster.get_band_indices(5, 2, [3], 2, mode="md") == [5, 6]


    @test Hamster.get_band_indices(17, 4, [16], 2, mode="md") ==
            [31, 32, 33, 34]

    @test_throws ArgumentError Hamster.get_band_indices(17, 5, [18], 1)
    @test_throws ArgumentError Hamster.get_band_indices(5, 6, [6], 2, mode="md")
end

@testset "DataLoader PC Eigs" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_empty_config()
    kp, Es = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"), 8)
    
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))

    # Test 1: test PC training data with no validation
    dl = DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
    @test typeof(dl.val_data) == typeof(dl.train_data)
    @test length(dl.val_data) == 0
    @test length(dl.train_data) == 1
    
    @test dl.train_data[1].kp ≈ kp
    @test dl.train_data[1].Es ≈ Es

    # Test 2: test PC training data with validation
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    dl = DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
    @test length(dl.val_data) == 1
    @test dl.val_data[1].kp ≈ kp
    @test dl.val_data[1].Es ≈ Es

    # Test 3: test get nk and neig
    @test Hamster.get_neig_and_nk(dl.train_data) == (8, 56)
end

@testset "DataLoader PC Eigs from HDF5" begin
    path = joinpath(@__DIR__, "test_files")
    kp, Es = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"))
    dir = mktempdir()
    h5write(joinpath(dir, "eig_3d.h5"), "kpoints", reshape(kp, 3, :, 1))
    h5write(joinpath(dir, "eig_3d.h5"), "eigenvalues", reshape(Es, size(Es)..., 1))
    h5write(joinpath(dir, "eig_2d.h5"), "kpoints", kp)
    h5write(joinpath(dir, "eig_2d.h5"), "eigenvalues", Es)

    for file in ["eig_3d.h5", "eig_2d.h5"]
        conf = get_empty_config()
        set_value!(conf, "train_data", "Optimizer", joinpath(dir, file))
        set_value!(conf, "val_data", "Optimizer", joinpath(dir, file))
        set_value!(conf, "bandmin", "Optimizer", 3)
        set_value!(conf, "val_bandmin", "Optimizer", 1)
        dl = DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
        @test length(dl.train_data) == 1
        @test dl.train_data[1].kp == kp
        @test dl.train_data[1].Es == Es[3:10, :]
        @test dl.val_data[1].Es == Es[1:8, :]
    end

    # pc mode uses one structure, so a file with several structures is an error
    conf = get_empty_config()
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenvalues_md.h5"))
    @test_throws ArgumentError DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
end

@testset "DataLoader band range beyond data" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_empty_config()
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "bandmin", "Optimizer", 42)
    @test_throws ArgumentError DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)

    # 32 bands in the file: bandmin = 2 with 32 orbitals needs band 33
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenvalues_md.h5"))
    set_value!(conf, "train_mode", "Optimizer", "MD")
    set_value!(conf, "bandmin", "Optimizer", 2)
    @test_throws ArgumentError DataLoader(Dict(""=>[2, 3]), Dict(""=>[1]), Dict("" => 32), Dict("" => 32), conf)
end

@testset "DataLoader energy unit" begin
    path = joinpath(@__DIR__, "test_files")
    kp, Es = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"), 8)
    Hr, _, deg = Hamster.read_hrdat(joinpath(path, "wannier90_hr.dat"))

    for (unit, factor) in [("eV", 1.0), ("Hartree", 27.211386245988), ("ry", 13.605693122994)]
        conf = get_empty_config()
        set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
        set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
        set_value!(conf, "data_unit", "Optimizer", unit)
        dl = DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
        @test dl.train_data[1].Es ≈ factor .* Es
        @test dl.val_data[1].Es ≈ factor .* Es
        @test dl.train_data[1].kp == kp

        set_value!(conf, "train_data", "Optimizer", joinpath(path, "wannier90_hr.dat"))
        set_value!(conf, "val_data", "Optimizer", joinpath(path, "wannier90_hr.dat"))
        set_value!(conf, "hr_fit", "Optimizer", true)
        dl = DataLoader(Dict(""=>[]), Dict(""=>[]), Dict("" => 8), Dict("" => 8), conf)
        @test all(dl.train_data[1].Hr[R] ≈ factor .* Hr[R] ./ deg[R] for R in eachindex(Hr))
        @test all(dl.val_data[1].Hr[R] ≈ factor .* Hr[R] ./ deg[R] for R in eachindex(Hr))
    end

    conf = get_empty_config()
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "data_unit", "Optimizer", "kcal")
    @test_throws ArgumentError DataLoader(Dict(""=>[1]), Dict(""=>[1]), Dict("" => 8), Dict("" => 8), conf)
end

@testset "DataLoader MD Eigs" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_empty_config()
    kp = h5read(joinpath(path, "eigenvalues_md.h5"), "kpoints")
    Es = h5read(joinpath(path, "eigenvalues_md.h5"), "eigenvalues")

    set_value!(conf, "train_data", "Optimizer", joinpath(path, "eigenvalues_md.h5"))
    set_value!(conf, "train_mode", "Optimizer", "MD")

    # Test 1: test MD training data with no validation
    dl = DataLoader(Dict(""=>[2, 3, 4]), Dict(""=>[1]), Dict("" => 32), Dict("" => 32), conf)
    
    @test typeof(dl.val_data) == typeof(dl.train_data)
    @test length(dl.val_data) == 0
    @test length(dl.train_data) == 3
    @test all([data.kp ≈ kp for data in dl.train_data])
    @test all([dl.train_data[i1].Es ≈ Es[:, :, i2] for (i1, i2) in zip(eachindex(dl.train_data), [2, 3, 4])])

    # Test 2: test MD training data with pc validation
    kp2, Es2 = Hamster.read_eigenval(joinpath(path, "EIGENVAL_gaas"), 8)
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "EIGENVAL_gaas"))
    dl = DataLoader(Dict(""=>[2, 3, 4]), Dict(""=>[1]), Dict("" => 32), Dict("" => 8), conf)
    
    @test typeof(dl.val_data) == typeof(dl.train_data)
    @test length(dl.val_data) == 1
    @test length(dl.train_data) == 3
    @test dl.val_data[1].kp ≈ kp2
    @test dl.val_data[1].Es ≈ Es2

    # Test 3: test MD training data MD validation
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "eigenvalues_md.h5"))
    set_value!(conf, "val_mode", "Optimizer", "MD")
    dl = DataLoader(Dict(""=>[2, 3, 4]), Dict(""=>[1, 6, 8]), Dict("" => 32), Dict("" => 32), conf)

    @test typeof(dl.val_data) == typeof(dl.train_data)
    @test length(dl.val_data) == 3
    @test length(dl.train_data) == 3
    @test all([data.kp ≈ kp for data in dl.val_data])
    @test all([dl.val_data[i1].Es ≈ Es[:, :, i2] for (i1, i2) in zip(eachindex(dl.val_data), [1, 6, 8])])
end

@testset "DataLoader Mixed Eigs" begin
    # Create two EigData objects with different Nε
    d1 = Hamster.EigData(rand(3, 10), rand(5, 10))
    d2 = Hamster.EigData(rand(3, 10), rand(6, 10))

    data = [d1, d2]
    neig, nk = Hamster.get_neig_and_nk(data)
    @test neig == 0
    @test nk == 0
end

@testset "DataLoader PC Hr" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_empty_config()
    Hr, Rs, deg = Hamster.read_hrdat(joinpath(path, "wannier90_hr.dat"))
    
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "wannier90_hr.dat"))
    set_value!(conf, "hr_fit", "Optimizer", true)

    # Test 1: test PC training data with no validation
    dl = DataLoader(Dict(""=>[]), Dict(""=>[]), Dict("" => 8), Dict("" => 8), conf)
    @test any(deg .> 1)
    @test all([dl.train_data[1].Hr[R] ≈ Hr[R] / deg[R] for R in eachindex(Hr)])
    @test length(dl.val_data) == 0
    @test typeof(dl.train_data) == typeof(dl.val_data)

    # Test 2: test PC training data with validation
    set_value!(conf, "val_data", "Optimizer", joinpath(path, "wannier90_hr.dat"))
    dl = DataLoader(Dict(""=>[]), Dict(""=>[]), Dict("" => 8), Dict("" => 8), conf)
    @test length(dl.val_data) == 1
    @test all([dl.val_data[1].Hr[R] ≈ Hr[R] / deg[R] for R in eachindex(Hr)])
    
    # Test 3: test get nk and neig
    @test Hamster.get_neig_and_nk(dl.train_data) == (0, 0)
end

@testset "DataLoader MD Hr" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_empty_config()
    Hr = h5read(joinpath(path, "md_hr.h5"), "Hr")
    
    set_value!(conf, "train_data", "Optimizer", joinpath(path, "md_hr.h5"))
    set_value!(conf, "hr_fit", "Optimizer", true)
    set_value!(conf, "train_mode", "Optimizer", "MD")

    dl = DataLoader(Dict(""=>[1, 3]), Dict(""=>[]), Dict(""=>8), Dict(""=>8), conf)
    @test length(dl.train_data) == 2
    @test all([dl.train_data[1].Hr[R] == Hr[:, :, R, 1] for R in axes(Hr, 3)])
    @test all([dl.train_data[2].Hr[R] == Hr[:, :, R, 3] for R in axes(Hr, 3)])
end
@testset "Number of bands and k-points of the data" begin
    d1 = Hamster.EigData(rand(3, 10), rand(5, 10))
    d2 = Hamster.EigData(rand(3, 10), rand(5, 10))
    d3 = Hamster.EigData(rand(3, 12), rand(5, 12))
    @test Hamster.get_neig_and_nk([d1, d2]) == (5, 10)
    # Same number of bands, different number of k-points
    @test Hamster.get_neig_and_nk([d1, d3]) == (0, 0)
    @test Hamster.get_neig_and_nk(Hamster.EigData[]) == (0, 0)
    # With a communicator, all ranks get the same result
    @test Hamster.get_neig_and_nk([d1, d2], comm) == (5, 10)
    @test Hamster.get_neig_and_nk([d1, d3], comm) == (0, 0)
    @test Hamster.get_neig_and_nk(Hamster.HrData[], comm) == (0, 0)
end

@testset "Unknown data modes" begin
    path = joinpath(@__DIR__, "test_files")
    @test_throws ArgumentError Hamster.get_eig_data("multi", path, 8)
    @test_throws ArgumentError Hamster.get_hr_data("multi", joinpath(path, "wannier90_hr.dat"))
    @test_throws ArgumentError Hamster.get_hr_data("universal", joinpath(path, "md_hr.h5"), inds=[1])
    # Without validation the mode is not used
    @test isempty(Hamster.get_hr_data("universal", joinpath(path, "md_hr.h5"), empty=true))
end

@testset "Eigenvalue weights from the data file" begin
    path = joinpath(@__DIR__, "test_files")
    kp = h5read(joinpath(path, "eigenvalues_md.h5"), "kpoints")
    Es = h5read(joinpath(path, "eigenvalues_md.h5"), "eigenvalues")
    nb, nk, _ = size(Es)
    W3 = reshape(collect(1.0:length(Es)), size(Es))
    dir = mktempdir()
    function load(W; mode="md", group="", bandmin=3, inds=[2, 4])
        file = joinpath(dir, "eig_weights.h5")
        isfile(file) && rm(file)
        h5open(file, "w") do f
            g = group == "" ? f : create_group(f, group)
            g["kpoints"] = kp
            g["eigenvalues"] = mode == "pc" ? Es[:, :, 1] : Es
            isnothing(W) || (g["weights"] = W)
        end
        return Hamster.get_eig_data(mode, file, nb - bandmin + 1; inds=inds, bandmin=bandmin, system=group)
    end

    @test all(d -> isempty(d.w), load(nothing))
    data = load(W3)
    @test data[1].w == W3[3:end, :, 2] && data[2].w == W3[3:end, :, 4]
    @test data[2].Es == Es[3:end, :, 4]
    @test load(W3[:, :, 1])[2].w == W3[3:end, :, 1]
    @test load(W3[:, 1, 1])[1].w == repeat(W3[3:end, 1, 1], 1, nk)
    @test load(W3, mode="universal", group="system_a")[2].w == W3[3:end, :, 4]
    @test load(W3[:, :, 1], mode="pc", bandmin=1)[1].w == W3[:, :, 1]

    @test_throws ArgumentError load(W3[:, 1:end-1, 1])
    @test_throws ArgumentError load(-W3)
    @test_throws ArgumentError load(fill(NaN, nb))
    @test_throws ArgumentError load(vcat(ones(2), zeros(nb - 2)))
end

@testset "k-points of the structures in an HDF5 eigenvalue file" begin
    mktempdir() do dir
        file = joinpath(dir, "eig.h5")
        ks = [0.0 0.5; 0.0 0.0; 0.0 0.5]
        Es = reshape(collect(1.0:12.0), 3, 2, 2)
        h5open(file, "w") do f
            f["one/kpoints"] = reshape(ks, 3, 2, 1)           # one set of k-points for all structures
            f["one/eigenvalues"] = Es
            f["each/kpoints"] = cat(ks, 2 .* ks, dims=3)      # one set per structure
            f["each/eigenvalues"] = Es
        end
        one = Hamster.read_eigenvalue_data_from_path(file, [1, 2], 1:3, 3, system="one")
        @test all(d -> d.kp == ks, one) && one[2].Es == Es[:, :, 2]
        each = Hamster.read_eigenvalue_data_from_path(file, [2], 2:3, 3, system="each")
        @test only(each).kp == 2 .* ks && only(each).Es == Es[2:3, :, 2]
    end
end
