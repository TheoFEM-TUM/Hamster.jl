@testset "Standard PC calculation" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_std"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))

    prof = withenv(() -> Hamster.main(comm, conf, rank=rank), "OMP_NUM_THREADS" => "4")
    Es_tb = read_from_file("Es.dat")
    _, Es_dft, _ = Hamster.read_eigenval(conf("kpoints"), 8)
    @test mean(abs.(Es_tb .- Es_dft)) < 0.3
    @test !occursin("OMP_NUM_THREADS", read("hamster.out", String))
    rm("hamster.out"); rm("Es.dat")
end

@testset "Standard PC calculation (SOC+current)" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_std"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "init_params", "SOC", "zeros")
    set_value!(conf, "write_current", true)

    prof = Hamster.main(comm, conf, rank=rank)
    Es_tb = read_from_file("Es.dat")
    @test size(Es_tb, 1) == 16

    Cx, Cy, Cz, Rs_c = read_current(comm, 1; filename="ham.h5", space="r")
    @test all([size(Cx[R]) == (16, 16) for R in eachindex(Cx)])
    @test all([size(Cy[R]) == (16, 16) for R in eachindex(Cy)])
    @test all([size(Cz[R]) == (16, 16) for R in eachindex(Cz)])

    orbitals = h5read("ham.h5", "basis")
    ga = repeat(["Ga-sp3dr2↑", "Ga-sp3dr2↓"], 4)
    as = repeat(["As-sp3dr2↑", "As-sp3dr2↓"], 4)
    @test orbitals == vcat(ga, as)

    rm("hamster.out"); rm("Es.dat"); rm("ham.h5")
end

@testset "Standard MD calculation" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_std_md"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "poscar", "Supercell", joinpath(path, "POSCAR_md"))
    set_value!(conf, "xdatcar", "Supercell", joinpath(path, "XDATCAR"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", joinpath(path, "eigenval.h5"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    set_value!(conf, "write_hk", true)
    set_value!(conf, "write_hr", true)
    set_value!(conf, "write_current", true)


    prof = Hamster.main(comm, conf, rank=rank)
    Es_dft = h5read(joinpath(path, "eigenval.h5"), "eigenvalues")
    Es_tb = h5read("eval_eigenval.h5", "eigenvalues")
    inds = h5read("eval_eigenval.h5", "config_inds")
    @test sort(inds) == sort(h5read("hamster_out.h5", "config_inds"))
    # The eigenvalues are also collected in Es.dat (along the last dimension, in the order of the configurations)
    @test size(read_from_file("Es.dat"))[end] == length(inds)
    for (i, ind) in enumerate(inds)
        @test mean(abs.(Es_dft[:, :, ind] .- Es_tb[:, :, i])) < 0.3

        Hr, Rs = read_ham(comm, ind, space="r")
        Hk, ks = read_ham(comm, ind, space="k")
        Hk_r = get_hamiltonian(Hr, Rs, ks)

        Es, _ = diagonalize(Matrix.(Hk))
        Es_r, _ = diagonalize(Matrix.(Hk_r))
        
        @test Es_tb[:, :, i] ≈ Es
        @test Es_tb[:, :, i] ≈ Es_r

        Cx, Cy, Cz, Rs_c = read_current(comm, ind; filename="ham.h5", space="r")
        @test Rs == Rs_c
        @test length(Cx) == length(Hr)
        @test length(Cy) == length(Hr)
        @test length(Cz) == length(Hr)
        @test all([size(Cx[R]) == size(Hr[R]) for R in eachindex(Hr)])
        @test all([size(Cy[R]) == size(Hr[R]) for R in eachindex(Hr)])
        @test all([size(Cz[R]) == size(Hr[R]) for R in eachindex(Hr)])
    end

    rm("hamster.out"); rm("hamster_out.h5"); rm("Es.dat"); rm("ham.h5"); rm("eval_eigenval.h5")
end
@testset "Temporary folder of a run" begin
    path = joinpath(@__DIR__, "test_files")
    conf = get_config(filename = joinpath(path, "hconf_std"))
    set_value!(conf, "poscar", joinpath(path, "POSCAR_gaas"))
    set_value!(conf, "rllm_file", joinpath(path, "rllm.dat"))
    set_value!(conf, "kpoints", joinpath(path, "EIGENVAL_gaas"))
    set_value!(conf, "init_params", joinpath(path, "params.dat"))
    mktempdir() do dir
        cd(dir) do
            mkdir("tmp"); write(joinpath("tmp", "keep.txt"), "user data")
            Hamster.main(comm, conf, rank=rank)
            @test read(joinpath("tmp", "keep.txt"), String) == "user data"
            @test isfile("Es.dat")
            @test !any(startswith("hamster_tmp_"), readdir())
            @test Hamster.TEMP_DIR[] == "tmp"

            set_value!(conf, "init_params", "missing_params.dat")
            @test_throws ErrorException Hamster.main(comm, conf, rank=rank)
            @test !any(startswith("hamster_tmp_"), readdir())
            @test Hamster.TEMP_DIR[] == "tmp"
        end
    end
end

@testset "k-points of the config" begin
    conf = get_empty_config()
    kpoints(value) = (set_value!(conf, "kpoints", value); Hamster.get_kpoints_from_config(conf))
    @test kpoints("Gamma") == zeros(3, 1) && kpoints("gamma") == zeros(3, 1)
    mktempdir() do dir
        ks = [0.0 0.5; 0.0 0.0; 0.0 0.5]
        h5write(joinpath(dir, "kpoints.h5"), "kpoints", ks)
        @test kpoints(joinpath(dir, "kpoints.h5")) == ks
        @test_throws r"kpoints = .*missing.h5: no such file" kpoints(joinpath(dir, "missing.h5"))
        @test_throws r"kpoints = my_gamma.dat: unknown format" kpoints("my_gamma.dat")
    end
end
