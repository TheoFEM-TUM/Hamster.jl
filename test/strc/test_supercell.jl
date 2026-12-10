path = joinpath(@__DIR__, "test_files")

@testset "Test Config indices" begin
    # Test 1: no validation, no Nconf_min
    conf = get_empty_config()
    set_value!(conf, "Nconf", "Supercell", 100)
    set_value!(conf, "Nconf_min", "Supercell", 1)
    set_value!(conf, "Nconf_max", "Supercell", 1000)
    config_indices, _ = Hamster.get_config_index_sample("", conf)
    @test length(unique(config_indices)) == 100
    @test all(i->1 ≤ i ≤ 1000, config_indices)

    # Test 2: no validation, Nconf_min set to 100, no Config
    config_indices, _ = Hamster.get_config_index_sample(""; Nconf=100, Nconf_min=100, Nconf_max=1000)
    @test length(unique(config_indices)) == 100
    @test all(i->100 ≤ i ≤ 1000, config_indices)

    # Test 3: validation with ratio 0.2, Nconf_min set to 100
    train_indices, val_indices = Hamster.get_config_index_sample(""; Nconf=100, Nconf_min=75, Nconf_max=1000, val_ratio=0.2, validate=true, val_mode="md", train_mode="md")
    @test length(unique(train_indices)) == 100
    @test length(unique(val_indices)) == 20
    @test all(i->75 ≤ i ≤ 1000, train_indices)
    @test all(i->75 ≤ i ≤ 1000, val_indices)
    @test isempty(intersect(train_indices, val_indices))

    # Test 4: Test no args, train_inds should be one and val_inds empty
    train_indices, val_indices = Hamster.get_config_index_sample("")
    @test train_indices == [1]
    @test isempty(val_indices)
    
    # Test 5: If validate and Nconf=1 should return [1] for val_indices
    conf = get_empty_config()
    set_value!(conf, "validate", "Optimizer", true)
    train_indices, val_indices = Hamster.get_config_index_sample("", conf)
    @test train_indices == val_indices == [1]

    # Test 6: Test md validation with pc training
    train_indices, val_indices = Hamster.get_config_index_sample(""; Nconf=10, Nconf_max=100, validate=true, val_mode="md")
    @test train_indices == [1]
    @test length(val_indices) == 10

    # Test 7: Test providing indices
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", "1 3 4")
    train_indices, val_indices = Hamster.get_config_index_sample("", conf, train_mode="md")
    @test train_indices == [1, 3, 4]
    @test val_indices == Int64[]

    # Test 8: Test providing val indices and train indices partially
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", "1")
    set_value!(conf, "val_config_inds", "Supercell", "2")
    train_indices, val_indices = Hamster.get_config_index_sample("", conf, train_mode="md", val_mode="md", validate=true, Nconf=10, Nconf_max=100, val_ratio=0.2)
    @test train_indices[1] == 1
    @test length(train_indices) == 10
    @test val_indices[1] == 2
    @test length(val_indices) == 2

    # Test 9: Test reading indices from *.dat file
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", joinpath(path, "config_inds.dat"))
    set_value!(conf, "val_config_inds", "Supercell", joinpath(path, "config_inds.dat"))
    train_indices, val_indices = Hamster.get_config_index_sample("", conf, train_mode="md", val_mode="md", validate=true)
    @test train_indices == [2, 5, 6]
    @test val_indices == [2, 5, 6]

    # Test 10: Test reading indices from *.h5 file
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", joinpath(path, "config_inds.h5"))
    set_value!(conf, "val_config_inds", "Supercell", joinpath(path, "config_inds.h5"))
    train_indices, val_indices = Hamster.get_config_index_sample("", conf, train_mode="md", val_mode="md", validate=true)
    @test train_indices == [2, 5, 6]
    @test val_indices == [2, 5, 6]

    # Test 10a: A _PC system without val_config_inds in the *.h5 file (e.g. hamster_out.h5 of a run with pc_weight_val = 0)
    inds_file = joinpath(mktempdir(), "conf_inds.h5")
    h5write(inds_file, "CsBaBr_3/train_config_inds", [2, 5, 6])
    h5write(inds_file, "CsBaBr_3/val_config_inds", [7, 8])
    h5write(inds_file, "CsBaBr_3_PC/train_config_inds", [1])
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", inds_file)
    set_value!(conf, "val_config_inds", "Supercell", inds_file)
    kwargs = (train_mode="md", val_mode="md", validate=true, Nconf=3, Nconf_max=100, val_ratio=0.2, pc_weight=1)
    @test Hamster.get_config_index_sample("CsBaBr_3", conf; kwargs...) == ([2, 5, 6], [7, 8])
    @test Hamster.get_config_index_sample("CsBaBr_3_PC", conf; kwargs..., pc_weight_val=0) == ([1], [])
    @test Hamster.get_config_index_sample("CsBaBr_3_PC", conf; kwargs..., pc_weight_val=1) == ([1], [1])

    # Test 10b: Partially provided train indices are topped up without duplicates
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", "1 2 3")
    train_indices, _ = Hamster.get_config_index_sample("", conf, train_mode="md", Nconf=10, Nconf_min=1, Nconf_max=10)
    @test train_indices[1:3] == [1, 2, 3]
    @test sort(train_indices) == collect(1:10)

    # Test 10c: More provided val indices than Nconf * val_ratio does not throw
    conf = get_empty_config()
    set_value!(conf, "val_config_inds", "Supercell", "4 5 6")
    train_indices, val_indices = Hamster.get_config_index_sample("", conf, train_mode="md", val_mode="md", validate=true, Nconf=5, Nconf_max=100, val_ratio=0.2)
    @test length(train_indices) == 5
    @test val_indices == [4, 5, 6]

    # Test 11: Test splitting indices into chunks (basic functionality)
    indices = collect(1:9)
    @test Hamster.split_indices_into_chunks(indices, 3, rank=0) == [1, 2, 3]
    @test Hamster.split_indices_into_chunks(indices, 3, rank=1) == [4, 5, 6]
    @test Hamster.split_indices_into_chunks(indices, 3, rank=2) == [7, 8, 9]

    # Test 12: Empty list
    indices = []
    @test Hamster.split_indices_into_chunks(indices, 1, rank=0) == []

    # Test 13: Out of range
    indices = [1, 2]
    @test Hamster.split_indices_into_chunks(indices, 3, rank=0) == [1]
    @test Hamster.split_indices_into_chunks(indices, 3, rank=1) == [2]
    @test Hamster.split_indices_into_chunks(indices, 3, rank=2) == []

    # Test 14: test index splitting with system dict
    indices = Dict(
        "A" => [1, 2, 3, 4],
        "B" => [10, 11],
        "C" => [100, 101, 102]
    )

    chunks = [Hamster.split_indices_into_chunks(indices, 2; rank=i) for i in 0:1]

    # Check that all chunks together reproduce original data
    combined = Dict{String, Vector{Int}}()
    for chunk in chunks
        for (sys, vals) in chunk
            push!(get!(combined, sys, Int[]), vals...)
        end
    end
    for (sys, vals) in indices
        @test sort(combined[sys]) == sort(vals)
    end

    chunks = [Hamster.split_indices_into_chunks(indices, 3; rank=i) for i in 0:2]
    total_configs = sum(length(v) for chunk in chunks for v in values(chunk))
    @test total_configs == sum(length(v) for v in values(indices))

    empty_indices = Dict{String, Vector{Int}}()
    res = Hamster.split_indices_into_chunks(empty_indices, 4; rank=0)
    @test res == Dict{String, Vector{Int}}()

    res = Hamster.split_indices_into_chunks(indices, 2; rank=5)
    @test res == Dict{String, Vector{Int}}()

    # For a simple input, verify rough balance
    simple = Dict("X" => collect(1:10))
    chunks = [Hamster.split_indices_into_chunks(simple, 3; rank=i) for i in 0:2]
    sizes = [sum(length(v) for v in values(c)) for c in chunks]
    @test maximum(sizes) - minimum(sizes) ≤ 1

    # Default (balance_ranks = false): contiguous chunks of the (system, configuration) pairs as on main
    ordered = OrderedDict("A" => [1, 2, 3], "B" => [4, 5], "C" => [6])
    @test Hamster.split_indices_into_chunks(ordered, 2, rank=0) == OrderedDict("A" => [1, 2, 3])
    @test Hamster.split_indices_into_chunks(ordered, 2, rank=1) == OrderedDict("B" => [4, 5], "C" => [6])
    @test !Hamster.get_balance_ranks(get_empty_config())

    # With costs (balance_ranks = true): the largest structures first, each onto the least loaded rank
    costs = Dict("A" => 1.0, "B" => 1.0, "C" => 10.0)
    @test Hamster.split_indices_into_chunks(ordered, 2, costs, rank=0) == OrderedDict("C" => [6])
    @test Hamster.split_indices_into_chunks(ordered, 2, costs, rank=1) == OrderedDict("A" => [1, 2, 3], "B" => [4, 5])
end

@testset "get_number_of_bands_per_structure" begin
    # Mock input data
    bases = [
        rand(10),  # system A, config 1
        rand(10),  # system A, config 2
        rand(8),   # system B, config 1
        rand(8)    # system B, config 2
    ]

    indices = OrderedDict(
        "A" => [1, 2],
        "B" => [3, 4]
    )

    # --- Test 1: Basic case (no SOC) ---
    result = Hamster.get_number_of_bands_per_structure(bases, indices)
    @test result == Dict("A" => 10, "B" => 8)

    # --- Test 2: With SOC doubling ---
    result_soc = Hamster.get_number_of_bands_per_structure(bases, indices; soc=true)
    @test result_soc == Dict("A" => 20, "B" => 16)

    # --- Test 3: Inconsistent basis lengths should trigger an assertion ---
    bases_bad = [
        rand(10),  # system A, config 1
        rand(12),  # system A, config 2 (inconsistent)
        rand(8),
        rand(8)
    ]
    @test_throws AssertionError Hamster.get_number_of_bands_per_structure(bases_bad, indices)

    # --- Test 4: Single system, single config ---
    bases_single = [rand(5)]
    indices_single = Dict("C" => [1])
    result_single = Hamster.get_number_of_bands_per_structure(bases_single, indices_single)
    @test result_single == Dict("C" => 5)

    # --- Test 5: SOC + single system ---
    result_single_soc = Hamster.get_number_of_bands_per_structure(bases_single, indices_single; soc=true)
    @test result_single_soc == Dict("C" => 10)
end

@testset "Multiple Structures from XDATCAR" begin
    # Test 1: Test basic functionality
    conf = get_empty_config()
    set_value!(conf, "XDATCAR", "Supercell", joinpath(path, "XDATCAR_gaas"))
    set_value!(conf, "POSCAR", "Supercell", joinpath(path, "SC_POSCAR_gaas"))
    set_value!(conf, "Nconf", "Supercell", 10)
    set_value!(conf, "Nconf_min", "Supercell", 100)
    set_value!(conf, "Nconf_max", "Supercell", 200)

    poscar = Hamster.read_poscar(Hamster.get_sc_poscar(conf))
    lattice, configs = Hamster.read_xdatcar(Hamster.get_xdatcar(conf), frac=false)

    config_indices, _ = Hamster.get_config_index_sample("", conf)
    strcs = get_structures(conf, mode="md", config_indices=config_indices)

    @test length(strcs) == 10

    correct_atom_types = map(eachindex(strcs)) do n
        Hamster.get_ion_types(strcs[n].ions) == poscar.atom_types
    end
    @test all(correct_atom_types)

    rs_ion = Hamster.frac_to_cart(poscar.rs_atom, poscar.lattice)
    Ts = Hamster.frac_to_cart(Hamster.get_translation_vectors(1), lattice)
    correct_atom_positions = Bool[]
    for n in eachindex(strcs), iion in eachindex(strcs[n].ions)
        push!(correct_atom_positions, strcs[n].ions[iion].pos ≈ rs_ion[:, iion])
        
        r_ion = strcs[n].ions[iion].pos - strcs[n].ions[iion].dist
        rmin = findmin([Hamster.normdiff(r_ion, configs[:, iion, config_indices[n]], Ts[:, R]) for R in axes(Ts, 2)])[1]
        push!(correct_atom_positions, rmin ≈ 0.)
    end
    @test all(correct_atom_positions)

    # Test 2: Test empty index list
    strcs = get_structures(conf, mode="md", config_indices=[])
    @test isempty(strcs)
    strcs = get_structures(conf, mode="pc", config_indices=[])
    @test isempty(strcs)
end

@testset "Multiple Structures from h5 file" begin
    # Test 1: Test basic functionality
    conf = get_empty_config()
    set_value!(conf, "XDATCAR", "Supercell", joinpath(path, "xdatcar_gaas.h5"))
    set_value!(conf, "POSCAR", "Supercell", joinpath(path, "SC_POSCAR_gaas"))
    set_value!(conf, "Nconf", "Supercell", 10)
    set_value!(conf, "Nconf_min", "Supercell", 100)
    set_value!(conf, "Nconf_max", "Supercell", 200)

    poscar = Hamster.read_poscar(Hamster.get_sc_poscar(conf))
    lattice, configs = Hamster.read_xdatcar(joinpath(path, "XDATCAR_gaas"), frac=false)

    config_indices, _ = Hamster.get_config_index_sample("", conf)
    strcs = get_structures(conf, mode="md", config_indices=config_indices)

    @test length(strcs) == 10

    correct_atom_types = map(eachindex(strcs)) do n
        Hamster.get_ion_types(strcs[n].ions) == poscar.atom_types
    end
    @test all(correct_atom_types)

    rs_ion = Hamster.frac_to_cart(poscar.rs_atom, poscar.lattice)
    Ts = Hamster.frac_to_cart(Hamster.get_translation_vectors(1), lattice)
    correct_atom_positions = Bool[]
    for n in eachindex(strcs), iion in eachindex(strcs[n].ions)
        push!(correct_atom_positions, strcs[n].ions[iion].pos ≈ rs_ion[:, iion])
        
        r_ion = strcs[n].ions[iion].pos - strcs[n].ions[iion].dist
        rmin = findmin([Hamster.normdiff(r_ion, configs[:, iion, config_indices[n]], Ts[:, R]) for R in axes(Ts, 2)])[1]
        push!(correct_atom_positions, rmin ≈ 0.)
    end
    @test all(correct_atom_positions)

    # Test 2: Test empty index list
    strcs = get_structures(conf, mode="md", config_indices=[])
    @test isempty(strcs)
    strcs = get_structures(conf, mode="pc", config_indices=[])
    @test isempty(strcs)
end
@testset "Universal h5 file and filtered config indices" begin
    strc_file = joinpath(path, "structures_universal.h5")  # CsBaBr_3, CsBaCl_3 (10 configs each), CsBaBr_3_PC
    inds_dir = mktempdir()
    inds_file = joinpath(inds_dir, "inds.h5")
    h5open(inds_file, "w") do f
        f["CsBaBr_3/train_config_inds"] = [1, 2, 3]
        f["CsBaBr_3/val_config_inds"] = [4, 5]
        f["CsBaCl_3/train_config_inds"] = collect(1:8)  # no val_config_inds
    end

    # Test 1: read_config_inds from the different sources
    read_inds(system, value, dataset; kw...) = Hamster.read_config_inds(value, "config_inds", dataset; system=system, kw...)
    @test read_inds("", [3, 1], "train_config_inds") == [3, 1]
    @test read_inds("", "none", "train_config_inds") == Int64[]
    @test read_inds("", joinpath(path, "config_inds.dat"), "train_config_inds") == [2, 5, 6]
    @test read_inds("", joinpath(path, "config_inds.h5"), "train_config_inds") == [2, 5, 6]
    @test read_inds("CsBaBr_3", inds_file, "val_config_inds") == [4, 5]
    @test read_inds("CsBaCl_3", inds_file, "val_config_inds", missing_ok=true) == Int64[]
    @test_throws Exception read_inds("CsBaCl_3", inds_file, "val_config_inds")

    # Test 2: Systems are the groups of the h5 file, PC systems only with pc_weight
    conf = get_empty_config()
    set_value!(conf, "XDATCAR", "Supercell", strc_file)
    @test Hamster.get_systems(conf) == ["CsBaBr_3", "CsBaCl_3"]
    # sim_mat: precalculated similarities by default with more than one system, on the fly with one (as main)
    @test Hamster.get_ml_sim_mat(conf) && !Hamster.get_ml_sim_mat(get_empty_config())
    one_system = get_empty_config()
    set_value!(one_system, "XDATCAR", "Supercell", strc_file)
    set_value!(one_system, "systems", "CsBaBr_3")
    @test Hamster.get_systems(one_system) == ["CsBaBr_3"] && !Hamster.get_ml_sim_mat(one_system)
    set_value!(one_system, "sim_mat", "ML", true)
    @test Hamster.get_ml_sim_mat(one_system)
    set_value!(conf, "sim_mat", "ML", false)
    @test !Hamster.get_ml_sim_mat(conf)
    set_value!(conf, "pc_weight", "Supercell", 1)
    set_value!(conf, "Nconf", "Supercell", 1)
    @test Hamster.get_systems(conf) == ["CsBaBr_3", "CsBaBr_3_PC", "CsBaCl_3"]

    # Test 3: Filtered sampling excludes train and val indices
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", "1 2 3")
    set_value!(conf, "val_config_inds", "Supercell", "4 5")
    config_indices = Hamster.get_filtered_config_index_sample("", conf, Nconf=3, Nconf_min=1, Nconf_max=10)
    @test length(config_indices) == 3
    @test all(i -> 6 ≤ i ≤ 10, config_indices)
    config_indices = @test_logs (:warn, r"only 5 configurations remain") Hamster.get_filtered_config_index_sample("", conf, Nconf=100, Nconf_min=1, Nconf_max=10)
    @test config_indices == collect(6:10)

    # Test 4: Standard run indices per system with filter_config_inds
    conf = get_empty_config()
    set_value!(conf, "XDATCAR", "Supercell", strc_file)
    set_value!(conf, "Nconf", "Supercell", 4)
    set_value!(conf, "Nconf_max", "Supercell", 100)
    set_value!(conf, "config_inds", "Supercell", inds_file)
    set_value!(conf, "val_config_inds", "Supercell", inds_file)
    set_value!(conf, "filter_config_inds", "Supercell", "true")
    @test Hamster.get_filter_config_inds(conf)
    systems = Hamster.get_systems(conf)
    config_inds, val_inds = @test_logs (:warn, r"CsBaCl_3: only 2") Hamster.get_config_inds_for_systems(systems, MPI.COMM_WORLD, conf, optimize=false)
    @test length(config_inds["CsBaBr_3"]) == 4
    @test all(i -> 6 ≤ i ≤ 10, config_inds["CsBaBr_3"])
    @test config_inds["CsBaCl_3"] == [9, 10]
    @test all(isempty, values(val_inds))

    # Test 5: Without filter_config_inds, the provided train indices are used
    set_value!(conf, "filter_config_inds", "Supercell", "false")
    set_value!(conf, "val_config_inds", "Supercell", "none")
    @test !Hamster.get_filter_config_inds(conf)
    config_inds, _ = Hamster.get_config_inds_for_systems(systems, MPI.COMM_WORLD, conf, optimize=false)
    @test config_inds["CsBaBr_3"][1:3] == [1, 2, 3]
    @test config_inds["CsBaCl_3"][1:8] == collect(1:8)

    # Test 6: Structures in universal mode are built from the system group
    rs_atom, lattice, configs = h5open(strc_file, "r") do f
        read(f["CsBaBr_3/rs_atom"]), read(f["CsBaBr_3/lattice"]), read(f["CsBaBr_3/configs"])
    end
    strcs = get_structures(conf, mode="universal", system="CsBaBr_3", config_indices=[2, 7])
    @test length(strcs) == 2
    rs_ion = Hamster.frac_to_cart(rs_atom, lattice)
    Ts = Hamster.frac_to_cart(Hamster.get_translation_vectors(1), lattice)
    correct_atom_positions = Bool[]
    for (n, index) in enumerate([2, 7]), iion in eachindex(strcs[n].ions)
        push!(correct_atom_positions, strcs[n].ions[iion].pos ≈ rs_ion[:, iion])
        r_ion = strcs[n].ions[iion].pos - strcs[n].ions[iion].dist
        r_config = Hamster.frac_to_cart(configs[:, iion, index], lattice)
        push!(correct_atom_positions, isapprox(minimum(Hamster.normdiff(r_ion, r_config, Ts[:, R]) for R in axes(Ts, 2)), 0, atol=1e-8))
    end
    @test all(correct_atom_positions)
end

@testset "Separate validation set config indices" begin
    strc_file = joinpath(path, "structures_universal.h5")  # CsBaBr_3, CsBaCl_3 (10 configs each), CsBaBr_3_PC
    inds_file = joinpath(mktempdir(), "inds.h5")
    h5open(inds_file, "w") do f
        f["CsBaBr_3/train_config_inds"] = [1, 2, 3]
        f["CsBaBr_3/val_config_inds"] = [4, 5]
        # no CsBaCl_3 group (validation-only system)
    end

    # With val_xdatcar, the validation indices are val_config_inds of the system, else all configurations of the file;
    # the PC system only with pc_weight_val
    conf = get_empty_config()
    set_value!(conf, "XDATCAR", "Supercell", strc_file)
    set_value!(conf, "val_xdatcar", "Supercell", strc_file)
    set_value!(conf, "Nconf", "Supercell", 4)
    set_value!(conf, "Nconf_max", "Supercell", 10)
    set_value!(conf, "config_inds", "Supercell", inds_file)
    set_value!(conf, "val_config_inds", "Supercell", inds_file)
    set_value!(conf, "train_mode", "Optimizer", "universal")
    set_value!(conf, "val_mode", "Optimizer", "universal")
    for tag in ("train_data", "val_data")                   # universal fits need HDF5 data (not read here)
        set_value!(conf, tag, "Optimizer", joinpath(dirname(inds_file), "data.h5"))
    end
    @test Hamster.separate_val_structures(conf) && Hamster.get_validate(conf)
    val_inds = cd(mktempdir()) do
        inds = Hamster.separate_val_config_inds(conf, MPI.COMM_WORLD, write_output=true)
        for system in keys(inds)
            @test h5read("hamster_out.h5", "$system/val_config_inds") == inds[system]
        end
        inds
    end
    @test sort(collect(keys(val_inds))) == ["CsBaBr_3", "CsBaCl_3"]
    @test val_inds["CsBaBr_3"] == [4, 5]
    @test val_inds["CsBaCl_3"] == collect(1:10)
    set_value!(conf, "pc_weight_val", "Supercell", 1)
    @test Hamster.separate_val_config_inds(conf, MPI.COMM_WORLD)["CsBaBr_3_PC"] == [1]
    # pc_only_val: only the PC systems, the supercell systems are left out
    set_value!(conf, "pc_only_val", "Supercell", true)
    @test Hamster.separate_val_config_inds(conf, MPI.COMM_WORLD) == Dict("CsBaBr_3_PC" => [1])

    # The old name of the tag (xdatcar_val) still works
    config_file = joinpath(mktempdir(), "hconf")
    write(config_file, "begin Supercell\n  xdatcar_val = $strc_file\nend\n")
    conf = @test_logs (:warn, r"xdatcar_val") match_mode=:any get_config(filename=config_file)
    @test Hamster.get_val_xdatcar(conf) == strc_file
end

@testset "Checks of configuration indices" begin
    calc_path = joinpath(@__DIR__, "..", "calc", "test_files")
    @test_throws "Nconf = 10 configurations are requested" Hamster.get_config_index_sample(Nconf=10, Nconf_max=5, train_mode="md")
    @test_throws "validation set needs 4 configurations" Hamster.get_config_index_sample(Nconf=8, Nconf_max=10, val_ratio=0.5,
                                                                                         validate=true, train_mode="md", val_mode="md")
    conf = get_empty_config()
    set_value!(conf, "config_inds", "Supercell", "inds.txt")
    @test_throws "config_inds = inds.txt: unknown format" Hamster.get_config_index_sample(conf, train_mode="md")
    conf = get_empty_config()
    set_value!(conf, "val_config_inds", "Supercell", "2 3 4")
    _, val_indices = Hamster.get_config_index_sample(conf, Nconf=4, Nconf_max=10, val_ratio=0.25, validate=true,
                                                     train_mode="md", val_mode="md")
    @test val_indices == [2, 3, 4]

    conf = get_empty_config()
    set_value!(conf, "xdatcar", "Supercell", joinpath(calc_path, "XDATCAR"))
    set_value!(conf, "poscar", "Supercell", joinpath(calc_path, "POSCAR_md"))
    @test Hamster.number_of_trajectory_frames(joinpath(calc_path, "XDATCAR")) == 10
    @test Hamster.config_inds_error([1, 10], Int64[], conf, optimize=false) == ""
    @test occursin("configurations 11 are not in", Hamster.config_inds_error([1, 11], Int64[], conf, optimize=false))
    set_value!(conf, "Nconf_max", "Supercell", 20)
    @test occursin("Nconf_max = 20, but", Hamster.config_inds_error([1], Int64[], conf, optimize=false))
    set_value!(conf, "Nconf_max", "Supercell", 10)
    set_value!(conf, "train_mode", "Optimizer", "md")
    set_value!(conf, "train_data", "Optimizer", joinpath(calc_path, "EIGENVAL_gaas"))
    @test occursin("md mode needs an HDF5 file", Hamster.config_inds_error([1], Int64[], conf, optimize=true))
    set_value!(conf, "train_data", "Optimizer", joinpath(calc_path, "eigenval.h5"))
    @test Hamster.config_inds_error([3, 1], Int64[], conf, optimize=true) == ""

    # Structures and eigenvalues follow the order of the indices, also for a list of all configurations
    inds = collect(10:-1:1)
    strcs = get_structures(conf, mode="md", config_indices=collect(1:10))
    strcs_reversed = get_structures(conf, mode="md", config_indices=inds)
    @test all(n -> strcs_reversed[n].ions[1].dist ≈ strcs[inds[n]].ions[1].dist, eachindex(inds))
    data = Hamster.read_eigenvalue_data_from_path(joinpath(calc_path, "eigenval.h5"), collect(1:10), 1:32, 32)
    data_reversed = Hamster.read_eigenvalue_data_from_path(joinpath(calc_path, "eigenval.h5"), inds, 1:32, 32)
    @test all(n -> data_reversed[n].Es ≈ data[inds[n]].Es, eachindex(inds))

    # Configurations are counted (the numbers in the file can be renumbered, e.g. after subsampling)
    mktempdir() do dir
        lines = readlines(joinpath(calc_path, "XDATCAR"))
        iconfig = 0
        renumbered = map(lines) do line
            Hamster.is_configuration_line(line) || return line
            iconfig += 1
            return "Direct configuration=     $(3iconfig)"
        end
        write(joinpath(dir, "XDATCAR"), join(renumbered, "\n") * "\n")
        @test Hamster.number_of_trajectory_frames(joinpath(dir, "XDATCAR")) == 10
        @test Hamster.read_xdatcar(joinpath(dir, "XDATCAR"))[2] ≈ Hamster.read_xdatcar(joinpath(calc_path, "XDATCAR"))[2]
    end
end

@testset "Validation structures from a trajectory of their own" begin
    calc_path = joinpath(@__DIR__, "..", "calc", "test_files")
    mktempdir() do dir
        inds_file = joinpath(dir, "inds.h5")
        h5open(inds_file, "w") do f
            f["train_config_inds"] = [1, 2]
            g = create_group(f, "gaas")
            g["train_config_inds"] = [3]
            g["val_config_inds"] = [4, 5]
        end
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds", system="gaas") == [3]
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds", system="cspbbr3") == [1, 2]
        @test Hamster.read_config_inds(inds_file, "config_inds", "train_config_inds") == [1, 2]
        @test Hamster.read_config_inds(inds_file, "val_config_inds", "val_config_inds", system="gaas") == [4, 5]
        @test_throws "and no dataset cspbbr3/val_config_inds" Hamster.read_config_inds(inds_file, "val_config_inds",
                                                                                         "val_config_inds", system="cspbbr3")

        conf = get_empty_config()
        set_value!(conf, "xdatcar", "Supercell", joinpath(calc_path, "XDATCAR"))
        set_value!(conf, "poscar", "Supercell", joinpath(calc_path, "POSCAR_md"))
        set_value!(conf, "Nconf", "Supercell", 10)
        set_value!(conf, "Nconf_max", "Supercell", 10)
        set_value!(conf, "train_mode", "Optimizer", "md")
        set_value!(conf, "train_data", "Optimizer", joinpath(calc_path, "eigenval.h5"))
        set_value!(conf, "val_data", "Optimizer", joinpath(calc_path, "eigenval.h5"))
        set_value!(conf, "val_xdatcar", "Supercell", joinpath(calc_path, "XDATCAR"))
        @test Hamster.get_validate(conf) && Hamster.separate_val_structures(conf)
        @test Hamster.get_val_poscar(conf) == joinpath(calc_path, "POSCAR_md")
        train, val = Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        @test train[""] == collect(1:10) && val[""] == collect(1:10)
        set_value!(conf, "val_config_inds", "Supercell", "2 4")
        @test Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)[2][""] == [2, 4]
        set_value!(conf, "val_config_inds", "Supercell", "2 11")
        @test_throws "validation configurations 11 are not in" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        set_value!(conf, "val_config_inds", "Supercell", "none")
        set_value!(conf, "val_xdatcar", "Supercell", joinpath(dir, "missing.h5"))
        @test_throws "val_xdatcar = $(joinpath(dir, "missing.h5")): file not found" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        set_value!(conf, "val_mode", "Optimizer", "pc")
        @test_throws "need val_mode = md or universal" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
    end
end

@testset "Layout of trajectories and data files" begin
    calc_path = joinpath(@__DIR__, "..", "calc", "test_files")
    mktempdir() do dir
        md_file, universal_file = joinpath(dir, "md.h5"), joinpath(dir, "universal.h5")
        md_data, universal_data = joinpath(dir, "md_eig.h5"), joinpath(dir, "universal_eig.h5")
        lattice, configs = Hamster.read_xdatcar(joinpath(calc_path, "XDATCAR"))
        h5open(md_file, "w") do f
            f["positions"] = configs[:, :, 1:2]; f["lattice"] = lattice
        end
        h5open(universal_file, "w") do f
            for system in ("a", "b")
                g = create_group(f, system)
                g["positions"] = configs[:, :, 1:2]; g["lattice"] = repeat(lattice, 1, 1, 2); g["atom_types"] = ones(UInt8, 8)
            end
        end
        h5open(md_data, "w") do f
            f["kpoints"] = zeros(3, 1); f["eigenvalues"] = zeros(4, 1, 2)
        end
        h5open(universal_data, "w") do f
            g = create_group(f, "a")
            g["kpoints"] = zeros(3, 1); g["eigenvalues"] = zeros(4, 1, 2)
        end

        @test Hamster.h5_layout(universal_file) == (String[], ["a", "b"])
        @test Hamster.trajectory_layout_error(md_file, "xdatcar", "md", "train_mode") == ""
        @test Hamster.trajectory_layout_error(joinpath(calc_path, "XDATCAR"), "xdatcar", "md", "train_mode") == ""
        @test Hamster.trajectory_layout_error(universal_file, "xdatcar", "universal", "train_mode") == ""
        @test Hamster.trajectory_layout_error(universal_file, "xdatcar", "pc", "train_mode") == ""
        @test occursin("one group per system (a, b) and no dataset positions at the top level: this is the layout of universal mode, but train_mode = md",
                       Hamster.trajectory_layout_error(universal_file, "xdatcar", "md", "train_mode"))
        @test occursin("has a single trajectory (dataset positions at the top level): this is the layout of md mode, but val_mode = universal",
                       Hamster.trajectory_layout_error(md_file, "val_xdatcar", "universal", "val_mode"))
        @test occursin("needs an HDF5 file", Hamster.trajectory_layout_error(joinpath(calc_path, "XDATCAR"), "xdatcar", "universal", "train_mode"))
        h5open(f -> delete_object(f["b"], "atom_types"), universal_file, "r+")
        @test occursin("missing: b/atom_types", Hamster.trajectory_layout_error(universal_file, "xdatcar", "universal", "train_mode"))

        @test Hamster.data_layout_error(md_data, "train_data", "md", "train_mode", [""]) == ""
        @test Hamster.data_layout_error(universal_data, "train_data", "universal", "train_mode", ["a"]) == ""
        @test occursin("has no group for the systems b", Hamster.data_layout_error(universal_data, "train_data", "universal", "train_mode", ["a", "b"]))
        @test occursin("this is the layout of universal mode, but val_mode = md", Hamster.data_layout_error(universal_data, "val_data", "md", "val_mode", [""]))
        @test occursin("the layout of md mode), but train_mode = universal", Hamster.data_layout_error(md_data, "train_data", "universal", "train_mode", ["a"]))
        @test occursin("missing datasets a/Hr", Hamster.data_layout_error(universal_data, "train_data", "universal", "train_mode", ["a"], hr=true))

        h5open(f -> f["b"]["atom_types"] = ones(UInt8, 8), universal_file, "r+")
        conf = get_empty_config()
        set_value!(conf, "xdatcar", "Supercell", universal_file)
        set_value!(conf, "train_mode", "Optimizer", "md")
        set_value!(conf, "train_data", "Optimizer", md_data)
        @test_throws "but train_mode = md (a single trajectory)" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        @test_throws "but train_mode = md (a single trajectory)" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank, optimize=false)
        set_value!(conf, "train_mode", "Optimizer", "pc")
        set_value!(conf, "train_data", "Optimizer", joinpath(calc_path, "EIGENVAL_cspbbr3"))
        set_value!(conf, "val_mode", "Optimizer", "universal")
        set_value!(conf, "val_data", "Optimizer", universal_data)
        @test_throws "val_mode = universal, but train_mode = pc: without val_xdatcar" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        set_value!(conf, "val_xdatcar", "Supercell", universal_file)
        @test_throws "val_data = $universal_data has no group for the systems b" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)
        h5open(f -> create_group(f, "b"), universal_data, "r+")
        @test_throws "missing datasets b/eigenvalues" Hamster.get_config_inds_for_systems([""], comm, conf, rank=rank)

        conf = get_empty_config()
        set_value!(conf, "xdatcar", "Supercell", universal_file)
        set_value!(conf, "train_mode", "Optimizer", "universal")
        set_value!(conf, "val_mode", "Optimizer", "md")
        @test_throws "val_xdatcar is not set, so the validation structures come from xdatcar" Hamster.get_config_inds_for_systems(["a", "b"], comm, conf, rank=rank)
    end
end

@testset "Primitive-cell systems: sampling, weights and the old pc_weight sentinel" begin
    @test Hamster.is_pc_system("CsPbBr3_PC") && !Hamster.is_pc_system("CsPbBr3") && !Hamster.is_pc_system("PC")
    # _PC systems have one configuration, only with pc_weight or pc_only; pc_only leaves out the supercells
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
    # Weights of the structures in the loss: pc_weight for the primitive cells
    @test Hamster.get_weight_per_structure(Dict("gaas" => [1, 2], "gaas_PC" => [1]), pc_weight=6.0) ==
          Dict("gaas" => 1, "gaas_PC" => 6.0)
    # The old sentinel (pc_weight × Nconf > 100000 for only the primitive cells) is reported, also for the validation set
    set_value!(conf, "pc_weight", "Supercell", 1e6)
    @test_logs (:warn, r"pc_only = true") Hamster.warn_pc_weight_sentinel(conf)
    set_value!(conf, "pc_only", "Supercell", true)
    @test_logs Hamster.warn_pc_weight_sentinel(conf)
    set_value!(conf, "pc_weight_val", "Supercell", 1e6)
    @test_logs (:warn, r"pc_only_val = true") Hamster.warn_pc_weight_sentinel(conf)
end
