@testset "Ion" begin
    # Test 1: Creation of an Ion instance
    ion = Ion(Hamster.element_to_number("Na"), SVector{3}(1.0, 2.0, 3.0), SVector{3}(0.1, 0.1, 0.1))
    
    @test ion.type == Hamster.element_to_number("Na")
    @test ion.pos == SVector{3}(1.0, 2.0, 3.0)
    @test ion.dist == SVector{3}(0.1, 0.1, 0.1)

    # Test 2: get_ions basic functionality
    positions = [1.0 4.0; 2.0 5.0; 3.0 6.0]
    types = Hamster.element_to_number.(["Na", "Cl"])
    distortions = [0.1 0.2; 0.1 0.2; 0.1 0.2]

    ions = Hamster.get_ions(positions, types, distortions)

    @test length(ions) == 2
    @test ions[1].type == Hamster.element_to_number("Na")
    @test ions[1].pos == SVector{3}(1.0, 2.0, 3.0)
    @test ions[1].dist == SVector{3}(0.1, 0.1, 0.1)
    @test ions[2].type == Hamster.element_to_number("Cl")
    @test ions[2].pos == SVector{3}(4.0, 5.0, 6.0)
    @test ions[2].dist == SVector{3}(0.2, 0.2, 0.2)
    
    # Test 3: Empty inputs
    positions_empty = zeros(3, 0)
    types_empty = String[]
    distortions_empty = zeros(3, 0)

    ions_empty = Hamster.get_ions(positions_empty, types_empty, distortions_empty)

    @test length(ions_empty) == 0

    # Test 4: Single ion
    positions_single = [7.0; 8.0; 9.0]
    types_single = Hamster.element_to_number.(["K"])
    distortions_single = [0.3; 0.3; 0.3]

    ions_single = Hamster.get_ions(positions_single, types_single, distortions_single)

    @test length(ions_single) == 1
    @test ions_single[1].type == Hamster.element_to_number("K")
    @test ions_single[1].pos == SVector{3}(7.0, 8.0, 9.0)
    @test ions_single[1].dist == SVector{3}(0.3, 0.3, 0.3)

    rs_ion = rand(3, 5)
    ion_types = Hamster.element_to_number.(["H", "H", "O", "C", "Ge"])
    
    ions = Hamster.get_ions(rs_ion, ion_types)
    @test Hamster.get_ion_types(ions) == ion_types
    @test Hamster.get_ion_types(ions, uniq=true) == unique(ion_types)
    @test Hamster.get_ion_types(ions, sorted=true) == sort(ion_types)
    @test Hamster.get_ion_types(ions, uniq=true, sorted=true) == sort(unique(ion_types))

    # Test the withorbitals keyword to filter species that have no orbital basis configured
    conf = get_empty_config()
    ion_types_worbs = Hamster.element_to_number.(["H", "H", "O"])
    set_value!(conf, "orbitals", "H", ["s"])
    set_value!(conf, "orbitals", "O", ["px", "py", "pz"])
    set_value!(conf, "alpha", "C", 9.1)
    @test Hamster.get_ion_types(ions, conf, withorbitals=true) == ion_types_worbs
    @test Hamster.get_ion_types(ions, conf, uniq=true, withorbitals=true) == unique(ion_types_worbs)
    @test Hamster.get_ion_types(ions, conf, sorted=true, withorbitals=true) == sort(ion_types_worbs)
    @test Hamster.get_ion_types(ions, conf, uniq=true, sorted=true, withorbitals=true) == sort(unique(ion_types_worbs))

    # Test 5: findnext_ion_of_type
    rs_ion = rand(3, 5)
    ion_types = Hamster.element_to_number.(["Ga", "Ga", "As", "Ga", "Si", "As"])
    ions = Hamster.get_ions(rs_ion, ion_types)

    @test Hamster.findnext_ion_of_type(31, ions) == 1
    @test Hamster.findnext_ion_of_type("Ga", ions) == 1
    @test Hamster.findnext_ion_of_type("As", ions) == 3
    @test Hamster.findnext_ion_of_type(33, ions) == 3
    @test Hamster.findnext_ion_of_type("Si", ions) == 5
    @test Hamster.findnext_ion_of_type(14, ions) == 5
    @test Hamster.findnext_ion_of_type("Ge", ions) == 0

    # Test 6: positions with and without the distortion (pos - dist)
    ions = Hamster.get_ions([1.0 4.0; 2.0 5.0; 3.0 6.0], Hamster.element_to_number.(["Na", "Cl"]), [0.1 0.2; 0.1 0.2; 0.1 0.2])
    @test Hamster.get_ion_position(ions, 2) == SVector{3}(4.0, 5.0, 6.0)
    @test Hamster.get_ion_position(ions, 2, apply_distortion=true) ≈ SVector{3}(3.8, 4.8, 5.8)
    @test Hamster.get_ion_positions(ions, apply_distortion=true)[1] ≈ SVector{3}(0.9, 1.9, 2.9)
end