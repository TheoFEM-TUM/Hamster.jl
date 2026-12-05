"""
    run_calculation(::Val{:standard}, comm, conf::Config; rank=0, nranks=1)

Performs a standard calculation for an effective Hamiltonian model, computing either the eigenvalues or the Hamiltonian itself for a given set of structures.

# Workflow

1. **Configuration Sampling**  
   - Retrieve configuration indices for the selected systems using `get_config_inds_for_systems`.  
   - Write the indices to a file on the root process (`rank == 0`) and broadcast them to all ranks for consistency.  
   - Split indices among MPI ranks for parallel execution.

2. **Determine Calculation Mode**  
   - `"md"` (molecular dynamics) if the configuration contains a `Supercell` and only one system.  
   - `"universal"` if multiple systems are present with a `Supercell`.  
   - `"pc"` (primitive cell) otherwise.

3. **Structure Extraction**  
   - Load the atomic structures for the assigned configuration indices using `get_structures`.

4. **Basis Construction**  
   - Build basis functions (`Basis`) for each structure to represent the effective Hamiltonian.

5. **Hamiltonian Initialization**  
   - Initialize the `EffectiveHamiltonian` model with the structures and their bases, ready for eigenvalue or Hamiltonian computations.

6. **Profiler Setup**  
   - Create a `HamsterProfiler` to record computational timings, performance metrics, and other profiling data.

7. **Eigenvalue / Hamiltonian Calculation**  
   - Execute `get_eigenvalues` (or the equivalent routine) to compute the eigenvalues or solve the Hamiltonian for the provided structures.

# Required Inputs

- **Structural configurations**  
  - `train_mode = md`: see `get_xdatcar` and `get_sc_poscar`
  - `train_mode = pc`: see `get_poscar`
- **Eigenvalue or Hamiltonian data** as specified in the configuration.

# Output Files

- `ham.h5` — HDF5 file containing the Hamiltonian, generated if `write_hk` (k-space) or `write_hr` (real space) is `true`.
- `hamster.out` — Standard Hamster output file with summary information.  
- `hamster_out.h5` — HDF5 file containing:
  - Loss values (for iterative calculations, if applicable)  
  - Timings and profiling data
- `Es.dat` — Plain text file containing computed eigenvalues for each structure (written unless `skip_diag = true`). With several systems (`train_mode = universal`), one file `Es_<system>.dat` per system.
- `dos.h5` — DOS, PDOS and COHP of every structure, generated if the `dos` tag is set (see [DOS, PDOS and COHP](@ref dos-post-processing)).
"""
function run_calculation(::Val{:standard}, comm, conf::Config; rank=0, nranks=1, verbosity=get_verbosity(conf), write_output=true)
    local_inds, _ = local_structure_indices(conf, comm, optimize=false, rank=rank, nranks=nranks, write_output=write_output)
    has_data = !isempty(local_inds)
    comm_active = active_communicator(has_data, comm, rank=rank)

    if has_data
        active_rank = MPI.Comm_rank(comm_active)
        active_size = MPI.Comm_size(comm_active)
        systems = get_systems(conf)
        mode = has_trajectory(conf) ? (systems != [""] ? "universal" : "md") : "pc"
        ham, strcs, bases = build_hamiltonian(conf, comm_active, local_inds, mode=mode, rank=active_rank, nranks=active_size,
                                              verbosity=verbosity, sparse_iterators=false)

        # Save model to file if requested
        if get_save_model(conf)
            save_model(ham, strcs, bases, conf, comm_active, rank=active_rank)
        end

        Niter = sum(length.(values(local_inds)))
        prof = HamsterProfiler(3, conf, Niter=Niter, Nbatch=1)

        get_eigenvalues(ham, prof, local_inds, comm_active, conf, rank=active_rank, nranks=active_size, write_output=write_output,
                        strcs=strcs, bases=bases)

        if rank == 0 && verbosity > 1; println("Post processing..."); end
        begin_time = MPI.Wtime()
        run_post_processing(strcs, bases, local_inds, comm_active, conf, rank=active_rank, nranks=active_size, ham=ham)
        post_time = MPI.Wtime() - begin_time
        if rank == 0 && verbosity > 1; println(" Post-processing time: $post_time s"); end
    else
        prof = HamsterProfiler(1, conf)
    end
    MPI.Barrier(comm)

    return prof
end

"""
    get_eigenvalues(ham::EffectiveHamiltonian, prof, local_inds, comm, conf=get_empty_config();
                    Nbatch=get_nbatch(conf), rank=0, nranks=1, verbosity=get_verbosity(conf))

Computes eigenvalues and eigenvectors of the Hamiltonian for a set of structures, distributing the computation across MPI ranks.

# Arguments
- `ham::EffectiveHamiltonian`: The effective Hamiltonian object.
- `prof`: A profiling object that stores timing information for each step.
- `local_inds`: Indices of the local structures assigned to the current MPI rank.
- `comm`: The MPI communicator used for parallel execution.
- `conf`: Configuration object (default: `get_empty_config()`) containing parameters for diagonalization.
- `Nbatch`: The batch size for processing structures (default: `get_nbatch(conf)`).
- `rank`: The rank of the MPI process (default: `0`).
- `nranks`: Total number of MPI ranks (default: `1`).
- `verbosity`: Level of verbosity for printed output (default: `get_verbosity(conf)`).
- `write_output`: If `true`, rank 0 also appends the per-structure status lines to `hamster.out` (default: `false`).
- `localization`: If `true`, run the per-state localization analysis of every structure (tag `localization`): the states
  around the target are reduced to their participation ratio, species weights and localization length and written to
  `localization.h5` after every structure (default: `get_localization(conf)`). A rerun of the same structures resumes
  from an existing `localization.h5` (unless `save_vecs = true`). Requires `strcs` and `bases`.
- `midgap_tracking`: If `true` (with `localization = true`), the target of a structure is the mid-gap of the previous
  structure of the same rank (tag `midgap_tracking`; default: `get_midgap_tracking(conf)`).
- `strcs`, `bases`: The local structures and their bases, aligned with the structure indices of `ham` (default: `nothing`).
"""
function get_eigenvalues(ham::EffectiveHamiltonian, prof, local_inds, comm, conf=get_empty_config();
        Nbatch=get_nbatch(conf), 
        save_vecs=get_save_vecs(conf), 
        rank=0, 
        nranks=1,
        deflate=get_h5_deflate(conf), 
        write_hk=get_write_hk(conf),
        write_hr=get_write_hr(conf),
        ham_file=get_ham_file(conf),
        skip_diag=get_skip_diag(conf),
        localization=get_localization(conf),
        midgap_tracking=get_midgap_tracking(conf),
        strcs=nothing,
        bases=nothing,
        verbosity=get_verbosity(conf),
        write_output=false)

    midgap_tracking && !localization && error("midgap_tracking = true requires localization = true.")
    localization && (isnothing(strcs) || isnothing(bases)) &&
        error("localization = true requires the structures and bases (strcs and bases keywords of get_eigenvalues).")

    strc_ind = 0
    ks = get_kpoints_from_config(conf)
    prev_midgap = nothing    # mid-gap of the previous local structure (midgap_tracking = true)
    loc_file = "localization.h5"
    # group keys of all structures of the run; an existing localization.h5 with the same keys is resumed
    loc_keys = String[]
    for (system, inds) in local_inds
        all_inds = reduce(vcat, MPI.Allgather(collect(Int, inds), comm), init=Int[])
        append!(loc_keys, [localization_key(system, ind) for ind in all_inds])
    end
    sort!(unique!(loc_keys))
    done_keys = Set{String}()
    if localization && !skip_diag
        save_vecs && isfile(loc_file) && rm(loc_file, force=true)   # eigenvectors are not stored: rerun from scratch
        done_keys = localization_done_keys(loc_file, loc_keys)
        rank == 0 && !isfile(loc_file) && write_localization_header(loc_file, conf, loc_keys)
        MPI.Barrier(comm)
        rank == 0 && !isempty(done_keys) && verbosity > 1 && println("Resuming localization.h5: $(length(done_keys)) of $(length(loc_keys)) structures done")
    end
    Nstrc_max = MPI.Reduce(ham.Nstrc, MPI.MAX, comm, root=0)
    Nstrc_max = MPI.bcast(Nstrc_max, 0, comm)
    Nstrc_tot = MPI.Reduce(ham.Nstrc, +, comm, root=0)
    if rank == 0 && write_output
        log_to_hamster_out(@sprintf("Structures: %d | k-points: %d", Nstrc_tot, size(ks, 2)))
    end

    for (batch_id, indices) in enumerate(chunks(1:Nstrc_max, n=Nbatch))
        for index in indices
            loc_result_new = nothing
            if index ≤ ham.Nstrc
                strc_ind += 1
                system, config_index = get_system_and_config_index(index, local_inds)
                key = localization_key(system, config_index)
                loc_result_new = nothing
                if key in done_keys && !(write_hk || write_hr)
                    # resumed structure: the stored energies go to Es.dat, no diagonalization
                    ham_time_local = 0.0
                    Es = h5read(loc_file, "$key/energies")
                    vs = zeros(ComplexF64, 1, 1, 1)
                    diag_time_local = 0.0
                    if localization && midgap_tracking
                        mg = filter(!isnan, vec(h5read(loc_file, "$key/midgap")))
                        isempty(mg) || (prev_midgap = sum(mg) / length(mg))
                    end
                else
                    ham_time_local = @elapsed Hk = get_hamiltonian(ham, index, ks, comm, write_hr=write_hr, config_index=config_index, system=system, rank=rank, nranks=nranks, deflate=deflate)
                    Neig = ham.sp_diag isa Sparse ? get_neig(conf) : hamiltonian_dim(Hk)

                    Es = zeros(1, 1); vs = zeros(ComplexF64, 1, 1, 1)
                    target = localization && midgap_tracking && !isnothing(prev_midgap) ? prev_midgap : get_eig_target(conf)
                    Es_analysis = vs_analysis = nothing
                    diag_time_local = @elapsed begin
                        if !skip_diag
                            if localization && midgap_tracking && ham.sp_diag isa Sparse
                                # all computed states for the analysis (the band edges are exact), the neig states
                                # closest to the new mid-gap for Es.dat and vs.dat
                                Es_analysis, vs_analysis = diagonalize_tracked(Hk, Neig, target, get_eigsolver(conf))
                                Es, vs = keep_near_midgap(Es_analysis, vs_analysis, target, Neig)
                            else
                                Es, vs = diagonalize(Hk, Neig=Neig, target=target, method=get_eigsolver(conf), vectors=save_vecs || localization)
                                if localization
                                    Es_analysis = Es; vs_analysis = vs
                                end
                            end
                        end
                    end

                    if localization && !skip_diag
                        _, atoms = orbital_labels(strcs[index], bases[index], soc=ham.soc)
                        elements = [number_to_element(ion.type) for ion in strcs[index].ions]
                        loc_result_new = (key, system, config_index,
                                          analyze_localization(Es_analysis, vs_analysis, atoms, elements, abs(det(strcs[index].lattice)), target,
                                                               neig=get_neig(conf), tracked=midgap_tracking))
                        finite_midgaps = filter(!isnan, loc_result_new[4].midgap)
                        midgap_tracking && !isempty(finite_midgaps) && (prev_midgap = sum(finite_midgaps) / length(finite_midgaps))
                    end
                end

                write_time = @elapsed begin
                    if write_hk
                        write_ham(host_hamiltonians(Hk), ks, comm, config_index, system=system, rank=rank, nranks=nranks, temp=true, deflate=deflate)
                    end
                    if Nstrc_tot == 1 && rank == 0
                        if !skip_diag; write_to_file(Es, "Es"); end
                        if save_vecs && !skip_diag; write_to_file(vs, "vs"); end
                    else
                        if !skip_diag; write_to_file(Es, joinpath(make_temp_dir(system), "Es$config_index")); end
                        if save_vecs && !skip_diag; write_to_file(vs, joinpath(make_temp_dir(system), "vs$config_index")); end
                    end
                end
            else
                ham_time_local = 0
                diag_time_local = 0
                write_time = 0
            end

            ham_time = MPI.Reduce(ham_time_local, +, comm, root=0)
            diag_time = MPI.Reduce(diag_time_local, +, comm, root=0)

            # write the localization group of this structure right away (ranks in order), so that an interrupted
            # run keeps the completed structures and a rerun resumes from them
            if localization && !skip_diag
                for r in 0:nranks-1
                    MPI.Barrier(comm)
                    if rank == r && !isnothing(loc_result_new)
                        key, system, config_index, result = loc_result_new
                        write_localization(loc_file, key, result, system, config_index, ks,
                                           neig=get_neig(conf), midgap_tracking=midgap_tracking, soc=ham.soc)
                    end
                end
                MPI.Barrier(comm)
            end

            prof.timings[1, strc_ind, 3] = write_time
            if rank == 0 && strc_ind ≤ ham.Nstrc
                prof.timings[1, strc_ind, 1] = ham_time / nranks
                prof.timings[1, strc_ind, 2] = diag_time / nranks
                # COV_EXCL_START
                if verbosity > 1
                    println(" Hamiltonian time: $(ham_time ./ nranks) s")
                    println(" Diagonalization time: $(diag_time ./ nranks) s")
                    println(" Write time: $write_time s")
                end
                # COV_EXCL_STOP
            end

            print_train_status(prof, strc_ind, batch_id, verbosity=verbosity, write_output=write_output && rank == 0)
        end
    end
    begin_time = MPI.Wtime()
    if write_hk; combine_hams(comm, what="Hk", filename=ham_file, rank=rank, nranks=nranks); end
    if write_hr; combine_hams(comm, what="Hr", filename=ham_file, rank=rank, nranks=nranks); end
    combine_time = MPI.Wtime() - begin_time
    if verbosity > 1
        println(" Combine time: $combine_time s")
    end

    if localization && !skip_diag
        MPI.Barrier(comm)
        # Summary over all structures of the run, including the resumed ones: mean gap and mean PR of the VBM and CBM
        # states (sums and counts, then means on rank 0)
        gaps = Float64[]; pr_v = Float64[]; pr_c = Float64[]
        h5open(loc_file, "r") do f
            for (system, inds) in local_inds, ind in inds
                key = localization_key(system, ind)
                haskey(f, key) || continue
                g = f[key]
                append!(gaps, filter(!isnan, vec(read(g["gap"]))))
                append!(pr_v, filter(!isnan, vec(read(g["pr_vbm"]))))
                append!(pr_c, filter(!isnan, vec(read(g["pr_cbm"]))))
            end
        end
        gap_sum = MPI.Reduce(isempty(gaps) ? 0.0 : sum(gaps), +, comm, root=0)
        gap_n = MPI.Reduce(length(gaps), +, comm, root=0)
        prv_sum = MPI.Reduce(isempty(pr_v) ? 0.0 : sum(pr_v), +, comm, root=0)
        prv_n = MPI.Reduce(length(pr_v), +, comm, root=0)
        prc_sum = MPI.Reduce(isempty(pr_c) ? 0.0 : sum(pr_c), +, comm, root=0)
        prc_n = MPI.Reduce(length(pr_c), +, comm, root=0)
        if rank == 0 && write_output
            if gap_n == 0
                log_to_hamster_out("Localization analysis ($loc_file): no structure straddles its target; no gap or band edges.")
            else
                log_to_hamster_out(@sprintf("Localization analysis (%s): mean gap %.4f eV, mean PR of the VBM %.2f, of the CBM %.2f (%d structure-k-point pairs with band edges)",
                                            loc_file, gap_sum / gap_n, prv_sum / max(prv_n, 1), prc_sum / max(prc_n, 1), gap_n))
            end
        end
    end
end

function get_kpoints_from_config(conf::Config; kpoints_file=get_kpoints(conf))::Matrix{Float64}
    lowercase(strip(kpoints_file)) == "gamma" && return zeros(3, 1)
    formats = "gamma, a VASP EIGENVAL file (with EIGENVAL in its name) or an HDF5 file (.h5) with the dataset kpoints"
    (occursin("EIGENVAL", kpoints_file) || occursin(".h5", kpoints_file)) ||
        error("kpoints = $kpoints_file: unknown format; use $formats.")
    isfile(kpoints_file) || error("kpoints = $kpoints_file: no such file; use $formats.")
    if occursin("EIGENVAL", kpoints_file)
        ks, _, _ = read_eigenval(kpoints_file)
        return ks
    elseif occursin(".h5", kpoints_file)
        ks = h5read(kpoints_file, "kpoints")
        if ks isa Matrix{Float64}
            return ks
        elseif ks isa Array{Float64, 3}
            return ks[:, :, 1]
        end
        error("kpoints = $kpoints_file: the dataset kpoints must be 3 × Nk (or 3 × Nk × Nstructures) Float64.")
    end
end

function run_post_processing(strcs, bases, local_inds, comm, conf=get_empty_config(); 
            rank=0, 
            nranks=1,
            deflate=get_h5_deflate(conf),
            write_current_file=get_write_current(conf), 
            current_file=get_current_file(conf), 
            ham_file=get_ham_file(conf),
            current_components=get_current_components(conf),
            ham=nothing)

    if !isempty(dos_quantities(conf))
        isnothing(ham) && error("The DOS post-processing requires the Hamiltonian model (ham keyword).")
        run_dos(ham, strcs, bases, local_inds, comm, conf, rank=rank, nranks=nranks)
    end

    if write_current_file
        Nstrc_max = MPI.Reduce(length(strcs), MPI.MAX, comm, root=0)
        Nstrc_max = MPI.bcast(Nstrc_max, 0, comm)
        for index in 1:Nstrc_max
            skip = index > length(strcs)
            ind = minimum([index, length(strcs)])

            system, config_index = get_system_and_config_index(ind, local_inds)
            bonds = get_bonds(strcs[ind], bases[ind], conf)
            write_current(bonds, comm, config_index; ham_file=ham_file, system=system, rank=rank, nranks=nranks, temp=true, skip=skip, components=current_components, deflate=deflate)
        end
        MPI.Barrier(comm)
        combine_hams(comm, what="Cr", rank=rank, nranks=nranks, filename=current_file)
    end
    if get_write_hk(conf) || get_write_hr(conf)
        write_orbital_bases(strcs, bases, local_inds, comm, conf, rank=rank, ham_file=ham_file)
    end
    
end