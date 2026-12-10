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
- `eval_eigenval.h5` — With more than one structure or named systems: the eigenvalues (and eigenvectors with `save_vecs`) and
  the configuration indices of each system in the group `<system>` (`eigenvalues[..., i]` belongs to `config_inds[i]`).
- `unfold.h5` — Unfolded band structures, generated if an `Unfold` block is present.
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
                                              verbosity=verbosity, sparse_iterators=false, simmat_prefix="simmat_standard")

        # Save model to file if requested
        if get_save_model(conf)
            save_model(ham, strcs, bases, conf, comm_active, rank=active_rank)
        end

        Niter = sum(length.(values(local_inds)))
        prof = HamsterProfiler(3, conf, Niter=Niter, Nbatch=1)

        get_eigenvalues(ham, prof, local_inds, comm_active, conf, rank=active_rank, nranks=active_size, write_output=write_output,
                        strcs=strcs, bases=bases)

        if haskey(conf, "Unfold")
            if rank == 0 && verbosity > 0; println("Unfolding bands..."); end
            run_unfold(ham, strcs, bases, local_inds, systems, comm_active, conf, rank=active_rank, nranks=active_size)
        end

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
  `localization.h5` after every structure (default: `get_localization(conf)`). Requires `strcs` and `bases`.
- `strcs`, `bases`: The local structures and their bases, aligned with the structure indices of `ham` (default: `nothing`).

With `eig_target = auto`, the target of every structure is the middle of its band gap at the electron count of the atom
blocks (`nelec`): before the sparse diagonalization (see `sparse_gap_center`), or from the eigenvalues of
the dense diagonalization (see `gap_center`). Requires `strcs` and `bases`.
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
        strcs=nothing,
        bases=nothing,
        eigen_file="eval_eigenval.h5",
        verbosity=get_verbosity(conf),
        write_output=false)

    auto_target = isnan(get_eig_target(conf))
    (localization || auto_target) && (isnothing(strcs) || isnothing(bases)) &&
        error("localization and eig_target = auto require the structures and bases (strcs and bases keywords of get_eigenvalues).")

    strc_ind = 0
    loc_file = "localization.h5"
    loc_stats = zeros(6)     # sums and counts of the gaps and of the PRs of the VBM and CBM
    if localization && !skip_diag
        rank == 0 && (rm(loc_file, force=true); write_localization_header(loc_file, conf))
        MPI.Barrier(comm)
    end
    Nstrc_max = MPI.Allreduce(ham.Nstrc, max, comm)
    Nstrc_tot = MPI.Allreduce(ham.Nstrc, +, comm)
    # More than one structure or named systems: the eigenvalues of all structures are also collected in `eigen_file`
    named_systems = MPI.Allreduce(Int(any(!isempty, keys(local_inds))), max, comm) == 1
    write_h5 = !skip_diag && (Nstrc_tot > 1 || named_systems)
    if write_h5 && rank == 0 && isfile(eigen_file); rm(eigen_file); end
    MPI.Barrier(comm)
    if rank == 0 && write_output
        # The k-points of the first system of rank 0 (with k-points per system, the other systems may have other numbers)
        first_system = isempty(local_inds) ? "" : first(keys(local_inds))
        log_to_hamster_out(@sprintf("Structures: %d | k-points: %d", Nstrc_tot, size(get_kpoints_from_config(conf, system=first_system), 2)))
    end

    for (batch_id, indices) in enumerate(chunks(1:Nstrc_max, n=Nbatch))
        local_indices = filter(≤(ham.Nstrc), indices)
        if Nbatch > 1; load_simmats!(ham, local_indices); end
        for index in indices
            Es = zeros(1, 1); vs = zeros(ComplexF64, 1, 1, 1)
            system, config_index = "", 0
            loc_result = nothing
            if index ≤ ham.Nstrc
                strc_ind += 1
                system, config_index = get_system_and_config_index(index, local_inds)
                ks = get_kpoints_from_config(conf, system=system)
                ham_time_local = @elapsed Hk = get_hamiltonian(ham, index, ks, comm, write_hr=write_hr, config_index=config_index, system=system, rank=rank, nranks=nranks, deflate=deflate)
                Neig = ham.sp_diag isa Sparse ? get_neig(conf) : hamiltonian_dim(Hk)

                target = get_eig_target(conf)
                diag_time_local = @elapsed if !skip_diag
                    nelec = auto_target ? structure_nelec(conf, strcs[index], bases[index]) : NaN
                    if auto_target && ham.sp_diag isa Sparse
                        target = sparse_gap_center(Hk isa DeviceHk ? host_hamiltonians(Hk) : Hk, nelec, ham.soc)
                    end
                    Es, vs = diagonalize(Hk, Neig=Neig, target=target, method=get_eigsolver(conf), vectors=save_vecs || localization)
                    isnan(target) && (target = gap_center(Es, nelec, ham.soc))
                end

                if localization && !skip_diag
                    _, atoms = orbital_labels(strcs[index], bases[index], soc=ham.soc)
                    elements = [number_to_element(ion.type) for ion in strcs[index].ions]
                    result = analyze_localization(Es, vs, atoms, elements, abs(det(strcs[index].lattice)), target, neig=get_neig(conf))
                    loc_result = (result, system, config_index, ks)
                    for (k, x) in enumerate((result.gap, result.pr_vbm, result.pr_cbm)), v in filter(!isnan, x)
                        loc_stats[2k-1] += v; loc_stats[2k] += 1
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

            # The ranks append to the HDF5 file one after another (also ranks without a structure in this iteration)
            if write_h5
                write_time += @elapsed for r in 0:nranks-1
                    if r == rank && index ≤ ham.Nstrc
                        append_eigen_output(Es, vs, system, config_index, filename=eigen_file, save_vecs=save_vecs)
                    end
                    MPI.Barrier(comm)
                end
            end

            ham_time = MPI.Reduce(ham_time_local, +, comm, root=0)
            diag_time = MPI.Reduce(diag_time_local, +, comm, root=0)

            # written after every structure, ranks in order, so that an interrupted run keeps the finished structures
            if localization && !skip_diag
                for r in 0:nranks-1
                    MPI.Barrier(comm)
                    rank == r && !isnothing(loc_result) && write_localization(loc_file, loc_result...,
                        neig=get_neig(conf), soc=ham.soc)
                end
            end

            index ≤ ham.Nstrc && (prof.timings[1, strc_ind, 3] = write_time)
            if rank == 0 && index ≤ ham.Nstrc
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

            # The profiler of a standard run has one row (Nbatch = 1)
            index ≤ ham.Nstrc && print_train_status(prof, strc_ind, 1, verbosity=verbosity, write_output=write_output && rank == 0)
        end
        if Nbatch > 1; unload_simmats!(ham, local_indices); end
    end
    begin_time = MPI.Wtime()
    if write_hk; combine_hams(comm, what="Hk", filename=ham_file, rank=rank, nranks=nranks); end
    if write_hr; combine_hams(comm, what="Hr", filename=ham_file, rank=rank, nranks=nranks); end
    combine_time = MPI.Wtime() - begin_time
    if verbosity > 1
        println(" Combine time: $combine_time s")
    end

    if localization && !skip_diag
        # mean gap and mean PR of the VBM and CBM over all ranks
        s = MPI.Reduce(loc_stats, +, comm, root=0)
        if rank == 0 && write_output
            if s[2] == 0
                log_to_hamster_out("Localization analysis ($loc_file): no structure straddles its target; no gap or band edges.")
            else
                log_to_hamster_out(@sprintf("Localization analysis (%s): mean gap %.4f eV, mean PR of the VBM %.2f, of the CBM %.2f (%d structure-k-point pairs with band edges)",
                                            loc_file, s[1] / s[2], s[3] / max(s[4], 1), s[5] / max(s[6], 1), Int(s[2])))
            end
        end
    end
end

"""
    get_kpoints_from_config(conf; kpoints_file=get_kpoints(conf), system="") -> Matrix{Float64}

The k-points (fractional, 3 × Nk) of `system`: only the Γ point (`gamma`), from an `EIGENVAL` or a VASP `KPOINTS` file
(the same k-points for all systems), or from an `.h5` file (dataset `<system>/kpoints`, or `kpoints` for all systems).
"""
function get_kpoints_from_config(conf::Config; kpoints_file=get_kpoints(conf), system="")::Matrix{Float64}
    lowercase(strip(kpoints_file)) == "gamma" && return zeros(3, 1)
    formats = "gamma, a VASP EIGENVAL file (with EIGENVAL in its name), a VASP KPOINTS file (with KPOINTS in its name) " *
              "or an HDF5 file (.h5) with the dataset kpoints (<system>/kpoints with several systems)"
    is_kpoints = occursin("KPOINTS", basename(kpoints_file))
    (occursin("EIGENVAL", kpoints_file) || occursin(".h5", kpoints_file) || is_kpoints) ||
        error("kpoints = $kpoints_file: unknown format; use $formats.")
    isfile(kpoints_file) || error("kpoints = $kpoints_file: no such file; use $formats.")
    if occursin("EIGENVAL", kpoints_file)
        ks, _, _ = read_eigenval(kpoints_file)
        return ks
    elseif is_kpoints
        return read_kpoints(kpoints_file)
    else
        dataset = system == "" ? "kpoints" : "$system/kpoints"
        ks = h5open(kpoints_file, "r") do file
            haskey(file, dataset) && return read(file[dataset])
            haskey(file, "kpoints") && return read(file["kpoints"])
            error("kpoints = $kpoints_file: no dataset $dataset.")
        end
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