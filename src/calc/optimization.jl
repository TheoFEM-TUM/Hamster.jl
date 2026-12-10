"""
    run_calculation(::Val{:optimization}, comm, conf::Config; rank=0, nranks=1, write_output=true, config_inds=nothing)

Performs the optimization using gradient descent of an effective Hamiltonian model using the specified configuration.  
The routine iteratively adjusts model parameters to minimize the loss over a training set, while optionally validating performance on a separate validation set.

# Workflow

1. **Configuration Sampling**  
   - Partition configuration indices into training (`train_config_inds`) and validation (`val_config_inds`) sets.  
   - Distribute indices among parallel ranks.
   - Given `config_inds` (training and validation indices per system), these are used instead of a new sample.

2. **Translation Vectors (if `hr_fit`)**
   - Retrieve translation vectors `Rs` for high-rank fitting, used in constructing the Hamiltonian basis.

3. **Training Data Preparation**  
   - Load the training structures (`train_strcs`) from the selected configurations.  
   - Construct the corresponding basis functions (`train_bases`).  
   - Initialize an `EffectiveHamiltonian` (`ham_train`) with the training data.

4. **Validation Data Preparation**  
   - Load validation structures (`val_strcs`) and construct basis functions (`val_bases`).  
   - Initialize an `EffectiveHamiltonian` (`ham_val`) for validation, including only the relevant data points.

5. **Data Loader and Optimizer Initialization**  
   - Create a `DataLoader` (`dl`) containing training and validation datasets.  
   - Initialize a gradient descent optimizer (`optim`) using the extracted training parameters.

6. **Profiler Setup**  
   - Create a `HamsterProfiler` (`prof`) to record losses, timings, and parameter evolution during optimization.

7. **Model Optimization**  
   - Execute `optimize_model!`, iterating over training and validation data to update model parameters.  
   - On rank 0, optionally write optimized parameters to output files.

# Several systems (universal mode)

- The structures of all systems are distributed over the ranks such that every rank gets about the same number of
  Hamiltonian matrix elements (`get_system_costs`).
- With `val_xdatcar`, the validation structures are all configurations of that file (or `val_config_inds`), else
  round(`Nconf` × `val_ratio`) configurations of `xdatcar` that are not in the training set.
- Every structure has its own loss (see `Losses`): band weights from the valence band maximum `<system>/N_VBM` of the
  eigenvalue data (if present), energy offsets per system, and the weight `pc_weight` of primitive-cell systems.
- With `target_directory`, systems with a directory `DATA/<system>/LOPTICS` use the fixed TB parameters of its `params.dat`.

# Required Inputs

- **Structural configurations**:  
  - `train_mode = md`: see `get_xdatcar` and `get_sc_poscar`  
  - `train_mode = pc`: see `get_poscar`
- **Eigenvalue training data**: see `get_train_data`
- **Eigenvalue validation data** (optional): see `get_val_data`  
  If not provided, the training data is split according to `val_ratio`. The validation structures come from the
  training trajectory, or from a trajectory of their own (`val_xdatcar`, `val_poscar`).

# Input Tags (`Optimizer`)

- Configuration tags that specify how optimization is performed (see [here](@ref optim-tags)).

# Output Files

- `hamster.out` — standard Hamster output.  
- `hamster_out.h5` — HDF5 file containing:
  - Loss values over iterations
  - Timings
"""
function run_calculation(::Val{:optimization}, comm, conf::Config; rank=0, nranks=1, write_output=true, config_inds=nothing)
   # The fits use all bands of the data, sparse eigensolvers only neig of them
   get_sp_diag(conf) isa Sparse && error("sp_diag = true can not be used in fits (the loss needs all eigenvalues); remove sp_diag from the config file.")
   local_train_inds, local_val_inds = local_structure_indices(conf, comm, optimize=true, rank=rank, nranks=nranks,
                                                              write_output=write_output, config_inds=config_inds)
   has_data = !isempty(local_train_inds)
   comm_active = active_communicator(has_data, comm, rank=rank)

   if has_data
      active_rank = MPI.Comm_rank(comm_active)
      active_size = MPI.Comm_size(comm_active)
      Rs = get_translation_vectors_for_hr_fit(conf)
      # Systems with fixed parameters of their own (target_directory): one directory per training structure
      target_dir = get_target_directory(conf)
      local_subdirs = if target_dir ≠ "missing"
         subdirs_dict = get_subdirs(target_dir, collect(keys(local_train_inds)))
         [get(subdirs_dict, system, "missing") for (system, inds) in local_train_inds for _ in inds]
      else
         nothing
      end
      ham_train, train_strcs, train_bases = build_hamiltonian(conf, comm_active, local_train_inds, mode=get_train_mode(conf), Rs=Rs,
                                                    reindex=true, rank=active_rank, nranks=active_size, label="training set",
                                                    write_summary=write_output, training=true, subdirs=local_subdirs,
                                                    simmat_prefix="simmat_train")
      # Only the ranks with validation structures build the validation model (its constructors use collective calls)
      has_val = !isempty(local_val_inds)
      comm_val = MPI.Comm_split(comm_active, has_val ? 1 : nothing, active_rank)
      val_rank, val_size = has_val ? (MPI.Comm_rank(comm_val), MPI.Comm_size(comm_val)) : (active_rank, active_size)
      ham_val, val_strcs, val_bases = build_hamiltonian(conf, comm_val, local_val_inds, mode=get_val_mode(conf), Rs=Rs,
                                                reindex=true, rank=val_rank, nranks=val_size, label="validation set",
                                                xdatcar=get_val_xdatcar(conf), sc_poscar=get_val_poscar(conf),
                                                write_summary=write_output, ml_data_points=get_ml_data_points(ham_train, conf),
                                                keep_rllm=true,    # the radial tables of the training set stay
                                                simmat_prefix="simmat_val")

      Nε_train = get_number_of_bands_per_structure(train_bases, local_train_inds, soc=get_soc(conf))
      Nε_val = get_number_of_bands_per_structure(val_bases, local_val_inds, soc=get_soc(conf))

      combine_local_rllm_files(get_rllm_file(conf), comm_active; rank=active_rank, nranks=active_size)

      dl = DataLoader(local_train_inds, local_val_inds, Nε_train, Nε_val, conf)
      Nε, Nk = get_neig_and_nk(dl.train_data, comm_active)
      val_weights = get_val_weights(conf) && get_neig_and_nk(dl.val_data, comm_active) == (Nε, Nk)
      if active_rank == 0
         weight_warning(dl, Nε, Nk, val_weights, conf)
      end
      data_weight_note(dl, conf, comm_active, rank=active_rank, write_output=write_output)
      if active_rank == 0 && write_output
         if Nε == 0 && Nk == 0     # the structures differ in the number of bands or k-points
            log_to_hamster_out("Training data: different numbers of eigenvalues and k-points between the structures")
         else
            log_to_hamster_out(@sprintf("Training data: %d eigenvalues and %d k-points per structure", Nε, Nk))
         end
      end
      # The weights of the config only if all training structures have the same number of bands and k-points (as main)
      optim = per_structure_optimizer(dl, local_train_inds, local_val_inds, comm_active, conf, val_weights=val_weights,
                                      weights=(Nε, Nk) ≠ (0, 0))
      Nbatch = get_number_of_batches(get_nbatch(conf), ham_train.Nstrc, comm_active, rank=active_rank)
      prof = HamsterProfiler(3, conf, Nbatch=Nbatch)

      optimize_model!(ham_train, ham_val, optim, dl, prof, comm_active, conf, Nbatch=Nbatch, rank=active_rank, nranks=active_size,
                      write_output=write_output)
      if get_save_model(conf)
          save_model(ham_train, train_strcs, train_bases, conf, comm_active; rank=active_rank)
      end
      if rank == 0 && write_output
         write_params(ham_train, conf)
      end
   else
      prof = HamsterProfiler(3, conf)
   end
   MPI.Barrier(comm)

   return prof
end

"""
    per_structure_optimizer(dl, local_train_inds, local_val_inds, comm, conf=get_empty_config(); val_weights=get_val_weights(conf), weights=true) -> GDOptimizer

`GDOptimizer` with one loss per training and validation structure of the data loader `dl` (see `Losses`): the number of
bands and k-points of the data, the valence band maximum (`N_VBM`) and the core bands (`N_core_min`) of the eigenvalue
files of the training and validation data, the weight (`pc_weight`, `pc_weight_val`) and the system of every structure.
"""
function per_structure_optimizer(dl, local_train_inds, local_val_inds, comm, conf=get_empty_config(); val_weights=get_val_weights(conf), weights=true)
   per_structure(values, inds) = mapreduce(vcat, inds, init=Any[]) do (system, config_inds)
      fill(values isa AbstractDict ? values[system] : system, length(config_inds))
   end
   Nε_train, Nk_train = get_neig_and_nk_per_structure(dl.train_data)
   Nε_val, Nk_val = get_neig_and_nk_per_structure(dl.val_data)
   N_VBM_train = per_structure(get_VBM_per_structure(local_train_inds, path=get_train_data(conf)), local_train_inds)
   N_VBM_val = per_structure(get_VBM_per_structure(local_val_inds, path=get_val_data(conf)), local_val_inds)
   N_core_train = per_structure(get_core_band_min_per_structure(local_train_inds, path=get_train_data(conf)), local_train_inds)
   N_core_val = per_structure(get_core_band_min_per_structure(local_val_inds, path=get_val_data(conf)), local_val_inds)
   N_weight_train = per_structure(get_weight_per_structure(local_train_inds, pc_weight=get_pc_weight(conf)), local_train_inds)
   N_weight_val = per_structure(get_weight_per_structure(local_val_inds, pc_weight=get_pc_weight_val(conf)), local_val_inds)
   systems_train = per_structure(nothing, local_train_inds)
   systems_val = per_structure(nothing, local_val_inds)

   return GDOptimizer(Nε_train, Nk_train, Nε_val, Nk_val, N_VBM_train, N_VBM_val,
                      N_core_train, N_core_val, N_weight_train, N_weight_val, systems_train, systems_val, conf, val_weights=val_weights,
                      weights=weights)
end

"""
    get_subdirs(target_dir, systems) -> Dict{String, String}

The directory `target_dir/DATA/<system>/LOPTICS` of every system that has a directory in `target_dir/DATA` (except
`plots` and `tmp`), with the fixed TB parameters (`params.dat`) of the system (see `target_directory`).
"""
function get_subdirs(target_dir::String, systems)
   data_dir = joinpath(target_dir, "DATA")
   matnames = [d for d in readdir(data_dir) if isdir(joinpath(data_dir, d)) && d ∉ ("plots", "tmp")]
   return Dict(name => joinpath(data_dir, name, "LOPTICS") for name in matnames if name in systems)
end
