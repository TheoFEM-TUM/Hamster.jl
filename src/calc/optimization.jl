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
      ham_train, train_strcs, train_bases = build_hamiltonian(conf, comm_active, local_train_inds, mode=get_train_mode(conf), Rs=Rs,
                                                    rank=active_rank, nranks=active_size, label="training set",
                                                    write_summary=write_output, training=true)
      init_scc_reference!(ham_train, comm_active, conf, rank=active_rank)
      # Only the ranks with validation structures build the validation model (its constructors use collective calls)
      has_val = !isempty(local_val_inds)
      comm_val = MPI.Comm_split(comm_active, has_val ? 1 : nothing, active_rank)
      val_rank, val_size = has_val ? (MPI.Comm_rank(comm_val), MPI.Comm_size(comm_val)) : (active_rank, active_size)
      ham_val, val_strcs, val_bases = build_hamiltonian(conf, comm_val, local_val_inds, mode=get_val_mode(conf), Rs=Rs,
                                                rank=val_rank, nranks=val_size, label="validation set",
                                                xdatcar=get_val_xdatcar(conf), sc_poscar=get_val_poscar(conf),
                                                write_summary=write_output, ml_data_points=get_ml_data_points(ham_train, conf),
                                                ewald_reference=get_ewald_reference(ham_train),
                                                scc_reference=get_scc_reference(ham_train),
                                                keep_rllm=true)    # the radial tables of the training set stay
      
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
      optim = GDOptimizer(Nε, Nk, conf, val_weights=val_weights)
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