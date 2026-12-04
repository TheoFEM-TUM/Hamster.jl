"""
    update_tb=haskey(conf, "Optimizer")

The `update_tb` tag determines whether/which parameters of the TB model are updated during the optimization: `true`, `false`, or a list of parameter indices in the order of `params.dat`. Defaults to `true` if an `Optimizer` block is provided.
"""
function get_update_tb(conf::Config, NV)::Vector{Bool}
    update_tb = Vector{Bool}(undef, NV)
    if conf("update_tb", "Optimizer") == "default" 
        update_tb .= haskey(conf, "Optimizer") ? true : false
    else
        if conf("update_tb", "Optimizer") isa Bool
            update_tb .= conf("update_tb", "Optimizer") ? true : false
        else
            indices = conf("update_tb", "Optimizer")
            for index in indices
                1 ≤ index ≤ NV || error("update_tb: parameter index $index is out of range (the model has $NV TB parameters).")
            end
            update_tb .= map(index -> index ∈ indices, eachindex(update_tb))
        end
    end
    return update_tb
end

@configtag loss String "MAE" " loss function for optimization (MAE, MSE)." "Optimizer" category="loss and learning rate" values=["MAE", "MSE"]
@configtag lr Float64 0.1 "learning rate for gradient descent." "Optimizer" category="loss and learning rate" see_also=["lr_min"]
@configtag lr_min Float64 get_lr(conf) "final learning rate when using learning rate decay if lr≠lr_min." "Optimizer" category="loss and learning rate" default_doc="same as lr (no decay)"
@configtag niter Int64 1 "number of gradient descent steps." "Optimizer" category="loss and learning rate"
@configtag lreg Int64 2 "norm for regularization (1=L1, 2=L2)." "Optimizer" category="loss and learning rate" see_also=["lambda", "barrier"]
@configtag lambda Float64 0. "regularization constant" "Optimizer" category="loss and learning rate"
@configtag barrier Float64 0. "parameter magnitude where regularization kicks in." "Optimizer" category="loss and learning rate"

@configtag offset Bool false "subtract a fitted constant energy offset (model minus reference) from the eigenvalue errors of each structure in the loss, so that a rigid shift of the reference energy zero costs nothing in the fit; the absolute energy zero is then not fitted." "Optimizer" category="loss and learning rate" see_also=["offset_mode", "weighted_offset", "offset_step", "onsite_shift"]
@configtag offset_mode String "system" "granularity of the energy offset (`offset = true`): one offset per system (`system`), a single offset for all structures (`one`), or one offset per structure, refitted on the fly (`individual`)." "Optimizer" category="loss and learning rate" values=["system", "one", "individual"] see_also=["offset"]
@configtag weighted_offset Bool true "average the energy offset of each structure (model minus reference) with the band and k-point weights of the loss; if false, it is the plain mean difference over all bands and k-points, independent of the weights." "Optimizer" category="loss and learning rate" see_also=["offset"]
@configtag offset_step Int64 get_niter(conf) "iteration up to which the energy offsets are refitted from the model eigenvalues (averaged per system over all MPI ranks); from this iteration on they are frozen." "Optimizer" category="loss and learning rate" default_doc="niter" see_also=["offset"]
@configtag onsite_shift String "none" "shift the diagonal onsite parameters of the TB model by minus the mean energy offset across systems (only if `offset = true`): after every update step (`step`), once at the end of the optimization (`end`), or never (`none`)." "Optimizer" category="loss and learning rate" values=["step", "end", "none"] see_also=["offset"]

"""
**wE**=ones

The `wE` tag sets the weight of each energy band for the calculation of the loss. Individual weights can also be set with, e.g., `wE_3 = 2`.
"""
get_band_weights(conf::Config, Nε)::Vector{Float64} = conf("wE", "Optimizer") == "default" ? ones(Nε) : conf("wE", "Optimizer")

"""
    wk=ones

The `wk` tag sets the weight of each kpoint for the calculation of the loss. Individual weights can also be set with, e.g., `wk_3 = 2`.
"""
get_kpoint_weights(conf::Config, Nk)::Vector{Float64} = conf("wk", "Optimizer") == "default" ? ones(Nk) : conf("wk", "Optimizer")

"""
*train_data* = EIGENVAL

Specify the path to the training data file.

This tag tells Hamster where to load the training dataset used during model evaluation and optimization.

# Accepted Formats

- **VASP `EIGENVAL` file**  
  Supported only in *pc* training mode. The file is read directly and converted into the internal eigenvalue representation.

- **HDF5 (`.h5`) file**  
  Must contain the datasets:
  - `eigenvalues` with shape **[Nbands × Nkpoints × Nstructures]**
  - `kpoints` with shape **[3 × Nkpoints × Nstructures]** or **[3 × Nkpoints]**

  In *md* mode, the datasets must correspond structure-by-structure to the training set. In *pc* mode, the file must contain
  a single structure (`Nstructures = 1`, or the datasets without the last dimension).

The number of bands in the data does *not* need to match the Hamster basis size; only the subset starting at `bandmin` is used.

The energies are expected in eV; for data in Hartree or Rydberg (e.g. from OpenMX), set `data_unit`.
"""
get_train_data(conf::Config)::String = conf("train_data", "Optimizer") == "default" ? "EIGENVAL" : conf("train_data", "Optimizer")
@configtag train_data String "EIGENVAL" "path to the training data: a VASP EIGENVAL (pc mode) or an HDF5 file with eigenvalues and kpoints (pc or md mode)." "Optimizer" getter=:custom category="data" see_also=["train_mode", "bandmin"]

"""
*val_data*=EIGENVAL

Specify the path to the validation data file.

This tag tells Hamster where to load the validation dataset used during model evaluation and optimization.

# Accepted Formats

- **VASP `EIGENVAL` file**  
  Supported only in *pc* validation mode. The file is read directly and converted into the internal eigenvalue representation.

- **HDF5 (`.h5`) file**  
  Must contain the datasets:
  - `eigenvalues` with shape **[Nbands × Nkpoints × Nstructures]**
  - `kpoints` with shape **[3 × Nkpoints × Nstructures]** or **[3 × Nkpoints]**

  In *md* mode, the datasets must correspond structure-by-structure to the validation set. In *pc* mode, the file must contain
  a single structure (`Nstructures = 1`, or the datasets without the last dimension).

The number of bands in the data does *not* need to match the Hamster basis size; only the subset starting at `val_bandmin` is used.

The energies are converted with the same `data_unit` as the training data.
"""
get_val_data(conf::Config)::String = conf("val_data", "Optimizer") == "default" ? "EIGENVAL" : conf("val_data", "Optimizer")
@configtag val_data String "EIGENVAL" "path to the validation data (same formats as train_data)." "Optimizer" getter=:custom category="validation" see_also=["val_mode"]
@configtag data_unit String "eV" "energy unit of train_data and val_data (eV, Hartree, Ry; not case sensitive); the energies are converted to eV when they are read." "Optimizer" category="data" see_also=["train_data", "val_data"] values=["eV", "Hartree", "Ry"]


@configtag bandmin Int64 1 "lowest band index to include in optimization." "Optimizer" category="bands and weights"
@configtag bandinclude Vector{Int64} Int64[] "indices of additional bands to be included in the fit." "Optimizer" category="bands and weights"
@configtag bandmultiplicity Int64 1 "Factor used to scale reference-cell band indices, including `bandmin` and `bandinclude`, for supercell calculations." "Optimizer" category="bands and weights"
@configtag val_bandmin Int64 get_bandmin(conf) "lowest band index to include in validation set." "Optimizer" category="validation" default_doc="same as bandmin"
@configtag hr_fit Bool false "switches to fitting the model to Hamiltonian data: a Wannier90 `hr.dat` file (the H(R) are divided by the degeneracies of R, as in the Fourier sum of Wannier90) or an HDF5 file with the datasets `Hr` and `Rs`." "Optimizer" category="data"

"""
    eig_fit=true (false if hr_fit)

The `eig_fit` tag states that the effective Hamiltonian is fit to eigenvalue data; the training data is selected by `hr_fit` (Hamiltonian data if `hr_fit = true`, else eigenvalues). At the moment `eig_fit` only sets the default of `eig_val`: a combined fit, first to Hamiltonian and then to eigenvalue data, is not implemented.
"""
function get_eig_fit(conf::Config)::Bool
    if conf("eig_fit", "Optimizer") == "default"
        return get_hr_fit(conf) ? false : true
    else
        return conf("eig_fit", "Optimizer")
    end
end

"""
    eig_val=eig_fit

The `eig_val` tag switches on validating the effective Hamiltonian model with eigenvalue data.
"""
get_eig_val(conf::Config)::Bool = conf("eig_val", "Optimizer") == "default" ? get_eig_fit(conf) : conf("eig_val", "Optimizer")

"""
**train_mode**=PC

The `train_mode` flag switches between different optimization modes (`PC`, `MD`, `universal`; not case sensitive).

Defaults:
 - `"pc"` — if no `Supercell` block is present (or it only sets `val_xdatcar`, `val_poscar`).
 - `"md"` — if a `Supercell` block is present but only one system is found.
"""
function get_train_mode(conf)::String
    if conf("train_mode", "Optimizer") == "default" 
        if has_trajectory(conf)
            return "md"
        else
            return "pc"
        end
    else
        return lowercase(conf("train_mode", "Optimizer"))
    end
end
@configtag train_mode String "pc" "type of training data: pc (primitive cell), md (supercells), universal or mixed (not case sensitive)." "Optimizer" getter=:custom default_doc="md with a Supercell block (more than val_xdatcar, val_poscar), else pc" category="data" values=["pc", "md", "universal", "mixed"]

"""
    val_mode=PC

The `val_mode` flag switches between different modes for model validation (PC, MD, universal, mixed; not case sensitive).
"""
get_val_mode(conf::Config)::String = conf("val_mode", "Optimizer") == "default" ? get_train_mode(conf) : lowercase(conf("val_mode", "Optimizer"))
@configtag val_mode String "pc" "type of validation data (pc, md, universal, mixed; not case sensitive)." "Optimizer" getter=:custom default_doc="same as train_mode" category="validation" values=["pc", "md", "universal", "mixed"]

"""
    validate=false (true if `val_mode` is set)

The `validate` tag switches on model validation (usually no need to set this manually).
"""
function get_validate(conf::Config)::Bool
    if conf("validate", "Optimizer") == "default"
       return conf("val_mode", "Optimizer") == "default" && conf("val_data", "Optimizer") == "default" &&
              !separate_val_structures(conf) ? false : true
    else
        conf("validate", "Optimizer")
    end
end
@configtag validate Bool false "validate the model during the fit (usually set automatically)." "Optimizer" getter=:custom default_doc="true if val_mode, val_data or val_xdatcar is set" category="validation"


@configtag val_ratio Float64 ifelse(get_validate(conf),0.2,0.) "ratio between validation and training set size when the validation structures are taken from the training trajectory xdatcar (round(Nconf × val_ratio) configurations that are not in the training set). Not used with val_xdatcar, whose configurations are all validated (or val_config_inds)." "Optimizer" default_doc="0.2 if the fit is validated, else 0" category="validation" see_also=["validate", "val_data", "val_xdatcar"]
@configtag val_weights Bool false "if true, same weights are used for training and validation (wE, wk and the weights dataset of the validation data)." "Optimizer" category="validation"
@configtag printeachbatch Bool get_verbosity(conf)>1 "profiler prints after each batch." "Optimizer" category="output" default_doc="true if verbosity > 1"
@configtag printeachiter Int64 1 "iteration interval for profiler prints." "Optimizer" category="output"
@configtag valeachiter Int64 1 "iteration interval for validation." "Optimizer" category="validation"

@configtag update_tb Bool true "update the TB parameters in a fit: true, false, or a list of parameter indices (in the order of params.dat)." "Optimizer" getter=:custom value=(conf -> conf("update_tb", "Optimizer") == "default" ? haskey(conf, "Optimizer") : conf("update_tb", "Optimizer")) default_doc="true in a fit" category="parameters"
@configtag wE Vector{Float64} Float64[] "weight of each band in the loss; single bands or ranges can be set with wE_<band> or wE_<first>-<last> (e.g. wE_3 = 2, wE_10-20 = 0.5). Ignored if the training structures differ in the number of bands; per-structure weights can be given as a weights dataset in the HDF5 eigenvalue file." "Optimizer" getter=:custom value=(conf -> conf("wE", "Optimizer") == "default" ? "1 for all bands" : conf("wE", "Optimizer")) default_doc="1 for all bands" category="bands and weights" see_also=["wk", "bandmin"]
@configtag wk Vector{Float64} Float64[] "weight of each k-point in the loss; single k-points or ranges can be set with wk_<k> or wk_<first>-<last> (e.g. wk_1 = 5)." "Optimizer" getter=:custom value=(conf -> conf("wk", "Optimizer") == "default" ? "1 for all k-points" : conf("wk", "Optimizer")) default_doc="1 for all k-points" category="bands and weights" see_also=["wE"]
@configtag eig_fit Bool true "fit to eigenvalue data; at the moment only the default of eig_val (the training data is chosen by hr_fit)." "Optimizer" getter=:custom default_doc="true (false if hr_fit = true)" category="data" see_also=["hr_fit"]
@configtag eig_val Bool true "validate with eigenvalue data." "Optimizer" getter=:custom default_doc="same as eig_fit" category="validation"


# ====================
# Per-structure losses (universal fits): band and k-point weights from the band edges and the weighting of eigenvalues
# and structures by their errors. All are off by default (the loss of main: the band and k-point weighted mean of
# |Δε|ⁿ). The band edges need N_VBM in the eigenvalue data (`<system>/N_VBM`); without it, only wE and wk are used.
# ====================
@configtag auto_band_weights Bool false "weight the bands automatically from the valence band maximum N_VBM of the eigenvalue data instead of wE: weight 1 for the valence bands and the first conduction bands, 0.1 for the higher conduction bands and the core bands (N_core_min). Needs N_VBM in the data, otherwise wE is used." "Optimizer" category="bands and weights" see_also=["band_edge_weight", "auto_kpoint_weights", "wE"]
@configtag auto_kpoint_weights Bool false "weight the k-points of the band edges (valence band maximum and conduction band minimum, needs N_VBM in the eigenvalue data) with 5 and all others with 1 instead of the weights wk." "Optimizer" category="bands and weights" see_also=["auto_band_weights", "gap_weight", "wk"]

"""
    band_edge_weight=1

The `band_edge_weight` tag multiplies the band weights of the valence band maximum and the conduction band minimum
bands (needs `N_VBM` in the eigenvalue data). `1` (default): no extra weight; `auto`: a quarter of the summed weights of
all bands, but at least 5 (with `auto_band_weights`, the band edges then get this weight).
"""
function get_band_edge_weight(conf::Config, wE)::Float64
    value = conf("band_edge_weight", "Optimizer")
    value == "default" && return 1.0
    lowercase(string(value)) == "auto" && return max(0.25 * sum(wE), 5)
    return value isa Number ? Float64(value) : parse(Float64, value)
end
@configtag band_edge_weight String "1" "factor of the band weights of the valence band maximum and the conduction band minimum bands (needs N_VBM in the eigenvalue data); auto: a quarter of the summed band weights, at least 5; 1: no extra weight." "Optimizer" getter=:custom value=(conf -> conf("band_edge_weight", "Optimizer") == "default" ? "1" : string(conf("band_edge_weight", "Optimizer"))) category="bands and weights" see_also=["auto_band_weights"]
@configtag gap_weight Float64 1.0 "factor of the weights of the two eigenvalues of the band gap (valence band maximum and conduction band minimum at their k-points; needs N_VBM in the eigenvalue data); 1: no extra weight." "Optimizer" category="bands and weights" see_also=["band_edge_weight"]
@configtag ls_weight Bool false "weight the gradient of each eigenvalue error by its size relative to the mean error of its band over the k-points (|Δε| / mean_k |Δε|), such that badly fitted eigenvalues get more weight. The weights are held fixed in the gradient; the reported loss includes them." "Optimizer" category="loss and learning rate" see_also=["min_delta", "system_ls_weight"]
@configtag system_ls_weight Bool false "weight the gradient of each structure by its loss relative to the (pc_weight-weighted) mean loss over all structures, such that badly fitted structures get more weight. The reported loss includes the structure weights." "Optimizer" category="loss and learning rate" see_also=["ls_weight", "pc_weight"]
@configtag min_delta Float64 0.0 "added to the absolute eigenvalue errors |Δε| before the relative error weights of ls_weight are computed." "Optimizer" category="loss and learning rate" see_also=["ls_weight"]
@configtag warmup_ratio Float64 0.0 "fraction of niter with an exponential warm-up of the learning rate (from lr_warmup to lr), followed by a cosine decay from lr to lr_min; 0: the learning rate schedule of earlier versions (cosine decay from lr to lr_min, updated after every batch)." "Optimizer" category="loss and learning rate" see_also=["lr", "lr_min", "lr_warmup"]
@configtag lr_warmup Float64 get_lr_min(conf)/100 "learning rate at the start of the warm-up (warmup_ratio > 0)." "Optimizer" default_doc="lr_min / 100" category="loss and learning rate" see_also=["warmup_ratio"]
@configtag shuffle_batches Bool false "shuffle the training structures of each MPI rank before they are split into nbatch batches in every iteration (stochastic mini-batches; set seed for reproducible batches); false: the same consecutive batches in every iteration." "Optimizer" category="loss and learning rate" see_also=["nbatch", "seed"]

# ====================
# Early stopping
# ====================
@configtag early_stopping Int64 0 "patience (in iterations) of early stopping: the fit stops if the validation metric (early_stopping_metric) has not improved for early_stopping iterations. Requires validate; the metric is only evaluated every valeachiter iterations. 0: off." "Optimizer" category="validation" see_also=["early_stopping_metric", "restore_best", "valeachiter"]
@configtag early_stopping_metric String "loss" "validation metric of early stopping: the validation loss (loss), the mean absolute error of the eigenvalues (mae) or the band gap error (bg); not case sensitive." "Optimizer" category="validation" values=["loss", "mae", "bg"] see_also=["early_stopping"]
@configtag restore_best Bool false "with early stopping, restore the parameters with the best validation metric at the end of the fit (also if it did not stop early); false: keep the parameters of the last iteration." "Optimizer" category="validation" see_also=["early_stopping"]
