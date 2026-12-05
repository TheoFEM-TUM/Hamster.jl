# [Parameter Optimization](@id optim-run)

```@docs
Hamster.run_calculation(::Val{:optimization}, ::Any, ::Config)
```

## Loss of every structure

Every training structure has its own loss (n = 1 for `loss = MAE`, 2 for `MSE`):

```math
L = \frac{1}{\sum_b w_b \sum_k w_k} \sum_{b,k} w_b \, w_k \, v_{bk} \, |\varepsilon_{bk} - \varepsilon^\mathrm{ref}_{bk} - \Delta|^n
```

- `Δ` is the energy offset of the structure (`offset = true`; off by default): the mean difference to the reference,
  shared by all structures of a system (`offset_mode = system`), by all structures (`one`) or computed for every
  structure (`individual`), see [Energy offset of the reference](@ref).
- Band and k-point weights `w`: the weights `wE` and `wk` of the config (ones by default). With the valence band maximum
  of the structure in the eigenvalue file (dataset `N_VBM`, see below), there are optional automatic weights:
  `auto_band_weights` (1 for the valence bands and the first conduction bands, 0.1 for the higher conduction bands and
  the `N_core_min` core bands), `auto_kpoint_weights` (5 for the k-points of the band edges, 1 for the others),
  `band_edge_weight` (factor of the weights of the valence band maximum and conduction band minimum bands; `auto`: a
  quarter of the summed band weights, at least 5) and `gap_weight` (factor of the two band-gap eigenvalues).
- `v` are the weights of the `weights` dataset of the data file (ones without it), see
  [Weights of the bands and k-points](@ref).

The loss of the fit is the mean of the losses of the structures, weighted with `pc_weight` for the primitive-cell
systems (`<system>_PC`) and 1 for all other structures. With the defaults (no offset, no automatic weights, no relative
error weights), this is the loss of a single-loss fit: the (band and k-point weighted) mean of the errors over all
eigenvalues and structures, as in earlier versions.

### Reported loss and gradient weights

Two options put more weight on badly fitted eigenvalues or structures (both off by default):

- `ls_weight = true`: every error is weighted by its size relative to the mean error of its band over the k-points
  (`|Δε| / mean_k |Δε|`, with `min_delta` added to `|Δε|`). The weights are held fixed in the gradient.
- `system_ls_weight = true`: the loss of every structure is weighted by its loss relative to the (`pc_weight`-weighted)
  mean loss of all structures.

The reported loss is the loss that the fit minimizes, with these weights: the training and validation loss in
`hamster.out` and `hamster_out.h5`, the objective of a hyperparameter optimization (`metric = loss`) and the metric of
early stopping (`early_stopping_metric = loss`). With both options off, it is the loss above, as in earlier versions
of main; with them, it is larger than the plain loss, since large errors count more, so compare fits with different
settings by the MAE and the band gap error. The MAE is the plain mean absolute error of the eigenvalues, the band gap
error (`BG`) the mean over the structures with `N_VBM` (`NaN` if no structure has it). The losses per system are the
means of the structure losses (with `ls_weight`) over the structures of the system.

### Learning rate

The learning rate decays from `lr` to `lr_min` with a cosine. With `warmup_ratio = 0` (default), the rate is updated
after every batch as in earlier versions: the first batch of iteration k uses lr_min + ½ (lr − lr_min)(1 + cos(π (k − 1) / niter)),
the other batches the rate of iteration k. With `warmup_ratio > 0`, the rate rises exponentially from `lr_warmup`
(default `lr_min / 100`) to `lr` during the first `warmup_ratio × niter` iterations and then decays with a cosine to
`lr_min` at the last iteration, the same for all batches of an iteration.

## Data files of universal fits

In universal mode, the structure file (`xdatcar` of the `Supercell` block) has one group per system, in one of two
layouts (detected per group, or set with `strc_format`):

| `strc_format` | datasets of a system group                                                          | reference structure    |
|:------------- |:----------------------------------------------------------------------------------- |:---------------------- |
| `configs`     | `configs` (3 × atoms × configurations), `rs_atom` (3 × atoms), `lattice` (3 × 3), `atom_types` | `rs_atom`              |
| `positions`   | `positions` (3 × atoms × configurations), `lattice` (3 × 3 × configurations or 3 × 3), `atom_types` | first configuration    |

Positions are fractional. Groups named `<system>_PC` are primitive cells, which are only used with `pc_weight ≠ 0`
(their weight relative to one supercell configuration, times `Nconf`) or `pc_only = true` (only the primitive cells
are fitted, all with weight 1; `pc_weight_val` and `pc_only_val` for the validation set). Earlier versions fitted only
the primitive cells with `pc_weight × Nconf > 100000`; such a config now gives a warning. `systems` selects some of
the systems. The validation structures can come from a file of their own (`val_xdatcar`,
see [Validation set](@ref)).

The eigenvalue file (`train_data`, `val_data`) has the same groups with `eigenvalues`, `kpoints` and optionally
`weights` (see below), `N_VBM` (index of the valence band maximum among the fitted bands) and `N_core_min` (number of
core bands, weighted with 0.1 with `auto_band_weights`). Configuration indices (`config_inds`, `val_config_inds`) can be read from an `.h5`
file per system (`<system>/train_config_inds`) or for all systems (`train_config_inds` in the root of the file).
## Validation set

A fit is validated if `val_data`, `val_mode` or `val_ratio` is set. With `val_mode = pc`, the validation set is the
primitive cell of `val_data` (also when the training data are MD structures). With `val_mode = md` (or universal), it
consists of round(`Nconf` × `val_ratio`) configurations between `Nconf_min` and `Nconf_max` that are not in the
training set, or of `val_config_inds`. If this leaves no validation structure, the fit stops with an error.

The validation structures can also come from a trajectory of their own, e.g. another temperature or larger cells:
`val_xdatcar` (and `val_poscar`, its reference structure in md mode) in the `Supercell` block, with the eigenvalues in
`val_data` (structure `n` of `val_data` belongs to configuration `n` of `val_xdatcar`). The validation set is then all
configurations of this file, or those of `val_config_inds`, independent of the training set; `Nconf`, `val_ratio`,
`Nconf_min` and `Nconf_max` apply only to the training set. Prepared training and validation files (e.g. subsets of a
larger data set) are used completely with `Nconf` = `Nconf_max` = number of training configurations and `val_xdatcar`.
Earlier versions read `val_xdatcar` and `val_poscar` from the `Optimizer` block; config files with them there still
work, with a warning.

```
begin Supercell
    xdatcar = train/structures.h5
    val_xdatcar = val/structures.h5
end

begin Optimizer
    train_data = train/eigenval.h5
    val_data = val/eigenval.h5
    val_mode = md
end
```

In universal mode, `val_xdatcar` has one group per system, like `xdatcar`; it may contain only some of the systems of
the training set, or other systems whose species are in the training set. The indices of `config_inds` and
`val_config_inds` given as an HDF5 file are read from the group of each system (`<system>/train_config_inds`,
`<system>/val_config_inds`, the layout of `hamster_out.h5` of a universal fit), so every system can have its own
configurations; datasets at the top of the file apply to all systems.

Without `val_xdatcar`, the validation structures come from `xdatcar`, whose systems are read with `train_mode`: universal
validation structures then need `train_mode = universal`. To validate a fit of other training data (e.g. a primitive
cell, `train_mode = pc`) on a universal file, give the file as `val_xdatcar`; a `Supercell` block that only sets
`val_xdatcar` (and `val_poscar`) does not change the default `train_mode` (pc).

```
begin Supercell
    val_xdatcar = structures.h5
end

begin Optimizer
    train_mode = pc
    train_data = EIGENVAL
    val_mode = universal
    val_data = eigenval.h5
end
```

Before the structures are read, the trajectories and HDF5 data files are checked against the modes that read them: md
mode reads a single trajectory (an XDATCAR, or an HDF5 file with `positions` and `lattice` at the top level, data with
`eigenvalues` at the top level), universal mode an HDF5 file with one group per system (`positions`, `lattice`,
`atom_types`, or the `configs` layout, see above; data with `eigenvalues` in the group of every system). A file of the other layout stops the run with an
error that names the input tag, the file and the mode.

With MPI, the training structures are split over the ranks and the validation structures over the ranks with training
structures, so a rank can have training structures but no validation structure. The validation loss is the mean over
all validation structures.

By default, every rank gets the same number of structures (contiguous chunks of the list of structures, as in earlier
versions). With `balance_ranks = true` (`Supercell` block), the structures are distributed by their estimated size
(number of Hamiltonian matrix elements of the reference structure of their system, universal mode): the largest first,
each onto the rank with the lowest total so far. This evens out the memory and the time per step when the systems
differ much in size.

## Batches

With `nbatch` > 1 (`Supercell` block), the parameters are updated `nbatch` times per iteration, each time with the
gradient of one batch of training structures. With MPI, every rank splits its own training structures into `nbatch`
batches, and batch `b` of the fit consists of batch `b` of all ranks. A rank with fewer structures than `nbatch` has
empty batches at the end. If `nbatch` is larger than the number of training structures of every rank, the fit uses as
many batches as the rank with the most structures has (with a warning).

## Weights of the bands and k-points

Besides the automatic weights, there are two ways to weight the eigenvalues:

- `wE` and `wk` (and `wE_<band>`, `wk_<k>` for single bands or ranges) in the `Optimizer` block weight the bands and
  k-points by their index (unless `auto_band_weights` or `auto_kpoint_weights` replace them for structures with
  `N_VBM`). They are ignored for structures with another number of bands or k-points, e.g. in
  universal mode with systems of different size.
- A dataset `weights` in the HDF5 eigenvalue file, next to `eigenvalues`: one weight per eigenvalue. It works in all
  modes (pc, md, universal: in the group of each system) and for any number of bands per system, so it can, for
  example, put more weight on the band edges or on a defect level of each structure, or exclude bands with weight 0.

The `weights` dataset has the shape of the eigenvalues (bands × k-points × structures), bands × k-points (the same for
all structures) or bands (the same for all k-points and structures). It covers the bands of the file, like
`eigenvalues`; the fitted bands (`bandmin`, `bandinclude`) are taken from it in the same way. The weights must be
finite and non-negative and not all zero for the fitted bands of a structure.

Every error |ε - ε_ref|ⁿ is multiplied by its weight, with the same normalization as without weights: weights of one
give the unweighted loss, and a weight of 2 on all eigenvalues of a system doubles its share of the total loss. With
`wE` and `wk` as well, the weights are multiplied. The validation loss uses the weights of the validation data only if
`val_weights = true`.

```julia
using HDF5
h5open("eigenval.h5", "r+") do f
    E = read(f["eigenvalues"])                  # bands × k-points × structures
    W = ones(size(E))
    W[end-3:end, :, :] .= 0                       # e.g. bands above the converged DFT bands
    f["weights"] = W
end
```

## Energy offset of the reference

DFT eigenvalue codes set the energy zero per calculation: it depends, for example, on the cell volume (the average
potential of the cell) or on the vacuum level of a slab. When the training structures come from cells of different
volumes, from MD frames whose reference potential drifts, or from a mix of bulk and surface calculations, a rigid
shift of the reference eigenvalues between structures would otherwise enter the loss as a large error. With
`offset = true`, a constant energy offset (model minus reference) is fitted for each structure (or system) and removed
from the eigenvalue errors before the loss is evaluated, so that only the shape of the bands is fitted and the absolute
energy zero of the reference is not.

```
begin Optimizer
    offset = true
    offset_mode = individual
end
```

The `offset_mode` tag sets the granularity of the offset:

- `system` (default): one offset per system of `train_mode = universal` (the systems of `sources.toml` or the HDF5
  groups); the primitive-cell system (a group name ending in `_PC`) shares the offset of its supercells. With MPI, the
  offsets are averaged per system over the structures of all ranks.
- `one`: a single offset for all structures, e.g. if all training structures share one shifted energy zero.
- `individual`: one offset per structure, computed on the fly from its eigenvalues in every forward and backward pass.

The offset of a structure is the mean of (ε_model − ε_ref) over its bands and k-points; with `weighted_offset = true`
(default), the mean is weighted with the band and k-point weights of the loss (`wE`, `wk`, not the `weights` dataset of
the data file), with `weighted_offset = false` it is the plain mean. The offsets are refitted from the current model
eigenvalues in every iteration up to `offset_step` (default: `niter`, i.e. they are refitted throughout the fit) and
frozen afterwards, so that the loss can converge to a fixed target. The validation loss uses its own offsets,
refitted on the validation data in the same way. In the gradient, the offset is treated as a constant (it is refitted
between iterations, not differentiated): for `loss = MSE` this is exact also with `offset_mode = individual`, for
MAE or when the data have weights (`weights` dataset) it is an approximation.

The offsets are a quantity of the loss only: they are not model parameters and do not enter `params.dat`,
`ml_params.dat` or a saved model file. With `onsite_shift = step` or `end`, the diagonal onsite parameters of the TB
model are additionally shifted by minus the mean offset across systems (after every update step or once at the end of
the fit), which moves the TB spectra rigidly onto the reference energies on average; `onsite_shift = none` (default)
leaves the parameters untouched. With `offset = false` (default), nothing changes: the loss, the fitted parameters and
all output files are the same as without this option.
