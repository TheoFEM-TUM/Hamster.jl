# [Parameter Optimization](@id optim-run)

```@docs
Hamster.run_calculation(::Val{:optimization}, ::Any, ::Config)
```

## Loss of every structure

Every training structure has its own loss (n = 1 for `loss = MAE`, 2 for `MSE`):

```math
L = \frac{1}{\sum_b w_b \sum_k w_k} \sum_{b,k} w_b \, w_k \, v_{bk} \, |\varepsilon_{bk} - \varepsilon^\mathrm{ref}_{bk} - \Delta|^n
```

- `Δ` is the energy offset of the structure (`offset = true`, default): the mean difference to the reference, shared by
  all structures of a system (`offset_mode = system`), by all structures (`one`) or computed for every structure
  (`individual`). The diagonal onsite parameters are shifted by the mean offset (`onsite_shift`).
- `v` weights every error by its size relative to the mean error of its band (`ls_weight = true`, default).
- The structures are weighted by their loss relative to the mean loss (`system_ls_weight = true`, default) and by
  `pc_weight` for the primitive-cell systems (`<system>_PC`).
- Band and k-point weights `w`: with the valence band maximum of the structure in the eigenvalue file (dataset
  `N_VBM`, see below), automatic weights (`auto_band_weights`, `auto_kpoint_weights`) with extra weight on the band
  edges (`band_edge_weight`, `gap_weight`); without `N_VBM` (e.g. data from an EIGENVAL file), the weights `wE` and
  `wk` of the config (ones by default).

With `offset = false`, `ls_weight = false` and `system_ls_weight = false`, the loss of data without `N_VBM` is the
plain (weighted) mean of the errors over all eigenvalues and structures.

## Data files of universal fits

In universal mode, the structure file (`xdatcar` of the `Supercell` block) has one group per system, in one of two
layouts (detected per group, or set with `strc_format`):

| `strc_format` | datasets of a system group                                                          | reference structure    |
|:------------- |:----------------------------------------------------------------------------------- |:---------------------- |
| `configs`     | `configs` (3 × atoms × configurations), `rs_atom` (3 × atoms), `lattice` (3 × 3), `atom_types` | `rs_atom`              |
| `positions`   | `positions` (3 × atoms × configurations), `lattice` (3 × 3 × configurations or 3 × 3), `atom_types` | first configuration    |

Positions are fractional. Groups named `<system>_PC` are primitive cells, which are only used with `pc_weight > 0`,
and `systems` selects some of the systems. With `val_ratio = 0`, the validation structures are sampled separately,
from `xdatcar_val` if given.

The eigenvalue file (`train_data`, `val_data`) has the same groups with `eigenvalues`, `kpoints` and optionally
`weights` (see below), `N_VBM` (index of the valence band maximum among the fitted bands) and `N_core_min` (number of
core bands, weighted with 0.1). Configuration indices (`config_inds`, `val_config_inds`) can be read from an `.h5`
file per system (`<system>/train_config_inds`) or for all systems (`train_config_inds` in the root of the file).

## Weights of the bands and k-points

Besides the automatic weights, there are two ways to weight the eigenvalues:

- `wE` and `wk` (and `wE_<band>`, `wk_<k>` for single bands or ranges) in the `Optimizer` block weight the bands and
  k-points by their index (for structures without `N_VBM`, or with `auto_band_weights = false` and
  `auto_kpoint_weights = false`). They are ignored for structures with another number of bands or k-points, e.g. in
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
