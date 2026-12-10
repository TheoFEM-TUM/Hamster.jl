# Kernel-based ML corrections

## Model Summary

When the model is built in a Hamster run, a summary is appended to `hamster.out`, with the number of descriptor
vectors (one per matrix element of all structures) and the coverage of the descriptors by the data points of the
kernel:

```
================================================================================
  ML Model Summary (validation set)
--------------------------------------------------------------------------------
      descriptor vectors:          20100

  Coverage: similarity of every descriptor to its most similar data point
    group        descriptors    min     p1     p5 median  <tol %  <0.5 %
    Br onsite           1296  0.744  0.776  0.879  0.984    0.00    0.00
    Pb onsite            768  0.151  0.335  0.688  0.946    0.00    2.21
    Br+Br              11124  0.041  0.157  0.713  0.954    0.00    3.74
    Br+Pb               6912  0.269  0.520  0.693  0.920    0.00    0.87

    Similarity exp(-|x - d|² / 2σ²) with σ = sim_params; percentiles with a
      resolution of 0.001.
    <tol %: fraction of descriptors with a similarity below sim_tol; <0.5 %:
      below 0.5.
    Descriptors with a small similarity to all data points are outside the
      training data; there, the ML correction is close to zero and the model
      falls back to TB.
================================================================================
```

For every descriptor ``x``, the coverage is the similarity to its most similar data point,
``\max_k \exp(-|x - d_k|^2 / 2\sigma^2)`` with ``\sigma`` = `sim_params`, grouped by ion pair and onsite terms.
Descriptors with a small similarity to all data points lie outside the training data: there, the ML correction is close
to zero and the model falls back to TB. `<tol %` and `<0.5 %` give the fraction of descriptors with a similarity
below `sim_tol` and 0.5. The validation
and evaluation models use the data points of the training (or loaded) model, so their coverage shows how well the
training data cover new structures, e.g. larger cells.


## Descriptor and data points

Every matrix element is described by a 9-dimensional descriptor

```
[overlap type, Z₁, Z₂, Δr, φ, θ₁, θ₂, env_i, env_j]
```

with the overlap type of the orbital pair, the atomic numbers, the distance, the angle between the orbital axes, the
angles of the two orbitals to the bond and the environment of the two orbitals. The ML correction of a matrix element is
``\sum_k c_k \exp(-|x - d_k|^2 / 2\sigma^2)`` over the data points ``d_k`` (``\sigma`` = `sim_params`).

| Tag (`ML` block) | Default | Effect |
|---|---|---|
| `overlap_scale` | `0` | Factor of the overlap type. `0`: the overlap type is 0 for all matrix elements, so all orbital pairs share the data points (the 8-dimensional descriptor of earlier versions; their `ml_params.dat` files are read with a zero first column). `1`: separate data points for every orbital pair and for on-site and neighbor elements (IDs 1–6 for the pairs of s, p and d orbitals, 8–13 on-site, as in `ML_features_GPU`; not for hybrid orbitals `sp3`, `sp3dr2`, which need `overlap_scale = 0`). |
| `apply_distortion_scaling` | `true` | With `apply_distortion` or `apply_distance_distortion`: distance ``\Delta r / r_\mathrm{cut} \cdot`` `strc_scale`, angles ``/ 2\pi \cdot`` `strc_scale`; the environment always ``\cdot`` `env_scale`. `false`: distances in Å, angles in radians, environment unscaled; `strc_scale` and `env_scale` only weight the clustering of `sample_strat = split`. |
| `sample_strat` | `cluster` | How the data points are drawn, see below. |

The data points are drawn from the descriptors of the training structures:

- `sample_strat = cluster`: k-means with `ncluster` clusters of the descriptors of every MPI rank, then `npoints / nranks`
  points per rank, shared out over the clusters by size and spread (`alpha`) and drawn randomly or by farthest-point
  sampling (`sampling`). The random numbers follow `seed`.
- `sample_strat = split`: the descriptors are grouped by their key (`key_dims`), the clusters are shared out over the
  keys by the variance and number of their descriptors (`alpha`, `nc_min`, `nc_max`, `n_ratio`), and the keys are
  distributed over the ranks. Every key is clustered with the weights `overlap_scale`, `Z_scale`, `R_scale` (and
  `strc_scale`, `env_scale` with `apply_distortion_scaling = false`) per dimension (`kernel_strat`, `sample_norm`), the
  descriptors of a structure weighted with ``N_\mathrm{strc}^f`` (`weight_factor` = ``f``). The sampling is
  deterministic (independent of `seed`); identical data points are merged, and their number weights the gradient of
  their parameter.

`key_dims` (default: none) counts the dimensions of the 9-dimensional descriptor (1: overlap type, 2 and 3: atomic
numbers); `key_dims` of the 8-dimensional descriptor of earlier versions shift by one, e.g. `1 2` becomes `2 3`. Without
`key_dims`, `sample_strat = split` treats all descriptors as one key.

The defaults (`overlap_scale = 0`, `apply_distortion_scaling = true`, `sample_strat = cluster`, no `key_dims`, and
`sim_mat = false` with one system) give the model of the `main` branch. Fits of the `ML_features_GPU` branch used other settings; to be
refitted the same way, the `ML` block needs

```
overlap_scale = 1
apply_distortion_scaling = false
sample_strat = split
key_dims = 1 2 3
sim_mat = true     # default with more than one system
```

Their `ml_params.dat` files are read with `overlap_scale`, `apply_distortion_scaling` and `key_dims` from the header
automatically (see [Parameter file](#Parameter-file)). `sim_mat` is not stored: it is `true` by default with more than one
system (universal structure file, as in the fits of that branch); with a single system it must be set.

## Precomputed similarities (`sim_mat`)

With `sim_mat = true` in the `ML` block (default: `true` with more than one system, `false` with one), Hamster computes the similarities between the descriptor of every matrix
element and the kernel points once, when the model is built, and keeps those above `sim_tol`. With `key_dims`, only the
kernel points with the same values of these (discrete) descriptor dimensions are compared, e.g. the same pair of
species. Building a Hamiltonian is then a sparse product of the stored similarities with the parameters, which saves
the kernel evaluation in every iteration of a fit.

The stored similarities take about 8 bytes each (one `Float32` value and one `Int32` index, packed per lattice
vector; the similarities lie between `sim_tol` and 1, so `Float32` is accurate to about 1e-7). How many are kept depends on the number of kernel points and their width `sim_params`: with thousands of kernel
points, every matrix element can keep hundreds of them, and the precomputed matrix then needs far more memory than the
descriptors themselves (72 bytes per matrix element). For a single evaluation, e.g. a standard run of large cells, the
direct evaluation (`sim_mat = false`) is therefore usually faster and needs less memory. The direct evaluation is also
exact, while the precomputed matrix drops the similarities below `sim_tol`.

`sim_mat`, `sim_tol` and `key_dims` only determine how the model is evaluated. They are not stored in model files
(`save_model`); when a model is loaded, the values of the config file apply.

## Parameter file

A fit writes the ML parameters and data points to `ml_params.dat` (tag `filename` of the `ML` block). Its header lists
the settings that define the model: `rcut`, `sim_params`, `env_scale`, `Z_scale`, `overlap_scale`, `strc_scale`,
`R_scale`, `apply_distortion`, `apply_distance_distortion`, `apply_distortion_scaling`, `apply_orthogonality` and
`key_dims`, and the pair
selection of the Options block (`rcut_pair_selection` and the pair cutoffs `rcut_<A>_<B>`, which must agree with the
config file). The data points have the 9 dimensions of the descriptor. Files with the 8-dimensional data points of
earlier versions (without the overlap type) are read with `overlap_scale = 0` (the default), as data points with overlap
type 0; other numbers of dimensions raise an error. When the file is loaded (`init_params` of
the `ML` block, or `filename` with `mode = expand`), settings that are not given in the `ML` block are taken from the
header, so the model is used with the settings it was fitted with. Settings that are given and differ raise an error (not in hyperparameter optimizations, which vary them).
Files of earlier versions, whose header has only some of these settings, use the defaults for the others; files of the
`ML_features_GPU` branch (with `overlap_scale` but without `apply_distortion_scaling` in the header) are read with
`apply_distortion_scaling = false`, the unscaled descriptor they were fitted with, and, if their header has no
`key_dims`, with `key_dims = 1 2 3`. Headers without `overlap_scale` (main and earlier versions) count `key_dims` in the
8-dimensional descriptor without the overlap type; they are shifted by one when read (main's `key_dims = 1 2`, the
atomic numbers, become `2 3`).

The data points are written unscaled by default: distances in Å, angles in radians and the environment entries without
`env_scale`, i.e. the descriptor entries divided by the factors of `apply_distortion_scaling` (`Δr / rcut · strc_scale`,
`angle / 2π · strc_scale`, `env · env_scale`); the overlap type and the atomic numbers are written as they are. With
`scaled_data_points = true` in the `ML` block they are written scaled, as the descriptor (and as main writes them). The
header records which (`scaled_data_points = true` or `false`), and the file is read accordingly, whatever the tag in the
`ML` block says: unscaled data points are scaled with the settings of the file. Files without `scaled_data_points` in
the header (main and earlier versions) are read as scaled. If a scaling factor is zero (`strc_scale = 0` or
`env_scale = 0`), the data points cannot be unscaled and are written scaled, with a warning.
