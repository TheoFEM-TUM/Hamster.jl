# Environment-dependent Slater-Koster model (EnvSK)

The EnvSK model is the second ML model of the `ML` block (`method = envsk`). Instead of predicting matrix elements, it
makes the Slater-Koster parameters of every bond depend on the environment of the bond, and it adds an onsite crystal
field. Like TB, the correction transforms with the orbitals under rotations (it is covariant): a rotated structure has
the same eigenvalues. The model is linear in its parameters, so fits are cheap and stable, and the parameters start at
zero, i.e. at the TB model.

## Model

For a bond ``p`` between atoms ``i`` and ``j`` (every pair of the geometry tensor), every TB parameter ``v`` gets a
correction that is linear in features ``\phi_n(p)`` of the environment of the bond:

```math
H_p = \sum_v h_{vp} \left( V_v + \Delta V_{vp} \right), \qquad \Delta V_{vp} = \sum_n u_{nv} \, \phi_n(p),
```

with the angular parts ``h_{vp}`` of the geometry tensor and the weights ``u_{nv}`` (in eV). This is the absolute form of
a relative scaling ``V_v (1 + \sum_n w_{nv} \phi_n)`` with ``u = V w``, so the model does not depend on the TB
parameters, which can be fitted at the same time (`update_tb`). The features are invariant under rotations and
symmetric under the exchange of the two atoms, so the Hamiltonian stays Hermitian. The environment of an atom are its
neighbors closer than `rcut` of the `ML` block (by default the `rcut` of the `Options` block), with the smooth weight
``g(r) = (1 - (r/r_c)^2)^2``, in the distorted positions of the structure. All feature blocks are always used; their
sizes are set by the tags in the table.

| Feature block | Size (tag, default) | Features |
|---|---|---|
| coordination | ``3 n_s + n_s (n_s + 1) / 2`` for ``n_s`` species | deviations ``x`` of the smooth coordination numbers ``D_i^X = \sum_{k \in X} g(r_{ik})`` (per species ``X``) of both atoms from the reference structure: ``x_P + x_Q``, ``x_P - x_Q`` (bonds between different species), ``(x_P - x_Q)^2`` and products ``(x_P^X + x_Q^X)(x_P^Y + x_Q^Y)`` |
| radial | `envsk_radial` (6 B-splines) | cubic B-splines of the bond length: a correction of the distance dependence of every TB parameter |
| angular | `envsk_angular` (``l_{max}`` = 4) | bond-centred sums ``T_i^{l,X} = \sum_{k \in X, k \neq j} g(r_{ik}) P_l(\cos\theta_{jik})`` at both atoms, ``l = 1 \dots l_{max}``, as ``T_P + T_Q`` and ``T_P - T_Q``: bond angles such as octahedral tilts |
| kernel | `envsk_kernel` (20 points per species pair), `envsk_kernel_sigma` (1.0) | Gaussian kernels ``\exp(-|\psi_p - \psi_m|^2 / (2 \sigma^2 \dim \psi))`` of the bond descriptor ``\psi`` (coordination numbers, angular sums and length of the bond) against reference bonds ``\psi_m`` of the same species pair: nonlinear in the environment, still linear in the weights |

The coordination features are deviations from the reference structure (the `poscar` of the `Supercell` block for
trajectories): they vanish for a structure without displacements, e.g. a single POSCAR. The descriptor of the kernel
features is scaled by the standard deviation of each component over the training bonds. The kernel points are selected
from the bonds of every species pair of the training structures as the data points of the kernel model: k-means
clustering into `ncluster` clusters (default 1) and `sampling` in every cluster (default `farthest` for
`method = envsk`), first on every MPI rank, then from the points of all ranks. They therefore depend on the random
numbers (`seed`) and on the number of MPI ranks, like the data points of the kernel model.

### Crystal field

Every atom with s and/or `px py pz` orbitals gets onsite blocks from the arrangement of its neighbors ``j`` (bond vector
``\mathbf{d}``, radial functions ``R_m(r) = (1 - r/r_c)^{2+m}``, `envsk_cf_nradial` of them, default 2):

- s-p mixing (dipole): ``H[s, p_u] = \sum_j V_{ij} \, (\mathbf{u} \cdot \hat{\mathbf{d}})``, e.g. the lone pair of Pb
  6s with 6p in a local field;
- p-p splitting (quadrupole): ``H[p_u, p_{u'}] = \sum_j Q_{ij} \, ((\mathbf{u} \cdot \hat{\mathbf{d}})(\mathbf{u}' \cdot \hat{\mathbf{d}}) - \mathbf{u} \cdot \mathbf{u}'/3)``;
- shifts of the s and p levels (monopole): ``\sum_j M_{ij}``, i.e. environment-dependent onsite energies, e.g. next to a
  vacancy.

``V_{ij}``, ``Q_{ij}`` and ``M_{ij}`` are linear in coefficients per radial function and pair of species. The dipole term
vanishes for a center of inversion of the neighbors and the quadrupole term for cubic symmetry. Atoms with hybrid
orbitals and d orbitals do not get crystal-field terms.

### Parameters

Only weights and crystal-field coefficients that can change the Hamiltonian are parameters: a weight ``u_{nv}`` if the
feature ``n`` is nonzero for at least one training bond of the TB parameter ``v``, a crystal-field coefficient if it
enters the onsite block of a training atom. All others would have a zero gradient in every iteration, e.g. weights of
onsite energies and of TB parameters without bonds within the cutoff, difference features of bonds between atoms of one
species, kernel features of other species pairs, B-splines beyond all bond lengths, or crystal-field terms of orbitals
an atom does not have. The fitted model is the same as with all weights, but the number of parameters is the number
that is actually fitted (reported in the model summary). The validation set and later runs use the parameters of the
training model.

## Usage

```
begin ML
  method = envsk
end
```

With the defaults, this is the model with all feature blocks described above. The number of parameters is the number of
active weights plus crystal-field coefficients (see the model summary); `lambda` of the `Optimizer` block regularizes
them. As the parameters start at zero, a larger learning rate and more iterations than for a refit of the kernel model
may be needed. The other tags of the kernel model (`npoints`, `sim_params`, ...) do not apply to `method = envsk`, and
`mode = expand` and `sim_mat` are not available.

The validation set and later runs use the species, radial range, kernel points and parameters of the training model.
The model works with SOC, sparse Hamiltonians, MPI and the GPU (`device`).

## Parameter file

A fit writes the model to `ml_params.h5` (tag `filename` of the `ML` block, with `.h5`): all weights (zero for those
that are not parameters) with the labels of their TB parameters, all crystal-field coefficients, the species, radial
range, kernel points and the masks of the parameters, and the settings that define the model (`rcut` and the `envsk_*`
tags). Load it with `init_params = ml_params.h5` in the `ML` block: settings that are not given in the `ML` block are
taken from the file, settings that are given and differ raise an error. Model files (`save_model`) contain the same
data.

## Model Summary

The summary in `hamster.out` lists the bonds, the number of features of each block, the weights and crystal-field
coefficients that are parameters, the kernel points per species pair and the coverage of the bonds by the kernel
points, e.g. for GaAs MD snapshots (hybrid orbitals, so no crystal field):

```
  EnvSK Model Summary (training set)
--------------------------------------------------------------------------------
      structures:                  4
      bonds:                       2240
      species:                     Ga, As
      environment cutoff (Å):      5.0
      features:                    34: coordination 9, radial 5, angular 8,
                                   kernel 12
      radial range (Å):            2.00 - 8.00
      weights:                     660 of 1156 (features × TB parameters; the
                                   others multiply features that are zero for
                                   all training bonds)
      TB parameters with weights:  30
      crystal-field coefficients:  0 of 32
      kernel points:               Ga+Ga 4, Ga+As 4, As+As 4

  Coverage: largest kernel feature of every bond
    species            bonds    min     p1     p5 median  <0.5 %
    As+As                672  0.780  0.795  0.820  0.889    0.00
    Ga+As                896  0.788  0.806  0.835  0.922    0.00
    Ga+Ga                672  0.783  0.791  0.817  0.902    0.00

================================================================================
```

The coverage is the largest kernel feature of each bond, i.e. its similarity to the most similar kernel point. Bonds
with small kernel features lie outside the training bonds: there, the kernel part of the correction is close to zero,
while the other feature blocks still apply.
