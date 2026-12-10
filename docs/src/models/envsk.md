# Environment-dependent Slater-Koster model (EnvSK)

The EnvSK model is the second ML model of the `ML` block (`method = envsk`). Instead of predicting matrix elements, it
makes the Slater-Koster parameters of every bond depend on the environment of the bond, and it adds an onsite crystal
field. Like TB, the correction transforms with the orbitals under rotations (it is covariant): a rotated structure
has the same eigenvalues. The model is linear in its parameters, so fits are cheap and stable, and the weights start
at zero, i.e. at the TB model.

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
``g(r) = (1 - (r/r_c)^2)^2``, in the distorted positions of the structure.

| Feature block | Tag | Features |
|---|---|---|
| coordination | `envsk_coordination` (default `true`) | deviations ``x`` of the smooth coordination numbers ``D_i^X = \sum_{k \in X} g(r_{ik})`` (per species ``X``) of both atoms from the reference structure: ``x_P + x_Q``, ``x_P - x_Q`` (pairs of different species), ``(x_P - x_Q)^2`` and products ``(x_P^X + x_Q^X)(x_P^Y + x_Q^Y)`` |
| radial | `envsk_radial` (number of B-splines) | cubic B-splines of the bond length: a correction of the distance dependence of every TB parameter |
| angular | `envsk_angular` (maximum degree ``l_{max}``) | bond-centred sums ``T_i^{l,X} = \sum_{k \in X, k \neq j} g(r_{ik}) P_l(\cos\theta_{jik})`` at both atoms, ``l = 1 \dots l_{max}``: bond angles such as octahedral tilts |
| kernel | `envsk_kernel` (points per species pair), `envsk_kernel_sigma` | Gaussian kernels ``\exp(-|\psi_p - \psi_m|^2 / (2 \sigma^2 \dim \psi))`` of the bond descriptor ``\psi`` (coordination numbers, angular sums and length of the bond) against reference bonds ``\psi_m`` of the same species pair: nonlinear in the environment, still linear in the weights |

The descriptor of the kernel features is scaled by the standard deviation of each component over the training bonds.
The kernel points are chosen by farthest-point sampling from the bonds of the training structures (first on every MPI
rank, then from the points of all ranks), so they depend on the number of MPI ranks, like the data points of the
kernel model.

### Crystal field

With `envsk_cf = true`, every atom gets onsite blocks for its s and p orbitals from the arrangement of its neighbors
``j`` (bond vector ``\mathbf{d}``, radial functions ``R_m(r) = (1 - r/r_c)^{2+m}``, `envsk_cf_nradial` of them):

- s-p mixing (dipole): ``H[s, p_u] = \sum_j V_{ij} \, (\mathbf{u} \cdot \hat{\mathbf{d}})``, e.g. the lone pair of Pb
  6s with 6p in a local field;
- p-p splitting (quadrupole): ``H[p_u, p_{u'}] = \sum_j Q_{ij} \, ((\mathbf{u} \cdot \hat{\mathbf{d}})(\mathbf{u}' \cdot \hat{\mathbf{d}}) - \mathbf{u} \cdot \mathbf{u}'/3)``;
- with `envsk_cf_monopole = true`, shifts of the s and p levels by ``\sum_j M_{ij}`` (environment-dependent onsite
  energies, e.g. next to a vacancy).

``V_{ij}``, ``Q_{ij}`` and ``M_{ij}`` are linear in coefficients per radial function and pair of species. The dipole term
vanishes for a center of inversion of the neighbors and the quadrupole term for cubic symmetry. The crystal field needs
p orbitals `px py pz` with the default axes (no hybrid orbitals); d orbitals do not get crystal-field terms.

## Usage

The richest model uses all feature blocks and the crystal field:

```
begin ML
  method = envsk
  rcut = 6.0
  envsk_radial = 6
  envsk_angular = 4
  envsk_kernel = 20
  envsk_cf = true
  envsk_cf_monopole = true
end
```

Start with the coordination and radial features and add the angular and kernel features and the crystal field when
they reduce the validation error. The number of weights is the number of features times the number of TB parameters,
plus the crystal-field coefficients; `lambda` of the `Optimizer` block regularizes them. The tags of the kernel model
(`npoints`, `sim_params`, ...) do not apply to `method = envsk`, and `mode = expand` and `sim_mat` are not available.

The validation set and later runs use the species, radial range and kernel points of the training model. The model
works with SOC, sparse Hamiltonians, MPI and the GPU (`device`).

## Parameter file

A fit writes the weights to `ml_params.h5` (tag `filename` of the `ML` block, with `.h5`): the weights with the labels
of their TB parameters, the crystal-field coefficients, the species, radial range and kernel points, and the settings
that define the model (`rcut`, the `envsk_*` tags). Load it with `init_params = ml_params.h5` in the `ML` block:
settings that are not given in the `ML` block are taken from the file, settings that are given and differ raise an
error. Weights of TB parameters that the file does not contain start at zero. Model files (`save_model`) contain the
same data.

## Model Summary

The summary in `hamster.out` lists the bonds, the number of features of each block, the weights and crystal-field
coefficients, the kernel points per species pair and the coverage of the bonds by the kernel points, e.g. for GaAs MD
snapshots:

```
================================================================================
  EnvSK Model Summary (training set)
--------------------------------------------------------------------------------
      structures:                  4
      bonds:                       2240
      species:                     Ga, As
      environment cutoff (Å):      5.0
      features:                    34: coordination 9, radial 5, angular 8,
                                   kernel 12
      radial range (Å):            2.00 - 8.00
      weights:                     1156
      crystal-field coefficients:  0
      kernel points:               Ga+Ga 4, Ga+As 4, As+As 4

  Coverage: largest kernel feature of every bond
    species            bonds    min     p1     p5 median  <0.5 %
    As+As                672  0.371  0.413  0.464  0.632    9.23
    Ga+As                896  0.386  0.422  0.485  0.723    6.47
    Ga+Ga                672  0.423  0.453  0.501  0.666    4.76
================================================================================
```

The coverage is the largest kernel feature of each bond, i.e. its similarity to the most similar kernel point. Bonds
with small kernel features lie outside the training bonds: there, the kernel part of the correction is close to zero,
while the other feature blocks still apply.
