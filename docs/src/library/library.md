# Basis

```@autodocs
Modules = [Hamster]
Pages = ["adaptive_intp.jl", "basis.jl", "index.jl", "label.jl", "orbconfig.jl", "orbital.jl", "overlap.jl", "param.jl", "rllm.jl", "sh_transforms.jl", "sper_harm.jl"]
```

# Structure

```@autodocs
Modules = [Hamster]
Pages = ["grid.jl", "ion.jl", "lattice.jl", "methods.jl", "sk_transform.jl", "structure.jl", "supercell.jl", "vec.jl"]
Filter = x -> !(x in [Hamster.run_calculation])
```

# TB

```@autodocs
Modules = [Hamster]
Pages = ["eff_ham.jl", "model/ham.jl", "model/chebyshev.jl", "ham_grad.jl", "ham_write.jl", "model/model.jl", "model/populations.jl"]
```

# SOC

```@autodocs
Modules = [Hamster]
Pages = ["soc_matrix.jl", "soc_model.jl", "soc_utils.jl"]
```

# ML

```@autodocs
Modules = [Hamster]
Pages = ["descriptor.jl", "kernel.jl", "kernel_precalced.jl", "simmat.jl"]
```

# Ewald

```@autodocs
Modules = [Hamster]
Pages = ["ewald_onsite.jl", "ewald.jl", "ewald_dipoles.jl", "ewald_slab.jl", "ewald_helper.jl", "ewald_response.jl", "ewald_sqe.jl", "ewald_scc.jl"]
```


# Optimization

```@autodocs
Modules = [Hamster]
Pages = ["adam.jl", "data.jl", "gd_optimizer.jl", "loss.jl", "optimize.jl", "profiler.jl"]
```

# Parsing functions

```@autodocs
Modules = [Hamster]
Pages = ["commandline.jl", "eigenval.jl", "parse/kpoints.jl", "poscar.jl", "parse/utils.jl", "wannier90.jl", "xdatcar.jl"]
```

# Main

```@autodocs
Modules = [Hamster]
Pages = ["main.jl"]
```

# Config

```@autodocs
Modules = [Hamster]
Pages = ["conf/read_config.jl", "conf/config.jl", "conf/tag_help.jl", "conf/defaults.jl", "strc_defaults.jl", "atom_defaults.jl",
         "basis_defaults.jl", "model_defaults.jl", "optim_defaults.jl", "supercell_defaults.jl", "ml_defaults.jl",
         "soc_defaults.jl", "hyperopt_defaults.jl", "ewald_defaults.jl", "dos_defaults.jl", "unfold_defaults.jl"]
```

```@docs
Hamster.check_model_contents
Hamster.check_model_species
Hamster.model_reference_means
```

# Output

```@autodocs
Modules = [Hamster]
Pages = ["output.jl", "out/model_summary.jl"]
```

# DOS, PDOS and COHP

```@autodocs
Modules = [Hamster]
Pages = ["out/dos.jl"]
Filter = x -> !(x in [Hamster.compute_dos, Hamster.orbital_labels, Hamster.DOSSettings])
```

# Band unfolding

```@autodocs
Modules = [Hamster]
Pages = ["out/unfold.jl"]
```

# Localization

```@autodocs
Modules = [Hamster]
Pages = ["out/localization_analysis.jl"]
```

# Device (GPU)

```@autodocs
Modules = [Hamster]
Pages = ["device/threads.jl", "device/device.jl", "device/kernels.jl", "device/linear_map.jl", "device/device_ham.jl"]
```
