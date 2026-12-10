# [Command-Line Interface](@id man-cli)

The `hamster` executable in the `Hamster.jl` folder runs calculations and installs, updates and precompiles Hamster. It finds its own folder at runtime, so it can also be called through a symlink or from `PATH`.

```bash
hamster [-t THREADS] [--conf FILE] [--TAG VALUE ...]   # run a calculation
hamster --install [OPTIONS]                           # install the dependencies and precompile Hamster
hamster --update [--no-pull]                          # pull the latest code, update the dependencies, precompile
hamster --precompile                                  # precompile Hamster (and its GPU code on a GPU node)
hamster --tag NAME                                    # description of the input tag NAME (all blocks)
hamster --tags [BLOCK|TERM]                           # input tags of a block, or all tags matching TERM
hamster --version                                     # version of Hamster (and the git commit) and Julia
hamster --help                                        # overview of all commands and options
```

Only one command can be given per call (combining, e.g., `--update` and `--precompile` gives an error). Commands are recognized anywhere in the arguments, all other arguments are options of the command. `hamster --install --help` and `hamster --update --help` show the options of these commands.

## Running a calculation

```bash
[mpiexecjl -n NRANKS / srun] hamster [-t THREADS] [--conf FILE] [--TAG VALUE ...]
```

- `-t`, `--threads`: Number of Julia threads. Defaults to `SLURM_CPUS_PER_TASK` or `JULIA_NUM_THREADS`, if set.
- `--conf`: [Config file](@ref man-config) (default: `hconf` in the current directory).
- `--TAG VALUE`: Sets any config tag, e.g., `--verbosity 2`. Values given on the command line override the config file.

With MPI, start one `hamster` per rank with `mpiexecjl` or `srun`.

During the run, Hamster keeps its temporary files (per-rank Hamiltonian files, eigenvalues of single structures) in a
new folder `hamster_tmp_<random>` in the run folder and removes it at the end. Other files and folders in the run
folder, e.g. a folder `tmp`, are not touched, and several runs can share a folder as long as their output files
differ. Up to version 0.6.4, Hamster used the folder `tmp` and deleted it at the start and end of every run.

If one MPI rank stops with an error, `hamster` prints the error and stack trace of that rank, adds the error to
`hamster.out` and stops all ranks (`MPI.Abort`, exit code 1); before, the other ranks waited until the time limit of
the job. After such an abort, the temporary folder is kept. With one rank, the error is also added to `hamster.out`.

Warnings are printed to the standard error of the job and also written to `hamster.out` (lines starting with
`Warning:`), including the warnings from reading the config file, which appear below the header. A warning that is
given several times with the same text (e.g., in every trial of a hyperparameter optimization) is written once, and
the end of `hamster.out` gives the number of warnings of the run. Only the warnings of the first MPI rank are written
to `hamster.out`; most checks of the input run there.

The header of `hamster.out` lists the start time, the hosts, the BLAS library in use, the Hamster and Julia versions,
and the base RNG seed (the `seed` tag, or a random seed drawn on the first rank when `seed = none`; rank `r` seeds
with `seed + r`, so the logged base seed reproduces the run). During the run, the status lines that Hamster prints are also appended on the first rank:
one line per structure of a standard run, one line per training iteration and validation of a fit, with loss, time
and ETA in a human-readable format, followed by a final summary with the final train and validation loss and the
total time. The number of structures and k-points of the calculation and, for a fit, the eigenvalues and k-points of
the training data and the train/validation split per system are listed as well. The full per-iteration losses and
timings are stored in `hamster_out.h5`.

## Installation

```bash
hamster --install [--add_path yes/no] [--bashrc FILE] [--add_test_exec] [--test] [--gpu] [--mkl]
```

Installs the dependencies of Hamster, makes Hamster available in your default Julia environment (e.g., `using Hamster` in the REPL) and precompiles it. The default environment is the one `JULIA_PROJECT` points to, if set (as by the Julia modules on JSC systems), else `~/.julia/environments/v1.x`.

- `--add_path`: `yes` or `no` (default: `yes`). Adds the `Hamster.jl` folder to `PATH` in your `.bashrc` (only once, also if the installation is repeated).
- `--bashrc`: File to add `PATH` to (default: `~/.bashrc`).
- `--add_test_exec`: Also creates a `hamster_test` executable that runs the test suite.
- `--test`: Runs the test suite after the installation (up to 10 minutes).
- `--mkl`: Also installs [MKL.jl](https://github.com/JuliaLinearAlgebra/MKL.jl) (x86_64 only). `hamster` then uses Intel MKL instead of OpenBLAS for BLAS and LAPACK, which makes the dense diagonalization of large matrices considerably faster on Intel CPUs. MKL uses as many threads as Julia unless `MKL_NUM_THREADS` is set. The library in use is shown at the top of `hamster.out`.
- `--gpu`: Also installs [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) and [CUDSS.jl](https://github.com/exanauts/CUDSS.jl) for GPU runs. The GPU code is precompiled only if a GPU is available. Otherwise (e.g., on the login node of a cluster), run `hamster --precompile` once on a GPU node.

`julia hamster_install.jl [options]` does the same as `hamster --install`. If you installed Hamster before the `hamster` executable became part of the repository, delete the generated `hamster` file in the `Hamster.jl` folder before pulling the new version (git refuses to overwrite it).

## Update

```bash
hamster --update [--no-pull]
```

Pulls the latest code with `git pull --ff-only`, updates the dependencies and precompiles. If the pull fails (e.g., because of local changes or a diverged branch), the update stops; resolve this and update again. With `--no-pull`, only the dependencies are updated, e.g., if you manage the code with git yourself. If the `Hamster.jl` folder is not a git repository, only the dependencies are updated.

## Precompilation

```bash
hamster --precompile
```

Precompiles Hamster and, if CUDA.jl is installed and a GPU is available, its GPU code. `--install` and `--update` do this automatically. Run it yourself on a GPU node if Hamster was installed or updated on a machine without GPU (e.g., the login node of a cluster): GPU runs then start in a few seconds instead of compiling the GPU code at every start.

## Input tags

```bash
hamster --tag rcut           # description, block, type and default of rcut (in all blocks where it exists)
hamster --tag ncluter        # unknown name: suggests ncluster (ML block)
hamster --tags ML            # all tags of the ML block
hamster --tags ewald         # all tags whose name or description contains "ewald"
```

The same information is in the [list of input tags](@ref block-labels). In the Julia REPL, `Hamster.tag_help("rcut")`
and `Hamster.list_tags("ML")` print the same without starting a new Julia process.

## Version

```bash
hamster --version
```

Shows the version of Hamster, the git branch and commit (marked as modified if there are local changes), the path of the `Hamster.jl` folder and the Julia version.
