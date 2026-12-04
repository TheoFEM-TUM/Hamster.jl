"""
    fcut(r, rcut)

Cut-off function whose value smoothly transitions to zero as `r` approaches `rcut`.
Ensures continuity by using a cosine-based smoothing function.

# Arguments
- `r`: The input distance.
- `rcut`: The cutoff radius beyond which the function returns zero.
- `rcut_tol`: A tolerance applied to the cut-off radius, can be positive or negative.

# Returns
- A smoothly varying value between 1 and 0, with `fcut(r, rcut) = 0` for `r > rcut`.
"""
function fcut(r, rcut)
    if r > rcut
        return 0.0
    elseif rcut ≠ 0
        return 1/2 * (cos(π*r/rcut) + 1)
    else
        return 1.0
    end
end

function fcut(r, rcut, rcut_tol)
    if rcut_tol > 0 && r > rcut
        return fcut(r - rcut, rcut_tol)
    elseif rcut_tol < 0 && (rcut - abs(rcut_tol) ≤ r ≤ rcut)
        return fcut(r-rcut+abs(rcut_tol), abs(rcut_tol))
    else
        return 1.
    end
end

"""
    get_rllm(overlaps, conf=get_empty_config(); load_rllm=get_load_rllm(conf), rllm_file=get_rllm_file(conf), interpolate_rllm=get_interpolate_rllm(conf))

Retrieves or computes the radial orbital integral look-up table (RLLM) for a given set of overlaps, based on configuration settings.

# Arguments
- `overlaps::Vector`: A list of overlap objects for which RLLM data is required.
- `conf::Config`: Configuration object controlling the behavior of RLLM retrieval or generation. Defaults to an empty configuration.
- `comm`: (Keyword argument) MPI communicator, defaults to `nothing`.
- `load_rllm::Bool`: (Keyword argument) If `true`, load the RLLM data from a file. The file location is provided by `rllm_file`. Defaults to the value from `conf`.
- `rllm_file::String`: (Keyword argument) Filename for loading or saving the RLLM data. Defaults to the value from `conf`.
- `interpolate_rllm::Bool`: (Keyword argument) If `true`, interpolate new RLLM data based on the overlaps and save it to a file. Defaults to the value from `conf`.
- `verbosity::Int`: (Keyword argument) Controls level of verbosity.

# Returns
- `rllm_dict::Dict{String, CubicSpline}`: A dictionary mapping overlap string representations to cubic spline interpolations of the radial integrals. If `load_rllm` is `true`, the data is read from the file. If `interpolate_rllm` is `true`, it is interpolated and saved.
"""
function get_rllm_from_file(overlaps::Vector{TBOverlap}, conf=get_empty_config(); comm = nothing, file = nothing, load_rllm=get_load_rllm(conf), rllm_file=get_rllm_file(conf),verbosity = get_verbosity(conf), rank = isnothing(comm) ? 0 : MPI.Comm_rank(comm))
    rllm_dict = Dict{String, CubicSpline{Float64}}()
    yes = true
    time = @elapsed if yes
        read_rllm(overlaps, comm, rllm_dict, filename=rllm_file, file = file)
    end
    # Called once per structure, so only reported for verbosity > 1
    if verbosity > 1 && rank == 0; println("     Read distance dependence in $time s."); end
    return rllm_dict
end

function get_rllm(overlaps, conf=get_empty_config();
                    comm=nothing,
                    load_rllm=get_load_rllm(conf), 
                    rllm_file=get_rllm_file(conf), 
                    interpolate_rllm=get_interpolate_rllm(conf), 
                    verbosity=get_verbosity(conf),
                    rank = 0,
                    nranks = 1)

    rllm_dict = Dict{String, CubicSpline{Float64}}()
    if verbosity > 0 && rank == 0; println("     Getting distance dependence..."); end
    time = @elapsed if load_rllm
        if verbosity > 1; println("     Reading distance dependence from file..."); end
        read_rllm(overlaps, comm, rllm_dict, filename=rllm_file)
    else
        i = 0
        rank_rllm_file = nranks > 1 ? get_rank_filename(rllm_file, rank) : rllm_file
        overlaps_str = [string(overlap, apply_oc=true) for overlap in overlaps]

        # Check the global rllm file
        if occursin(".h5", rllm_file) && isfile(rllm_file) && !interpolate_rllm
            i1 = length(rllm_dict)
            check_for_previous_interpolations!(rllm_dict, i, overlaps_str, comm; rllm_file=rllm_file, verbosity=verbosity, nranks=nranks)
            i2 = length(rllm_dict)
            i += (i2 - i1)
        end

        # Check the rank specific rllm file
        if occursin(".h5", rank_rllm_file) && isfile(rank_rllm_file)
            i1 = length(rllm_dict)
            check_for_previous_interpolations!(rllm_dict, i, overlaps_str; rllm_file=rank_rllm_file, verbosity=verbosity)
            i2 = length(rllm_dict)
            i += (i2 - i1)
        end
        
        if verbosity > 1; println("     Interpolating distance dependence..."); end
        time = @elapsed interpolate_overlaps!(rllm_dict, overlaps, conf, verbosity=verbosity)
        save_rllm(rllm_dict, comm, filename=rank_rllm_file, rank=rank, nranks=nranks)
    end
    if verbosity > 0 && rank == 0; println("     Finished in $time s."); end
    return rllm_dict
end

function check_for_previous_interpolations!(rllm_dict, i, overlaps, comm=nothing; rllm_file="rllm.h5", verbosity=1, nranks=1)
    if verbosity > 1; println("     Checking previous interpolations..."); end
    
    if nranks > 1 && !isnothing(comm)
        h5open(rllm_file, "r", comm) do file
            for overlap in overlaps
                if haskey(file, overlap) && !haskey(rllm_dict, overlap)
                    data = file[overlap]
                    rllm_dict[overlap] = CubicSpline(data[:, 1], data[:, 2])
                    i += 1
                    if verbosity > 1; println("       ($i / $(length(overlaps))) $overlap"); end
                end
            end
        end
    else
        h5open(rllm_file, "r") do file
            for overlap in overlaps
                if haskey(file, overlap) && !haskey(rllm_dict, overlap)
                    data = file[overlap]
                    rllm_dict[overlap] = CubicSpline(data[:, 1], data[:, 2])
                    i += 1
                    if verbosity > 1; println("       ($i / $(length(overlaps))) $overlap"); end
                end
            end
        end
    end
end

"""
    interpolate_overlaps!(rllm_dict, overlaps, conf; verbosity=1)

Interpolate the distance dependence of all `overlaps` that are not yet in `rllm_dict` (threaded) and add them to it.
The interpolations are computed in parallel and inserted afterwards, since `Dict` is not thread-safe.
"""
function interpolate_overlaps!(rllm_dict, overlaps, conf; verbosity=1)
    names = [string(overlap, apply_oc=true) for overlap in overlaps]
    todo = [n for n in unique(i -> names[i], eachindex(overlaps)) if !haskey(rllm_dict, names[n])]
    splines = tmap(n -> interpolate_overlap(overlaps[n], conf), todo)
    for (k, (n, spline)) in enumerate(zip(todo, splines))
        rllm_dict[names[n]] = spline
        if verbosity > 1; println("       ($k / $(length(todo))) $(names[n])"); end
    end
    return rllm_dict
end

"""
    interpolate_overlap(overlap, conf::Config)

Interpolates an overlap and stores the resulting cubic spline in the overlap's `rllm` field (deterministic, see
`interpolate_f`).

# Arguments
- `overlap`: An overlap object that contains information about the interaction type and orbital configuration.
- `conf::Config`: A configuration object that provides values for parameters such as `n` and `α` for each ion type involved in the overlap.

"""
function interpolate_overlap(overlap, conf::Config)
    itper = AdaptiveInterpolator(conf)
    ns = Int64[get_n(conf, number_to_element(overlap.ion_label.types[i])) for i in 1:2]
    αs = [l -> get_alpha(conf, number_to_element(overlap.ion_label.types[i]), l) for i in 1:2]
    f(r) = distance_dependence(overlap.type, overlap.orbconfig, r, ns, αs)
    xs, ys = interpolate_f(itper, f)
    return CubicSpline(xs, ys)
end

"""
    distance_dependence(ME::MatrixElement, orbconfig::OrbitalConfiguration, r, ns, αs)

Computes the distance-dependent interaction between two orbitals, based on their matrix element `ME` and orbital configuration `orbconfig`.

# Arguments
- `ME::MatrixElement`: The matrix element representing the interaction type.
- `orbconfig::OrbitalConfiguration`: The configuration of the orbitals involved in the interaction, which determines the orbital angular momenta.
- `r`: The distance between the two orbitals in the interaction.
- `ns`: A vector containing the quantum numbers `n` for the two orbitals.
- `αs`: A vector containing the exponential decay factors `α` for the two orbitals, or functions of the angular momentum `l` of the orbital that return `α` (orbital-specific `α`, see `get_alpha`).

# Returns
- The integral `I` of the overlap function between the two orbitals over the given distance `r`, modified by a sign factor if necessary.

The orbitals sit on the z axis and have the same `m`, so the integrand depends on the azimuth φ only through
cos(mφ)² or sin(mφ)², a trigonometric polynomial of degree 2|m|: the φ integral is done exactly with the trapezoidal
rule on 2|m| + 1 points, which leaves a 2D cubature in (ρ, z). The z range is split at the two atoms, where the
integrand has cusps (exponential radial functions), and the cubature stops at an absolute error of 1e-8 (relative
1e-6), well below the interpolation tolerance.
"""
function distance_dependence(ME, orbconfig, r, ns, αs)::Float64
    param = string(ME)
    m = mdict_inv[param[3]]
    l₁, l₂ = typeof(orbconfig) == MirrOrb ? (ldict_inv[param[2]], ldict_inv[param[1]]) : (ldict_inv[param[1]], ldict_inv[param[2]])
    α₁, α₂ = αs[1] isa Number ? αs[1] : αs[1](l₁), αs[2] isa Number ? αs[2] : αs[2](l₂)
    R₁ = ndict[ns[1]](α₁); R₂ = ndict[ns[2]](α₂)
    sign = l₁ > l₂ ? (-1)^(l₁+l₂) : 1
    Y₁, Y₂ = get_spherical.([l₁, l₂], m)
    f = Overlap(Y₁, R₁, zeros(3), Y₂, R₂, [0., 0., r])
    nφ = 2abs(m) + 1
    φs = (0:nφ-1) .* (2π / nφ)
    g(x) = x[1] * (2π / nφ) * sum(f([x[1] * cos(φ), x[1] * sin(φ), x[2]]) for φ in φs)   # x = (ρ, z)
    zs = r > 0 ? [-10.0, 0.0, r, r + 15] : [-10.0, 0.0, 15.0]
    I = sum(hcubature(g, [0.0, zs[k]], [15 + r/3, zs[k+1]], rtol=1e-6, atol=1e-8 / (length(zs) - 1), maxevals=1000000,
                      initdiv=5)[1] for k in 1:length(zs)-1)
    return sign*I
end

"""
    save_rllm(overlaps; filename="rllm.dat")

Saves overlap data, including the associated Rllm values, to a file.

# Arguments
- `rllm_dict`: A collection of overlap objects, where each overlap contains an `rllm` field with `xs` (x values) and `ys` (y values).
- `comm`: The MPI communicator.
- `filename::String`: The name of the file where the Rllm data will be saved. Defaults to `"rllm.dat"`.
"""
function save_rllm(rllm_dict, comm; filename="rllm.dat", rank=0, nranks=1)
    if occursin(".h5", filename)        
        h5open(filename, "cw") do file
            for (overlap, spline) in rllm_dict
                if !haskey(file, overlap)
                    file[overlap] = hcat(spline.xs, spline.ys)
                end
            end
        end
    else
        file = open(filename, "w")
        for (overlap, spline) in rllm_dict
            println(file, overlap)
            for x in spline.xs
                print(file, "  "*string(x))
            end
            print(file, "\n")
            for y in spline.ys
                print(file, "  "*string(y))
            end
            print(file, "\n")
        end
        close(file)
    end
end

"""
    rank_rllm_filename(rllm_file, rank)

Temporary file in which `rank` stores its part of the rllm data during `precalc_rllm`. It is always an HDF5 file,
also if `rllm_file` is a text file (`.dat`).
"""
rank_rllm_filename(rllm_file, rank) = get_rank_filename(splitext(rllm_file)[1] * ".h5", rank)

"""
    combine_local_rllm_files(filename, comm; rank=0, nranks=1)

Merges the temporary rllm files of all ranks (see `rank_rllm_filename`) into `filename` (HDF5 or text format, by
its extension) and deletes them. Entries already in `filename` are kept.
"""
function combine_local_rllm_files(filename, comm; rank=0, nranks=1)
    if rank == 0
        rllm_data = Dict{String, Matrix{Float64}}()
        for r in 0:nranks-1
            rank_filename = rank_rllm_filename(filename, r)
            isfile(rank_filename) || continue
            h5open(rank_filename, "r") do file
                for key in keys(file)
                    rllm_data[key] = read(file[key])
                end
            end
            rm(rank_filename)
        end
        isempty(rllm_data) || append_rllm(filename, rllm_data)
    end
    MPI.Barrier(comm)
end

"""
    append_rllm(filename, rllm_data)

Adds the rllm data `rllm_data` (overlap label => matrix with the columns x and y) to `filename` (HDF5 or text
format, by its extension), except for overlaps that are already in the file.
"""
function append_rllm(filename, rllm_data)
    if occursin(".h5", filename)
        h5open(filename, "cw") do file
            for (key, data) in rllm_data
                haskey(file, key) || (file[key] = data)
            end
        end
    else
        existing = isfile(filename) ? Set(line[1] for line in split_lines(open_and_read(filename))[1:3:end]) : Set{String}()
        open(filename, "a") do file
            for (key, data) in rllm_data
                key in existing && continue
                println(file, key)
                println(file, join("  " .* string.(data[:, 1])))
                println(file, join("  " .* string.(data[:, 2])))
            end
        end
    end
end

"""
    read_rllm(filename="rllm.dat") -> Dict{String, Tuple{Vector{Float64}, Vector{Float64}}}

Reads the `rllm.dat` file and returns a dictionary mapping overlap labels to tuples of vectors containing the `x` and `y` values.

# Arguments
- `filename::String`: The name of the file containing Rllm data. Defaults to `"rllm.dat"`.

# Returns
- A dictionary where each key is an overlap label, and each value a tuple of x/y value vectors.
"""
function read_rllm(
    overlaps::Vector{T},
    comm = nothing,
    rllm_dict=Dict{String, CubicSpline{Float64}}();
    filename="rllm.dat",
    file = nothing
) where {T}

    if occursin(".h5", filename) || !isnothing(file)
        if isnothing(file)
            file = h5open(filename, "r", comm)
            close_file = true
        else
            close_file = false
        end
        radial_file = haskey(file, "model/rllm") ? file["model/rllm"] : file
        for overlap in overlaps
            overlap_str = string(overlap, apply_oc=true)
            haskey(radial_file, overlap_str) ||
                error("Radial table $overlap_str missing in $(HDF5.filename(file))")

            data = read(radial_file[overlap_str])  # force full read

            rllm_dict[overlap_str] =
                CubicSpline(data[:, 1], data[:, 2])
        end
        if close_file
            close(file)
        end

        return rllm_dict
    else
        lines = open_and_read(filename)
        lines = split_lines(lines)

        for i in 1:3:length(lines)
            overlap = lines[i][1]
            xs = parse.(Float64, lines[i+1])
            ys = parse.(Float64, lines[i+2])
            rllm_dict[overlap] = CubicSpline(xs, ys)
        end

        return rllm_dict
    end
end

"""
    precalc_rllm(bases, conf=get_empty_config(); 
                 comm=nothing, 
                 rank=0, 
                 nranks=1,
                 rllm_file=get_rllm_file(conf),
                 verbosity=get_verbosity(conf))

Precomputes overlap distance dependence interpolation tables for a set of basis functions. 
Distributes the computation across MPI ranks and saves the results to a file.

# Arguments
- `bases`: Vector of `Basis` objects for which the overlaps are computed.
- `conf`: Configuration object containing simulation and ML parameters.
- `comm`: MPI communicator for distributed computation.
- `rank`: Integer rank of the current MPI process.
- `nranks`: Total number of MPI ranks participating in the computation.
- `rllm_file`: Filename to save the RLLM interpolation data.
- `verbosity`: Integer controlling output logging.
"""
function precalc_rllm(bases, conf=get_empty_config();
        comm=nothing, 
        rank=0, 
        nranks=1,
        rllm_file = get_rllm_file(conf),
        verbosity = get_verbosity(conf))

    unique_overlaps_local = get_unique_overlaps(bases)
    all_overlaps = MPI.gather(unique_overlaps_local, comm, root=0)
    if rank == 0
        all_overlaps_flattened = collect(Iterators.flatten(all_overlaps))
        unique_overlaps = unique(all_overlaps_flattened)
        noverlaps = length(unique_overlaps)
    else
        unique_overlaps = nothing
        noverlaps = 0
    end

    noverlaps = MPI.Bcast(noverlaps, 0, comm)
    unique_overlaps = MPI.bcast(unique_overlaps, 0, comm)
    MPI.Barrier(comm)

    # Split interpolation workload among ranks
    chunk = div(noverlaps + nranks - 1, nranks)   # ceiling division
    start = rank * chunk + 1; stop  = min((rank + 1) * chunk, noverlaps)
    local_unique_overlaps = unique_overlaps[start:stop]

    rank_rllm_file = nranks > 1 ? rank_rllm_filename(rllm_file, rank) : rllm_file
    rllm_dict = Dict{String, CubicSpline{Float64}}()
    interpolate_overlaps!(rllm_dict, local_unique_overlaps, conf, verbosity=rank == 0 ? verbosity : 0)
    save_rllm(rllm_dict, comm, filename=rank_rllm_file, rank=rank, nranks=nranks)
    MPI.Barrier(comm)
    combine_local_rllm_files(rllm_file, comm; rank, nranks)
    MPI.Barrier(comm)
    # On shared file systems, the combined file can become visible on the other nodes with a delay
    wait_for_file(rllm_file; timeout=30.0, poll=0.1)
end

"""
    wait_for_file(path; timeout=30.0, poll=0.1)

Wait until the file `path` exists (checked every `poll` seconds), at most `timeout` seconds; then throw an error.
"""
function wait_for_file(path; timeout=30.0, poll=0.1)
    t0 = time()
    while !isfile(path)
        time() - t0 > timeout && error("Timed out waiting for $path to become visible")
        sleep(poll)
    end
end
