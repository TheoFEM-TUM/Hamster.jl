summary_title(model_name, label) = "  $model_name Model Summary" * (isempty(label) ? "" : " ($label)")
range_string(a, b) = a == b ? string(a) : "$a - $b"

const SUMMARY_WIDTH = 80

function write_summary_line(io, key, value)
    prefix = rpad("      $key:", 34) * " "
    lines = wrap_text(string(value), SUMMARY_WIDTH - textwidth(prefix))
    isempty(lines) && (lines = [""])
    println(io, prefix, lines[1])
    foreach(line -> println(io, " "^textwidth(prefix), line), lines[2:end])
end

function write_table_row(io, cells, widths)
    padded = [i == 1 ? rpad(cell, width) : lpad(cell, width) for (i, (cell, width)) in enumerate(zip(cells, widths))]
    println(io, "    ", join(padded, " "))
end

function write_legend(io, text; indent=4)
    lines = wrap_text(text, SUMMARY_WIDTH - indent - 2)
    isempty(lines) && return nothing
    println(io, " "^indent, lines[1])
    foreach(line -> println(io, " "^(indent + 2), line), lines[2:end])
end

format_number(x, digits) = isnan(x) ? "-" : Printf.format(Printf.Format("%.$(digits)f"), x)

"""
    correction_statistics(Δε)

Summary statistics of the onsite corrections `Δε`.
"""
function correction_statistics(Δε::AbstractVector)
    isempty(Δε) && return (n=0, σ=NaN, min=NaN, p1=NaN, p99=NaN, max=NaN, tail=NaN, frac3σ=NaN)
    σ = std(Δε, corrected=false)
    return (n=length(Δε), σ=σ, min=minimum(Δε), p1=quantile(Δε, 0.01), p99=quantile(Δε, 0.99), max=maximum(Δε),
            tail=σ > 0 ? maximum(abs, Δε) / σ : 0.0, frac3σ=σ > 0 ? count(x -> abs(x) > 3σ, Δε) / length(Δε) : 0.0)
end

"""
    mean_uncertainty(σ_strc, nstrc, σ, nsites)

Uncertainty (in meV of Δε) of the subtracted species mean φ̄: the standard error σ_strc / √nstrc of the per-structure
means, or for a single structure the conservative estimate σ / √nsites from the site corrections.
"""
function mean_uncertainty(σ_strc, nstrc, σ, nsites)
    nstrc > 1 && return σ_strc / sqrt(nstrc)
    return nsites > 1 ? σ / sqrt(nsites) : NaN
end

"""
    within_system_spread(means, systems)

Spread (standard deviation, pooled over the systems) of the per-structure means `means` around the mean of their system
(`systems`: the system of each structure). Systems with a single structure have no spread of their own and are left
out; NaN if no system has more than one structure. With a single system, this is the standard deviation of `means`.
"""
function within_system_spread(means, systems)
    groups = [means[systems .== system] for system in unique(systems)]
    groups = filter(g -> length(g) > 1, groups)
    isempty(groups) && return NaN
    return sqrt(sum(sum(abs2, g .- mean(g)) for g in groups) / sum(length, groups))
end

# Above this uncertainty of φ̄ (meV), the Ewald summary warns that the onsite corrections depend on the structures
# of the run
const EWALD_MEAN_TOL = 10.0

"""
    write_model_summary(ewald::EwaldOnsites, comm, conf; kwargs...)

Append a summary of the Ewald onsite model to `hamster.out`.
"""
function write_model_summary(ewald::EwaldOnsites, comm, conf=get_empty_config();
        rank=0,
        label="",
        species=ewald.species,
        species_mean,
        structure_means,
        method=ewald_method(get_ewald_method(conf)),
        rcut=get_ewald_rcut(conf),
        alpha=ewald_alpha(method, rcut, get_ewald_alpha(conf)),
        alpha_auto=get_ewald_alpha(conf) == 0,
        epsilon_inf=1.0,
        grid_rebuilt=false,
        slab_axis=0,
        slab_scale=1.0,
        cluster=false,
        charge_compensation="global",
        compensation_species=UInt8[],
        centering="global",
        reference_source="",
        induced_dipoles="first_order",
        site_counts=nothing,
        filename="hamster.out")

    all_site_counts = isnothing(site_counts) ? nothing : MPI.gather(site_counts, comm, root=0)
    γ = couplings(ewald)
    local_Δε = [Float64[] for _ in ewald.coupling_labels]
    for n in eachindex(ewald.potentials), (ϕ, type) in zip(site_potentials(ewald, n), ewald.types_per_strc[n])
        for (c, (t, _)) in enumerate(ewald.coupling_labels)
            (t == type || t == 0) && push!(local_Δε[c], -1000 * γ[c] * ϕ)
        end
    end
    all_Δε = MPI.gather(local_Δε, comm, root=0)
    all_structure_means = MPI.gather(structure_means, comm, root=0)
    nstrc = MPI.Reduce(length(ewald.potentials), +, comm, root=0)
    (rank ≠ 0 || !isfile(filename)) && return nothing

    Δε = [reduce(vcat, (Δε_rank[c] for Δε_rank in all_Δε), init=Float64[]) for c in eachindex(ewald.coupling_labels)]
    open(filename, "a") do io
        println(io)
        write_separator(io)
        println(io, summary_title("Ewald", label))
        write_separator(io, char='-')
        write_ewald_settings(io, ewald, nstrc; species=species, species_mean=species_mean, method=method, rcut=rcut, alpha=alpha,
                             alpha_auto=alpha_auto, epsilon_inf=epsilon_inf, grid_rebuilt=grid_rebuilt, slab_axis=slab_axis, slab_scale=slab_scale, cluster=cluster,
                             charge_compensation=charge_compensation, compensation_species=compensation_species,
                             centering=centering, reference_source=reference_source, induced_dipoles=induced_dipoles,
                             site_counts=isnothing(all_site_counts) ? nothing : mergewith(+, all_site_counts...))
        println(io)
        write_ewald_corrections(io, ewald, Δε, reduce(vcat, all_structure_means), centering, fixed=!isempty(reference_source))
        write_separator(io)
    end
    return nothing
end

"""
    coupling_name((type, l))

Name of an Ewald coupling in the model summary: `all` (`coupling = global`), the element (`species`) or element and orbital
type, e.g. `Pb p` (`orbital`).
"""
coupling_name((type, l)) = type == 0 ? "all" : l < 0 ? number_to_element(type) : "$(number_to_element(type)) $("spdf"[l+1])"

"""
    write_ewald_settings(io, ewald, nstrc; kwargs...)

Settings part of the Ewald model summary: method, range, slab and cluster terms, couplings, polarizabilities, subtracted
species means and site charges (`site_counts`, summed over the ranks).
"""
function write_ewald_settings(io, ewald, nstrc; species, species_mean, method, rcut, alpha, alpha_auto, epsilon_inf=1.0,
                              grid_rebuilt, slab_axis, slab_scale, cluster, charge_compensation, compensation_species=UInt8[], centering,
                              reference_source="", induced_dipoles="first_order", site_counts)
    write_summary_line(io, "structures", nstrc)
    write_summary_line(io, "method, rcut", @sprintf("%s, %.2f Å", method, rcut))
    write_summary_line(io, "alpha", @sprintf("%.4f 1/Å", alpha) * (alpha_auto ? " ($(lowercase(method) ∈ ("wolf", "zahn") ? 3 : 4) / rcut)" : ""))
    epsilon_inf == 1 || write_summary_line(io, "long range (reciprocal part)", @sprintf("screened by ε∞ = %.4g (× %.4f)", epsilon_inf, 1 / epsilon_inf))
    grid_rebuilt && write_summary_line(io, "real-space neighbor grid", "rebuilt (Ewald rcut > TB rcut or grid_size)")
    slab_axis > 0 && write_summary_line(io, "slab (vacuum along a$slab_axis)",
                                        (lowercase(method) == "ewald" ? "dipole correction" : "plane-averaged long range added") *
                                        (slab_scale == 1 ? "" : @sprintf(" (× %.4g)", slab_scale)))
    cluster && write_summary_line(io, "isolated cluster", "dipole correction (vacuum boundary, cubic box)")
    (slab_axis > 0 || cluster || charge_compensation ≠ "global") && write_summary_line(io, "net charge compensated",
        Dict("global" => "uniformly over all atoms", "surface" => "on the outermost layers (no average field inside)",
             "local" => "on atoms with missing neighbors")[charge_compensation] *
        (isempty(compensation_species) ? "" : " of " * join(number_to_element.(compensation_species), ", ")))
    write_summary_line(io, "couplings γ" * (ewald.update ? " (fitted)" : ""),
                       join(["$(coupling_name(label)) $(@sprintf("%.4g", g))" for (label, g) in zip(ewald.coupling_labels, couplings(ewald))], ", "))
    isempty(ewald.pol_labels) || write_summary_line(io, "polarizabilities (Å³)" * (ewald.update_polarizability ? " (fitted)" : ""),
        join(["$(number_to_element(t)) $(@sprintf("%.4g", p))" for (t, p) in zip(ewald.pol_labels, polarizabilities(ewald))], ", ") *
        (induced_dipoles == "self_consistent" ? " (self-consistent induced dipoles)" : " (first-order induced dipoles)"))
    means = join(["$(number_to_element(e)) $(@sprintf("%.4f", m)) V" for (e, m) in zip(species, species_mean)], ", ")
    write_summary_line(io, "subtracted species mean φ̄",
                       centering == "structure" ? "per structure (mean over all: $means)" :
                       centering == "global" ? means :
                       isempty(reference_source) ? "$means (reference: over these structures, written to params.dat)" :
                                                   "$means (reference of $reference_source)")
    isnothing(site_counts) || write_summary_line(io, "site charges (sites)", join(["$site $q ($n)" for ((site, q), n) in sort(collect(site_counts))], ", "))
    return nothing
end

"""
    write_ewald_corrections(io, ewald, Δε, structure_means, centering; fixed=false)

Table of the onsite corrections `Δε` (meV, per coupling) of the Ewald model summary with their legend, and a warning if
the subtracted species means are uncertain by more than `EWALD_MEAN_TOL` meV. `structure_means` are the per-structure
species means `(species, mean, system)`. With several systems, the uncertainty δφ̄ is taken from the spread of the
structure means within their systems: the differences between the systems are systematic, a constant per species and
system that the onsite parameters absorb. Means read from a fit (`fixed`, `centering = reference`) have no uncertainty;
with `centering = reference` the table also lists the mean of Δε, which is not zero if the structures differ from the
training structures (e.g. in volume).
"""
function write_ewald_corrections(io, ewald, Δε, structure_means, centering; fixed=false)
    species_rows = any(label -> label[2] < 0, ewald.coupling_labels)
    println(io, "  Onsite corrections Δε = -γ (φ - φ̄) per " * (species_rows ? "species" : "species and orbital type") * " (meV)" *
                (isempty(ewald.pol_labels) ? ":" : ", φ including the induced dipoles:"))
    reference = centering == "reference"
    multi_system = length(unique(m[3] for m in structure_means)) > 1
    header = [species_rows ? "species" : "orbital", "sites"]
    reference && push!(header, "mean")
    append!(header, ["σ", "min", "p1", "p99", "max", "max/σ", ">3σ %", "σ_strc"])
    multi_system && push!(header, "σ_sys")
    push!(header, "δφ̄")
    widths = [7; 5; fill(6, length(header) - 2)]
    write_table_row(io, header, widths)
    γ = couplings(ewald)
    δφ̄ = map(enumerate(ewald.coupling_labels)) do (c, label)
        s = correction_statistics(Δε[c])
        selected = [m for m in structure_means if m[1] == label[1] || label[1] == 0]
        means = [m[2] for m in selected]; systems = [m[3] for m in selected]
        σ_strc = length(means) > 1 ? 1000 * abs(γ[c]) * std(means, corrected=false) : NaN
        σ_sys = 1000 * abs(γ[c]) * within_system_spread(means, systems)
        δ = centering == "structure" || fixed ? NaN :
            multi_system ? σ_sys / sqrt(length(means)) : mean_uncertainty(σ_strc, length(means), s.σ, s.n)
        row = [coupling_name(label), string(s.n)]
        reference && push!(row, format_number(isempty(Δε[c]) ? NaN : mean(Δε[c]), 1))
        append!(row, [format_number(s.σ, 1), format_number(s.min, 1), format_number(s.p1, 1), format_number(s.p99, 1),
                      format_number(s.max, 1), format_number(s.tail, 2), format_number(100 * s.frac3σ, 2),
                      format_number(σ_strc, 1)])
        multi_system && push!(row, format_number(σ_sys, 1))
        push!(row, fixed ? "fixed" : format_number(δ, 1))
        write_table_row(io, row, widths)
        δ
    end
    println(io)
    write_legend(io, centering == "structure" ? "φ̄: species mean of the site potentials of each structure (centering = structure)." :
                     centering == "global" ? "φ̄: species mean of the site potentials over all structures of this run." :
                     fixed ? "φ̄: reference species mean of the fit (centering = reference)." :
                             "φ̄: reference species mean over the structures of this fit (centering = reference).")
    write_legend(io, "sites: number of sites of the species in all structures.")
    reference && write_legend(io, "mean: mean of Δε, the shift of the onsite energies relative to the training " *
                                  "structures (e.g. by strain or temperature).")
    write_legend(io, "σ: standard deviation of Δε; min, max: smallest and largest Δε.")
    write_legend(io, "p1, p99: 1st and 99th percentiles, i.e. 1% of the sites have a Δε below p1 and 1% above p99.")
    write_legend(io, "max/σ: largest |Δε| relative to σ; large values indicate a heavy tail.")
    write_legend(io, ">3σ %: percentage of sites with |Δε| > 3σ (0.27% for a Gaussian distribution).")
    write_legend(io, "σ_strc: spread of the per-structure species means, i.e. the part of Δε that is lost if the " *
                     "model is built for a single structure" * (centering == "structure" ? " (removed here)." : "."))
    multi_system && write_legend(io, "σ_sys: spread of the per-structure species means within their system (systems with " *
                                     "one structure left out). The rest of σ_strc are differences between the systems: " *
                                     "a constant per species and system that the Ewald term keeps and the onsite " *
                                     "parameters absorb, not an uncertainty.")
    write_legend(io, "δφ̄: uncertainty of φ̄ in meV of Δε, " *
                     (multi_system ? "σ_sys / √(number of structures)" :
                                     "σ_strc / √(number of structures) (single structure: σ / √sites)") *
                     ". The onsite corrections shift by about δφ̄ if other structures are computed together" *
                     (centering == "structure" ? " (none with centering = structure)." :
                      fixed ? " (fixed: none, the means of the fit are used)." : "."))
    worst = maximum(x -> isnan(x) ? 0.0 : x, δφ̄, init=0.0)
    if worst > EWALD_MEAN_TOL
        warning = "The species means φ̄ subtracted from the Ewald potentials are uncertain by up to " *
                  "$(@sprintf("%.1f", worst)) meV (δφ̄), so the onsite corrections depend on the structures computed " *
                  "together. Compute more structures in one run (or larger cells)" *
                  (centering == "global" ? ", or fit with centering = reference in the Ewald block." : ".")
        println(io)
        write_legend(io, "Warning: " * warning)
        @warn warning _group=:hamster_out
    end
    return nothing
end

"""
    write_model_summary(model::TBModel, strcs, bases, comm, conf=get_empty_config(); kwargs...)

Append a summary of the TB model to `hamster.out`.
"""
function write_model_summary(model::TBModel, strcs, bases, comm, conf=get_empty_config(); rank=0, label="", filename="hamster.out",
        sepNN=get_sepNN(conf))
    natoms = isempty(strcs) ? [0] : [length(strc.ions) for strc in strcs]
    # sepNN: cutoff (range over the structures) and bonds with label 1 and 2 per ion pair
    nn_stats = Dict{String, NTuple{4, Float64}}()
    if sepNN
        for (strc, basis) in zip(strcs, bases), (pair, (cutoff, n1, n2)) in nn_label_statistics(strc, basis, conf)
            lo, hi, m1, m2 = get(nn_stats, pair, (Inf, -Inf, 0.0, 0.0))
            nn_stats[pair] = (min(lo, cutoff), max(hi, cutoff), m1 + n1, m2 + n2)
        end
    end
    all_nn_stats = MPI.gather(nn_stats, comm, root=0)
    norbs = isempty(bases) ? [0] : [length(basis) for basis in bases]
    nRs = isempty(strcs) ? [0] : [size(strc.Rs, 2) for strc in strcs]
    entries = sum((nnz(hvR) for h in model.hs for hvR in h), init=0)

    nstrc = MPI.Reduce(length(strcs), +, comm, root=0)
    natoms_min, natoms_max = MPI.Reduce(minimum(natoms), min, comm, root=0), MPI.Reduce(maximum(natoms), max, comm, root=0)
    norbs_min, norbs_max = MPI.Reduce(minimum(norbs), min, comm, root=0), MPI.Reduce(maximum(norbs), max, comm, root=0)
    norbs_total = MPI.Reduce(sum(norbs), +, comm, root=0)
    nRs_min, nRs_max = MPI.Reduce(minimum(nRs), min, comm, root=0), MPI.Reduce(maximum(nRs), max, comm, root=0)
    entries = MPI.Reduce(entries, +, comm, root=0)
    (rank ≠ 0 || !isfile(filename)) && return nothing

    shells = sort(unique(Int64(p.nnlabel) for p in model.param_labels))
    shell_counts = ["$(shell == 0 ? "onsite" : "NN$shell") $(count(p -> p.nnlabel == shell, model.param_labels))" for shell in shells]
    pairs = sort(unique(string(p.ion_label) for p in model.param_labels))
    pair_counts = ["$pair $(count(p -> string(p.ion_label) == pair, model.param_labels))" for pair in pairs]

    open(filename, "a") do io
        println(io)
        write_separator(io)
        println(io, summary_title("TB", label))
        write_separator(io, char='-')
        write_summary_line(io, "structures", nstrc)
        write_summary_line(io, "atoms per structure", range_string(natoms_min, natoms_max))
        write_summary_line(io, "orbitals per structure", range_string(norbs_min, norbs_max) * " (total $norbs_total)")
        write_summary_line(io, "R vectors per structure", range_string(nRs_min, nRs_max))
        write_summary_line(io, "parameters", length(model.param_labels))
        write_summary_line(io, "  per shell", join(shell_counts, ", "))
        write_summary_line(io, "  per ion pair", join(pair_counts, ", "))
        write_summary_line(io, "geometry tensor entries", @sprintf("%d (%.1f MB)", entries, entries * 16 / 1024^2))
        if sepNN
            merged = Dict{String, NTuple{4, Float64}}()
            for stats in all_nn_stats, (pair, (lo, hi, n1, n2)) in stats
                lo0, hi0, m1, m2 = get(merged, pair, (Inf, -Inf, 0.0, 0.0))
                merged[pair] = (min(lo0, lo), max(hi0, hi), m1 + n1, m2 + n2)
            end
            println(io)
            println(io, "  Nearest-neighbor labels (sepNN): bonds of all structures")
            widths = [10, 17, 12, 12]
            write_table_row(io, ["ion pair", "cutoff (Å)", "NN1 bonds", "NN2 bonds"], widths)
            for pair in sort(collect(keys(merged)))
                lo, hi, n1, n2 = merged[pair]
                cutoff = lo ≈ hi ? @sprintf("%.3f", lo) : @sprintf("%.3f - %.3f", lo, hi)
                write_table_row(io, [pair, cutoff, string(round(Int64, n1)), string(round(Int64, n2))], widths)
            end
            println(io)
            write_legend(io, "Bonds up to the cutoff (midpoint between the first two neighbor shells of the reference " *
                             "positions) use the NN1 parameters, longer bonds the NN2 parameters. In distorted structures " *
                             "(MD snapshots), the nearest-neighbor bonds should keep the NN1 label.")
        end
        write_separator(io)
    end
    return nothing
end

"""
    descriptor_groups(strc, basis)

Ion pair (e.g. `"Br+Pb"`) or onsite label (e.g. `"Pb onsite"`) of every matrix element of the ML descriptor.
"""
function descriptor_groups(strc, basis)
    ion_of_orbital = [iion for iion in eachindex(basis.orbitals) for _ in basis.orbitals[iion]]
    elements = number_to_element.(get_ion_types(strc.ions))
    R0 = findR0(strc.Rs)
    return (i, j, R) -> begin
        a, b = ion_of_orbital[i], ion_of_orbital[j]
        a == b && R == R0 ? "$(elements[a]) onsite" : join(sort([elements[a], elements[b]]), "+")
    end
end

"""
    max_similarities(descriptors, data_points, σ)

Similarity of every descriptor to its most similar data point, `max_k exp(-|x - d_k|² / 2σ²)`.
"""
function max_similarities(descriptors, data_points, σ)
    isempty(data_points) && return zeros(length(descriptors))
    return tmap(descriptors) do x
        d2 = minimum(d -> sum(abs2, x - d), data_points)
        exp(-d2 / (2σ^2))
    end
end

const NBINS_COVERAGE = 1000

function histogram_quantile(counts, q)
    target = q * sum(counts)
    cumulative = 0
    for (b, c) in enumerate(counts)
        cumulative += c
        cumulative ≥ target && c > 0 && return b / length(counts)
    end
    return 1.0
end

"""
    write_model_summary(kernel::HamiltonianKernel, strcs, bases, comm, conf; kwargs...)

Append a summary of the ML model to `hamster.out`.
"""
function write_model_summary(kernel::HamiltonianKernel, strcs, bases, comm, conf=get_empty_config();
        rank=0, label="", sim_tol=get_ml_sim_tol(conf), filename="hamster.out")

    histograms = Dict{String, Vector{Int64}}()
    minima = Dict{String, Float64}()
    for n in eachindex(strcs)
        group = descriptor_groups(strcs[n], bases[n])
        for R in eachindex(kernel.structure_descriptors[n])
            is, js, xs = findnz(kernel.structure_descriptors[n][R])
            sims = max_similarities(xs, kernel.data_points, kernel.sim_params)
            for (i, j, s) in zip(is, js, sims)
                g = group(i, j, R)
                histogram = get!(() -> zeros(Int64, NBINS_COVERAGE), histograms, g)
                histogram[clamp(ceil(Int64, s * NBINS_COVERAGE), 1, NBINS_COVERAGE)] += 1
                minima[g] = min(get(minima, g, 1.0), s)
            end
        end
    end

    all_histograms = MPI.gather(histograms, comm, root=0)
    all_minima = MPI.gather(minima, comm, root=0)
    (rank ≠ 0 || !isfile(filename)) && return nothing

    histograms = mergewith(+, all_histograms...)
    minima = mergewith(min, all_minima...)
    groups = sort(collect(keys(histograms)), by=g -> (!endswith(g, "onsite"), g))
    total = sum(sum, values(histograms), init=0)

    open(filename, "a") do io
        println(io)
        write_separator(io)
        println(io, summary_title("ML", label))
        write_separator(io, char='-')
        write_summary_line(io, "descriptor vectors", total)
        println(io)
        println(io, "  Coverage: similarity of every descriptor to its most similar data point")
        widths = [12, 11, 6, 6, 6, 6, 7, 7]
        write_table_row(io, ["group", "descriptors", "min", "p1", "p5", "median", "<tol %", "<0.5 %"], widths)
        for g in groups
            h = histograms[g]
            below_tol = sum(h[1:clamp(floor(Int64, sim_tol * NBINS_COVERAGE), 0, NBINS_COVERAGE)], init=0)
            below_half = sum(h[1:NBINS_COVERAGE ÷ 2])
            write_table_row(io, [g, string(sum(h)), @sprintf("%.3f", minima[g]), @sprintf("%.3f", histogram_quantile(h, 0.01)),
                                 @sprintf("%.3f", histogram_quantile(h, 0.05)), @sprintf("%.3f", histogram_quantile(h, 0.5)),
                                 @sprintf("%.2f", 100 * below_tol / sum(h)), @sprintf("%.2f", 100 * below_half / sum(h))], widths)
        end
        println(io)
        write_legend(io, "Similarity exp(-|x - d|² / 2σ²) with σ = sim_params: 1 for a descriptor x equal to a data " *
                         "point d, close to 0 far from all data points.")
        write_legend(io, "group: ion pair of the matrix elements, or onsite terms of an element.")
        write_legend(io, "descriptors: number of descriptor vectors (matrix elements) of the group.")
        write_legend(io, "min: smallest similarity; p1, p5, median: 1st, 5th and 50th percentiles, i.e. 1%, 5% and " *
                         "50% of the descriptors have a smaller similarity (resolution 0.001).")
        write_legend(io, "<tol %: percentage of descriptors with a similarity below sim_tol; <0.5 %: below 0.5.")
        write_legend(io, "Descriptors with a small similarity to all data points are outside the training data; " *
                         "there, the ML correction is close to zero and the model falls back to TB.")
        write_separator(io)
    end
    return nothing
end
