using Documenter
using Hamster

# The pages of the input tags are generated from the tag definitions (CONFIG_TAGS)
tag_pages = ["conf/tags/" * f for f in Hamster.write_tag_docs(joinpath(@__DIR__, "src", "conf", "tags"))]

makedocs(
    sitename = "Hamster",
    modules = [Hamster],
    format = Documenter.HTML(;
    # Use clean URLs, unless built as a "local" build
    prettyurls=get(ENV, "CI", nothing) == "true",
    edit_link="master",
    size_threshold=nothing,  # do not fail build if large HTML outputs
    size_threshold_warn=nothing,
    search_size_threshold_warn=1000 * 2^10,  # the manual with tag pages and tutorials is larger than the default
    ),
    pages = [
        "Home" => "index.md",
        "Command-Line Interface" => "cli.md",
        "Config File" => [
            "conf/config.md",
            "Input Tags" => tag_pages
        ],
        "Calculation Types" => [
            "calc/standard.md",
            "calc/optim.md",
            "calc/hyperopt.md",
            "calc/gpu.md",
            "calc/dos.md",
            "calc/unfold.md",
            "calc/helper_functions.md"
        ],
        "Hamiltonian Models" => [
            "models/tb.md",
            "models/soc.md",
            "models/kernel.md",
            "models/envsk.md",
            "models/ewald.md"
        ],
        "Tutorials" => [
            "tutorials/overview.md",
            "tutorials/workflow.md",
            "tutorials/01_data.md",
            "tutorials/02_first_run.md",
            "tutorials/03_tb_fit.md",
            "tutorials/04_hyperopt.md",
            "tutorials/05_soc.md",
            "tutorials/06_ml.md",
            "tutorials/07_electrostatics.md",
            "tutorials/08_applications.md"
        ],
        "Library" => "library/library.md"
    ]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
deploydocs(
    repo = "github.com/TheoFEM-TUM/Hamster.jl"
)
