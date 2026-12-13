using Documenter
using PhyloBenchmarks
using Printf

# Auto-generate docs/src/catalog.md from the live datasets/catalog.toml and provenance.toml
function generate_catalog_page(outpath::String)
    ds_list = list_datasets()
    open(outpath, "w") do io
        println(io, "# Benchmark Dataset Catalog")
        println(io)
        println(io, "This table is generated directly from `datasets/catalog.toml` and each dataset's `provenance.toml` during documentation builds ($(length(ds_list)) datasets total).")
        println(io)
        println(io, "| Dataset ID | Pathogen | Category | Tree Type | Tips | Demes | FASTA | Source |")
        println(io, "|---|---|---|---|---:|---:|:---:|---|")
        for d in ds_list
            prov = provenance(d.id)
            url = get(prov, "source_url", "")
            src_md = isempty(url) ? d.source : "[$(d.source)]($url)"
            @printf(io, "| `%s` | %s | `%s` | `%s` | %d | %d | %s | %s |\n",
                    d.id, d.pathogen, d.category, d.tree_type, d.n_tips, d.n_demes,
                    d.has_sequences ? "Yes" : "—", src_md)
        end
        println(io)
        println(io, "## Detailed Dataset Summaries")
        for d in ds_list
            meta = dataset_info(d.id)
            prov = provenance(d.id)
            println(io)
            println(io, "### `$(d.id)`")
            println(io, "- **Name:** $(meta["name"])")
            println(io, "- **Region:** $(get(meta, "region", "Global"))")
            println(io, "- **Structure:** $(meta["n_tips"]) tips, $(meta["n_demes"]) deme(s) (`$(join(meta["demes"], ", "))`), `tree_type = $(meta["tree_type"])`, `time_unit = $(meta["time_unit"])`")
            println(io, "- **Suggested model:** $(meta["suggested_model"])")
            println(io, "- **Primary citation:** $(prov["citations"][1])")
            println(io, "- **License:** $(prov["license"])")
            println(io, "- **Caveats:** $(prov["caveats"])")
        end
    end
end

generate_catalog_page(joinpath(@__DIR__, "src", "catalog.md"))

makedocs(
    sitename = "PhyloBenchmarks.jl",
    repo = Documenter.Remotes.GitHub("evorecipes", "PhyloBenchmarks.jl"),
    modules = [PhyloBenchmarks],
    authors = "Simon D. W. Frost",
    checkdocs = :exports,
    format = Documenter.HTML(
        canonical = "https://evorecipes.github.io/PhyloBenchmarks.jl/",
        prettyurls = true,
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Dataset Catalog" => "catalog.md",
        "Standardized Schema" => "schema.md",
        "Vignettes" => [
            "1. Catalog & Provenance" => "vignettes/01_catalog_and_provenance.md",
            "2. Acute Epidemics" => "vignettes/02_acute_epidemics.md",
            "3. Seasonal & Endemic" => "vignettes/03_seasonal_and_endemic.md",
            "4. Zoonotic Spillover" => "vignettes/04_zoonotic_spillover.md",
            "5. Ugandan HIV Source–Sink" => "vignettes/05_uganda_hiv_sink_source.md",
        ],
        "API Reference" => "api.md",
    ],
)
