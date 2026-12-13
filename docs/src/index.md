# PhyloBenchmarks.jl

`PhyloBenchmarks.jl` provides **31 standardized empirical phylodynamic benchmark datasets** with machine-readable metadata, complete upstream provenance, SHA-256 checksums, and executable vignettes for the [`evorecipes`](https://github.com/evorecipes) ecosystem.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/evorecipes/PhyloBenchmarks.jl")
```

## Minimal Example

```julia
using PhyloBenchmarks

summarize_catalog()
ds = load_dataset("hiv1-uganda-fc-gp-subtype-d")
provenance("hiv1-uganda-fc-gp-subtype-d")
verify_checksums()
```

When [`Phylodynamics.jl`](https://github.com/evorecipes/Phylodynamics.jl) is also loaded, `load_phylo_tree`, `load_dated_tree`, and `load_mgp_tree` construct typed tree objects directly:

```julia
using PhyloBenchmarks, Phylodynamics

bdt = load_dated_tree("hiv1-uganda-fc-gp-subtype-d")
mgp = load_mgp_tree("ebola-sierra-leone-2014-dudas")
```
