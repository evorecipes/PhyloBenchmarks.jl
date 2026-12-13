using Test
using PhyloBenchmarks

@testset "PhyloBenchmarks.jl Catalog, Schema & Provenance Suite" begin
    @testset "1. Master Catalog & Filtering" begin
        all_ds = list_datasets()
        @test length(all_ds) == 31
        ids = dataset_ids()
        @test length(ids) == length(unique(ids)) == 31

        # Category and attribute filters
        zoon = list_datasets(category = "zoonotic_spillover")
        @test length(zoon) >= 8
        @test all(d -> d.category == "zoonotic_spillover", zoon)

        sub_trees = list_datasets(tree_type = "substitution")
        @test Set(d.id for d in sub_trees) == Set([
            "mers-cov-camel-human-dudas2018",
            "lassa-mastomys-human-andersen2015",
        ])

        seq_ds = list_datasets(has_sequences = true)
        @test length(seq_ds) == 4
        @test all(d -> startswith(d.id, "hiv1-uganda-"), seq_ds)

        multi = list_datasets(min_demes = 2)
        @test length(multi) >= 6
    end

    @testset "2. SHA-256 Integrity Verification" begin
        chk = verify_checksums()
        @test chk.ok
        @test chk.n_datasets == 31
        @test chk.n_files >= 150
        @test isempty(chk.failures)
    end

    @testset "3. Per-Dataset Schema, Tips, and Provenance Validation" begin
        for id in dataset_ids()
            ds = load_dataset(id)
            meta = ds.metadata
            prov = ds.provenance

            # Required metadata keys
            for k in ("id", "name", "pathogen", "category", "tree_type", "time_unit",
                      "n_tips", "n_demes", "demes", "deme_counts", "suggested_model", "files")
                @test haskey(meta, k)
            end
            @test meta["id"] == id
            @test !isempty(ds.newick)
            @test endswith(ds.newick, ";")
            @test length(ds.tips) == meta["n_tips"]
            @test length(meta["demes"]) == meta["n_demes"]

            # Verify deme counts match tips.csv exactly
            obs_counts = Dict{String,Int}()
            for t in ds.tips
                obs_counts[t.deme] = get(obs_counts, t.deme, 0) + 1
                @test isfinite(t.sample_time)
            end
            @test obs_counts == Dict(String(k) => Int(v) for (k, v) in meta["deme_counts"])

            # Required provenance keys
            for k in ("source_name", "source_url", "fetch_date", "citations", "dois",
                      "license", "processing_steps", "caveats")
                @test haskey(prov, k)
            end
            @test !isempty(prov["citations"])
            @test !isempty(prov["processing_steps"])
        end
    end

    @testset "4. Error Handling" begin
        @test_throws ArgumentError dataset_dir("nonexistent-pathogen")
        @test_throws ArgumentError load_dataset("nonexistent-pathogen")
    end
end
