using Test
using PhyloBenchmarks

@testset "PhyloBenchmarks.jl Catalog, Schema & Provenance Suite" begin
    @testset "1. Master Catalog & Filtering" begin
        all_ds = list_datasets()
        @test length(all_ds) == 34
        ids = dataset_ids()
        @test length(ids) == length(unique(ids)) == 34

        # Category and attribute filters
        zoon = list_datasets(category = "zoonotic_spillover")
        @test length(zoon) >= 9
        @test all(d -> d.category == "zoonotic_spillover", zoon)

        sub_trees = list_datasets(tree_type = "substitution")
        @test Set(d.id for d in sub_trees) == Set([
            "mers-cov-camel-human-dudas2018",
            "lassa-mastomys-human-andersen2015",
        ])

        seq_ds = list_datasets(has_sequences = true)
        @test length(seq_ds) == 13
        for expected_id in (
            "ebola-makona-100-dudas2017",
            "influenza-h3n2-ny-4seg-holmes2005",
            "lassa-mastomys-human-andersen2015",
            "lassa-sle-paired-ls-andersen2015",
            "mers-cov-camel-human-dudas2018",
            "nextstrain-rubella",
            "nextstrain-zika",
            "nextstrain-dengue",
            "nextstrain-mumps",
            "hiv1-uganda-fc-gp-subtype-d",
        )
            @test any(d -> d.id == expected_id, seq_ds)
        end

        multi = list_datasets(min_demes = 2)
        @test length(multi) >= 7
    end

    @testset "2. SHA-256 Integrity Verification" begin
        chk = verify_checksums()
        @test chk.ok
        @test chk.n_datasets == 34
        @test chk.n_files >= 160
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

            # Verify aligned FASTA integrity & exact 1-to-1 tip correspondence whenever sequences.fasta is bundled
            if get(meta, "has_sequences", false)
                @test ds.sequences_path !== nothing && isfile(ds.sequences_path)
                fasta_ids = String[]
                seq_lens = Int[]
                cur_len = 0
                for line in eachline(ds.sequences_path)
                    s = strip(line)
                    isempty(s) && continue
                    if startswith(s, ">")
                        !isempty(fasta_ids) && push!(seq_lens, cur_len)
                        push!(fasta_ids, strip(s[2:end]))
                        cur_len = 0
                    else
                        cur_len += length(s)
                    end
                end
                !isempty(fasta_ids) && push!(seq_lens, cur_len)
                @test length(fasta_ids) == meta["n_tips"]
                @test Set(fasta_ids) == Set(t.tip_id for t in ds.tips)
                @test length(unique(seq_lens)) == 1 && first(seq_lens) > 0
                if haskey(meta, "sequence_length_nt")
                    @test first(seq_lens) == meta["sequence_length_nt"]
                end
            end
        end
    end

    @testset "4. Error Handling" begin
        @test_throws ArgumentError dataset_dir("nonexistent-pathogen")
        @test_throws ArgumentError load_dataset("nonexistent-pathogen")
    end
end
