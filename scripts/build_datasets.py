#!/usr/bin/env python3
"""
build_datasets.py
Standardize all 30 curated empirical phylodynamic benchmark datasets into
PhyloBenchmarks.jl/datasets/<id>/ with:
  - dataset.toml      (standardized biological, temporal & model metadata)
  - provenance.toml   (exact source URLs, accessions, citations, DOIs, licenses, caveats)
  - tree.nwk          (clean Newick phylogeny: time-scaled or substitution-length)
  - tree_mgp.nwk      (optional PhyloPOMP-annotated tree when available)
  - tips.csv          (tip_id, sample_time, sample_year, deme, ...)
  - sequences.fasta   (optional aligned sequences for open GenBank datasets)
  - CHECKSUMS.sha256  (SHA-256 checksums of all data & metadata files)
Plus master index:
  - datasets/catalog.toml
"""

import csv
import hashlib
import json
import math
import os
import re
import shutil
from datetime import date
from pathlib import Path

WORKSPACE = Path("/Users/lshsf3/Projects/phylodynamics")
NS_ROOT = WORKSPACE / "nextstrain_benchmarks"
BBOSA_ROOT = WORKSPACE / "bbosa_hiv_uganda"
STOCH_ROOT = WORKSPACE / "stochastic_pf"
ZOO_ROOT = WORKSPACE / "zoonosis"
OUT_ROOT = WORKSPACE / "PhyloBenchmarks.jl" / "datasets"


# ---------------------------------------------------------------------------
# Minimal TOML serializer (zero external dependencies)
# ---------------------------------------------------------------------------

def toml_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "")
        .replace("\t", "\\t")
    )


def toml_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return '"NaN"'
        return f"{v:.6g}"
    if isinstance(v, str):
        return f'"{toml_escape(v)}"'
    if isinstance(v, list):
        return "[" + ", ".join(toml_val(x) for x in v) + "]"
    if isinstance(v, dict):
        items = ", ".join(f"{k} = {toml_val(val)}" for k, val in v.items())
        return "{ " + items + " }"
    raise TypeError(f"Unsupported TOML value type: {type(v)}")


def write_toml(path: Path, data: dict) -> None:
    lines = []
    # Top-level scalars/lists first, then nested tables
    tables = []
    for k, v in data.items():
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            lines.append(f"{k} = {toml_val(v)}")
    for k, sub in tables:
        lines.append("")
        lines.append(f"[{k}]")
        for sk, sv in sub.items():
            lines.append(f"{sk} = {toml_val(sv)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Minimal Newick parser to extract exact tip names, root-to-tip distances,
# and optional PhyloPOMP deme annotations in lockstep
# ---------------------------------------------------------------------------

def parse_newick_tips(nwk: str):
    """Return ordered list of (label, root_to_tip_dist, comment_str)."""
    s = nwk.strip()
    if s.endswith(";"):
        s = s[:-1]
    i = 0
    n = len(s)
    tips = []

    def skip_ws():
        nonlocal i
        while i < n and s[i].isspace():
            i += 1

    def parse_label_and_comment():
        nonlocal i
        skip_ws()
        lbl = []
        cmt = []
        while i < n and s[i] not in ",():;":
            if s[i] == "[":
                j = s.find("]", i + 1)
                if j == -1:
                    break
                cmt.append(s[i + 1 : j])
                i = j + 1
            else:
                lbl.append(s[i])
                i += 1
        bl = 0.0
        skip_ws()
        if i < n and s[i] == ":":
            i += 1
            skip_ws()
            num = []
            while i < n and s[i] not in ",();[":
                num.append(s[i])
                i += 1
            if i < n and s[i] == "[":
                j = s.find("]", i + 1)
                if j != -1:
                    cmt.append(s[i + 1 : j])
                    i = j + 1
            if num:
                bl = float("".join(num))
        return "".join(lbl).strip(), bl, " ".join(cmt).strip()

    def parse_node():
        nonlocal i
        skip_ws()
        children = []
        if i < n and s[i] == "(":
            i += 1
            while True:
                children.append(parse_node())
                skip_ws()
                if i < n and s[i] == ",":
                    i += 1
                    continue
                if i < n and s[i] == ")":
                    i += 1
                    break
                break
        lbl, bl, cmt = parse_label_and_comment()
        return (lbl, bl, cmt, children)

    root = parse_node()

    def walk(node, depth):
        lbl, bl, cmt, children = node
        d = depth + bl
        if not children:
            tips.append((lbl, d, cmt))
        else:
            for ch in children:
                walk(ch, d)

    # Do not count root stem length into root-to-tip distance
    for ch in root[3]:
        walk(ch, 0.0)
    if not root[3]:
        tips.append((root[0], 0.0, root[2]))
    return tips


def extract_deme_from_comment(cmt: str) -> str:
    m = re.search(r"deme=([^\s\]]+)", cmt)
    return m.group(1) if m else "I"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(ds_dir: Path) -> None:
    entries = []
    for p in sorted(ds_dir.iterdir()):
        if p.is_file() and p.name != "CHECKSUMS.sha256":
            entries.append(f"{sha256_file(p)}  {p.name}")
    (ds_dir / "CHECKSUMS.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Nextstrain pathogen categories & suggested models
# ---------------------------------------------------------------------------

NS_META = {
    "ebola": ("acute_epidemic", "SEIR / Exponential-to-Logistic", "Ebola virus (Zaire ebolavirus)", "West Africa (2013-2016)"),
    "ncov": ("acute_epidemic", "SEIR / Skyline SIR", "SARS-CoV-2", "Global (6-month focal clade)"),
    "mpox": ("acute_epidemic", "SEIR / SIR (heavy-tailed contact)", "Mpox virus (lineage B.1)", "Global (2022-2026)"),
    "zika": ("vector_borne", "Vector-Host / SEIR", "Zika virus", "Americas"),
    "chikv": ("vector_borne", "Vector-Host / SEIR", "Chikungunya virus", "South America"),
    "dengue": ("vector_borne", "Seasonal / Multi-strain SIR", "Dengue virus serotype 2", "Global"),
    "oropouche": ("vector_borne", "Vector-Host / Seasonal SIR", "Oropouche virus (M segment)", "South America"),
    "yellow_fever": ("vector_borne", "Sylvatic-Urban 2-Deme / SIR", "Yellow fever virus", "Americas & Africa"),
    "wnv": ("zoonotic_spillover", "2-Deme Reservoir-Spillover (Avian/Mosquito -> Human)", "West Nile virus", "North America"),
    "avian_flu": ("zoonotic_spillover", "Multi-Host Spillover (Avian -> Cattle -> Human)", "Avian Influenza A/H5N1", "United States (2024-2026)"),
    "lassa": ("zoonotic_spillover", "2-Deme Rodent-Human Spillover", "Lassa virus (S segment)", "West Africa"),
    "rabies": ("zoonotic_spillover", "2-Deme Reservoir-Spillover", "Rabies lyssavirus", "Global"),
    "nipah": ("zoonotic_spillover", "2-Deme Bat-Human Spillover", "Nipah virus", "South & Southeast Asia"),
    "hantavirus": ("zoonotic_spillover", "2-Deme Rodent-Human Spillover", "Andes hantavirus (S segment)", "South America"),
    "seasonal_flu": ("seasonal_endemic", "Seasonal SIRS (Sinusoidal beta)", "Seasonal Influenza A/H3N2", "Global (3-year)"),
    "rsv": ("seasonal_endemic", "Seasonal SIRS (Sinusoidal beta)", "Respiratory Syncytial Virus A", "Global (3-year)"),
    "seasonal_cov": ("seasonal_endemic", "Seasonal SIRS (Sinusoidal beta)", "Human Coronavirus OC43", "Global"),
    "hmpv": ("seasonal_endemic", "Seasonal SIRS (Sinusoidal beta)", "Human Metapneumovirus A", "Global"),
    "enterovirus": ("seasonal_endemic", "Biennial Seasonal SIRS", "Enterovirus D68", "Global"),
    "norovirus": ("seasonal_endemic", "Seasonal SIRS / Antigenic Shift", "Norovirus GII.4", "Global"),
    "measles": ("vaccine_preventable", "Episodic SEIR / SIR", "Measles morbillivirus", "North America"),
    "mumps": ("vaccine_preventable", "Episodic SEIR / SIR", "Mumps orthorubulavirus", "North America"),
    "rubella": ("vaccine_preventable", "Endemic / Episodic SEIR", "Rubella virus", "Global"),
    "tb": ("chronic_endemic", "Slow SEIR / Exposed-Latent Coalescent", "Mycobacterium tuberculosis", "Global (lineage focal clade)"),
}


def build_nextstrain(catalog_entries: list) -> None:
    cat_list = json.load((NS_ROOT / "data" / "catalog_summary.json").open())
    cat_by_slug = {c["slug"]: c for c in cat_list}
    fm_list = json.load((NS_ROOT / "data" / "focal_manifest.json").open())

    for fm in sorted(fm_list, key=lambda x: x["slug"]):
        slug = fm["slug"]
        cat = cat_by_slug[slug]
        ds_id = f"nextstrain-{slug.replace('_', '-')}"
        ds_dir = OUT_ROOT / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)

        dated_src = NS_ROOT / "data" / "trees" / f"{slug}_dated.nwk"
        mgp_src = NS_ROOT / "data" / "trees" / f"{slug}_mgp.nwk"
        shutil.copy2(dated_src, ds_dir / "tree.nwk")
        shutil.copy2(mgp_src, ds_dir / "tree_mgp.nwk")

        dated_tips = parse_newick_tips(dated_src.read_text())
        mgp_tips = parse_newick_tips(mgp_src.read_text())
        assert len(dated_tips) == len(mgp_tips), f"Tip count mismatch on {slug}"

        tunit = fm["time_unit"]
        scale_yr = 365.25 if tunit == "days" else 1.0
        root_year = float(fm["root_year"])
        root_t = float(fm["root_t"])

        demes_seen = {}
        with (ds_dir / "tips.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tip_id", "sample_time", "sample_year", "deme"])
            for (lbl, d_root, _), (_, _, cmt) in zip(dated_tips, mgp_tips):
                dm = extract_deme_from_comment(cmt)
                demes_seen[dm] = demes_seen.get(dm, 0) + 1
                s_time = root_t + d_root
                s_year = root_year + d_root / scale_yr
                w.writerow([lbl, f"{s_time:.6f}", f"{s_year:.6f}", dm])

        category, suggested_model, pathogen, region = NS_META[slug]
        prefix = cat["prefix"]
        ns_url = f"https://nextstrain.org/{prefix}"
        api_url = f"https://nextstrain.org/charon/getDataset?prefix={prefix}"
        demes_sorted = sorted(demes_seen.keys())

        ds_meta = {
            "id": ds_id,
            "name": cat["label"],
            "pathogen": pathogen,
            "category": category,
            "region": region,
            "tree_type": "dated",
            "time_unit": tunit,
            "n_tips": len(dated_tips),
            "n_demes": len(demes_sorted),
            "demes": demes_sorted,
            "deme_counts": demes_seen,
            "host_mode": fm["host_mode"],
            "root_year": round(root_year, 4),
            "max_tip_year": round(float(fm["max_tip_year"]), 4),
            "span_years": round(float(fm["span_years"]), 4),
            "t0_year": round(float(fm["t0_year"]), 4),
            "root_t": round(root_t, 4),
            "tf": round(float(fm["tf"]), 4),
            "has_sequences": False,
            "has_mgp_tree": True,
            "suggested_model": suggested_model,
            "notes": fm.get("notes", ""),
            "files": {
                "tree": "tree.nwk",
                "tree_mgp": "tree_mgp.nwk",
                "tips": "tips.csv",
            },
        }
        write_toml(ds_dir / "dataset.toml", ds_meta)

        prov = {
            "source_name": "Nextstrain",
            "source_title": cat.get("title", cat["label"]),
            "source_url": ns_url,
            "api_url": api_url,
            "nextstrain_prefix": prefix,
            "focal_node": fm["focal_node"],
            "upstream_updated": cat.get("updated", ""),
            "fetch_date": "2026-12-12",
            "clock_dated_locally": bool(fm.get("is_dated_by_clock", False)),
            "citations": [
                "Hadfield J, Megill C, Bell SM, et al. (2018). Nextstrain: real-time tracking of pathogen evolution. Bioinformatics 34(23):4121-4123."
            ],
            "dois": ["10.1093/bioinformatics/bty407"],
            "license": "Open-access Nextstrain public Auspice build (CC-BY-4.0 / public domain sequences; see upstream Nextstrain page for individual sequence contributor attributions)",
            "processing_steps": [
                f"Downloaded public Nextstrain Auspice JSON from {api_url}.",
                f"Extracted focal clade rooted at {fm['focal_node']} ({len(dated_tips)} tips) with strictly positive binary branch lengths in {tunit}.",
                "Clock-dated via Phylodynamics.treedater_date where upstream build lacked calendar node times."
                if fm.get("is_dated_by_clock", False)
                else "Retained upstream TreeTime calendar dating from Nextstrain Auspice build.",
                "Exported standardized tree.nwk, PhyloPOMP-annotated tree_mgp.nwk, and tips.csv.",
            ],
            "caveats": (
                "Downsampled/focal clade extracted for rapid phylodynamic benchmarking; full Nextstrain build had "
                f"{cat['n_tips']} tips."
                if cat["n_tips"] > 0
                else "Upstream divergence-only Auspice build was clock-dated using tip collection dates prior to focal extraction."
            ),
        }
        write_toml(ds_dir / "provenance.toml", prov)
        write_checksums(ds_dir)

        catalog_entries.append({
            "id": ds_id,
            "name": cat["label"],
            "pathogen": pathogen,
            "category": category,
            "tree_type": "dated",
            "time_unit": tunit,
            "n_tips": len(dated_tips),
            "n_demes": len(demes_sorted),
            "has_sequences": False,
            "source": "Nextstrain",
        })


def build_dudas_ebola(catalog_entries: list) -> None:
    # Sierra Leone 268-tip BEAST MCC tree used in Paper 3 empirical validation
    ds_id = "ebola-sierra-leone-2014-dudas"
    ds_dir = OUT_ROOT / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    mgp_src = STOCH_ROOT / "data" / "ebov_beast_sl268_mgp.nwk"
    mgp_text = mgp_src.read_text().strip()
    shutil.copy2(mgp_src, ds_dir / "tree_mgp.nwk")

    # Also write clean standard Newick with synthetic tip IDs (EBOV_SL_001..268) matching MGP leaf order
    tips = parse_newick_tips(mgp_text)
    counter = [0]

    def replace_sample(m):
        counter[0] += 1
        return f"EBOV_SL_{counter[0]:03d}"

    clean_nwk = re.sub(r"\[&&PhyloPOMP type=sample[^\]]*\]", replace_sample, mgp_text)
    clean_nwk = re.sub(r"\[&&PhyloPOMP[^\]]*\]", "", clean_nwk)
    (ds_dir / "tree.nwk").write_text(clean_nwk + "\n", encoding="utf-8")

    clean_tips = parse_newick_tips(clean_nwk)
    max_d = max(d for _, d, _ in clean_tips)
    max_yr = 2015.30  # approx end of SL focal wave in Dudas et al. 2017
    root_yr = max_yr - max_d / 365.25

    with (ds_dir / "tips.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tip_id", "sample_time", "sample_year", "deme"])
        for lbl, d, _ in clean_tips:
            w.writerow([lbl, f"{d:.6f}", f"{root_yr + d / 365.25:.6f}", "I"])

    write_toml(ds_dir / "dataset.toml", {
        "id": ds_id,
        "name": "Ebola virus Sierra Leone 2014-2015 (Dudas et al. 2017 BEAST MCC)",
        "pathogen": "Ebola virus (Zaire ebolavirus, Makona)",
        "category": "acute_epidemic",
        "region": "Sierra Leone (West Africa)",
        "tree_type": "dated",
        "time_unit": "days",
        "n_tips": len(clean_tips),
        "n_demes": 1,
        "demes": ["I"],
        "deme_counts": {"I": len(clean_tips)},
        "host_mode": "single",
        "root_year": round(root_yr, 4),
        "max_tip_year": round(max_yr, 4),
        "span_years": round(max_d / 365.25, 4),
        "t0_year": round(root_yr, 4),
        "root_t": 0.0,
        "tf": round(max_d, 4),
        "has_sequences": False,
        "has_mgp_tree": True,
        "suggested_model": "SEIR / Skyline SEIR (piecewise beta)",
        "notes": "268-tip Sierra Leone subtree extracted from the 1,610-genome BEAST MCC phylogeny of Dudas et al. (2017).",
        "files": {"tree": "tree.nwk", "tree_mgp": "tree_mgp.nwk", "tips": "tips.csv"},
    })
    write_toml(ds_dir / "provenance.toml", {
        "source_name": "Dudas et al. (2017) ebov/space-time GitHub archive",
        "source_title": "Virus genomes reveal factors that spread and sustained the Ebola epidemic",
        "source_url": "https://github.com/ebov/space-time",
        "upstream_updated": "2017-04-12",
        "fetch_date": "2026-12-10",
        "clock_dated_locally": False,
        "citations": [
            "Dudas G, Carvalho LM, Bedford T, et al. (2017). Virus genomes reveal factors that spread and sustained the Ebola epidemic. Nature 544:309-315."
        ],
        "dois": ["10.1038/nature22040"],
        "license": "CC-BY-4.0 (ebov/space-time repository)",
        "processing_steps": [
            "Obtained Makona_1610_cds_ig.MCC.tree from https://github.com/ebov/space-time.",
            "Extracted the 268-tip Sierra Leone transmission clade and converted branch lengths to days.",
            "Exported both PhyloPOMP-annotated tree_mgp.nwk and standard Newick tree.nwk with tips.csv.",
        ],
        "caveats": "Subtree tip labels were anonymized to sequential IDs (EBOV_SL_001..268) during MGP extraction; full 1,610-tip MCC tree is archived at https://github.com/ebov/space-time.",
    })
    write_checksums(ds_dir)
    catalog_entries.append({
        "id": ds_id,
        "name": "Ebola Sierra Leone 2014-2015 (Dudas MCC)",
        "pathogen": "Ebola virus (Zaire ebolavirus, Makona)",
        "category": "acute_epidemic",
        "tree_type": "dated",
        "time_unit": "days",
        "n_tips": len(clean_tips),
        "n_demes": 1,
        "has_sequences": False,
        "source": "Dudas et al. 2017",
    })


def build_bbosa_hiv(catalog_entries: list) -> None:
    specs = [
        (
            "hiv1-uganda-fc-gp-subtype-a1",
            "Ugandan HIV-1 Subtype A1: Lake Victoria Fishing Communities vs. Rakai General Population",
            BBOSA_ROOT / "results" / "verified_fc_gp_A1_dated.nwk",
            BBOSA_ROOT / "data" / "verified_fc_gp_A1.fasta",
            BBOSA_ROOT / "data" / "verified_fc_gp_A1_meta.csv",
            "Verified-label Lake Victoria Fishing Communities (JX498971-JX499018, Bbosa et al. 2019) paired with dated Rakai General Population HIV-1 pol sequences (KX944*).",
            "JX498971-JX499018 (FC); KX944* (Rakai GP)",
        ),
        (
            "hiv1-uganda-fc-gp-subtype-d",
            "Ugandan HIV-1 Subtype D: Lake Victoria Fishing Communities vs. Rakai General Population",
            BBOSA_ROOT / "results" / "verified_fc_gp_D_dated.nwk",
            BBOSA_ROOT / "data" / "verified_fc_gp_D.fasta",
            BBOSA_ROOT / "data" / "verified_fc_gp_D_meta.csv",
            "Verified-label Lake Victoria Fishing Communities (JX498971-JX499018, Bbosa et al. 2019) paired with dated Rakai General Population HIV-1 pol sequences (KX944*).",
            "JX498971-JX499018 (FC); KX944* (Rakai GP)",
        ),
        (
            "hiv1-uganda-bbosa2019-subtype-a1",
            "Ugandan HIV-1 Subtype A1 Full Cohort (Bbosa et al. 2019, 295 pol sequences)",
            BBOSA_ROOT / "results" / "bbosa_full_A1_dated.nwk",
            BBOSA_ROOT / "data" / "bbosa_full_A1.fasta",
            BBOSA_ROOT / "data" / "bbosa_full_A1_meta.csv",
            "All pure Subtype A1 HIV-1 pol sequences from Bbosa et al. (2019). Per original participant confidentiality policy, FC/GP cohort labels are only retained on JX4989* records while MG434786-MG435347 carry anonymized Uganda labels.",
            "MG434786-MG435347; JX498971-JX499018",
        ),
        (
            "hiv1-uganda-bbosa2019-subtype-d",
            "Ugandan HIV-1 Subtype D Full Cohort (Bbosa et al. 2019, 208 pol sequences)",
            BBOSA_ROOT / "results" / "bbosa_full_D_dated.nwk",
            BBOSA_ROOT / "data" / "bbosa_full_D.fasta",
            BBOSA_ROOT / "data" / "bbosa_full_D_meta.csv",
            "All pure Subtype D HIV-1 pol sequences from Bbosa et al. (2019). Per original participant confidentiality policy, FC/GP cohort labels are only retained on JX4989* records while MG434786-MG435347 carry anonymized Uganda labels.",
            "MG434786-MG435347; JX498971-JX499018",
        ),
    ]
    for ds_id, name, nwk_src, fa_src, meta_src, note, acc in specs:
        ds_dir = OUT_ROOT / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nwk_src, ds_dir / "tree.nwk")
        shutil.copy2(fa_src, ds_dir / "sequences.fasta")

        meta_rows = {r["tip_id"]: r for r in csv.DictReader(meta_src.open())}
        tips = parse_newick_tips(nwk_src.read_text())
        years = [float(meta_rows[lbl]["year"]) for lbl, _, _ in tips if lbl in meta_rows]
        max_yr = max(years)
        max_d = max(d for _, d, _ in tips)
        # Estimate root_year from median(year - d)
        root_est = sorted(float(meta_rows[lbl]["year"]) - d for lbl, d, _ in tips if lbl in meta_rows)
        root_yr = root_est[len(root_est) // 2]

        demes_seen = {}
        with (ds_dir / "tips.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tip_id", "sample_time", "sample_year", "deme", "accession", "cohort_source"])
            for lbl, d, _ in tips:
                mr = meta_rows.get(lbl, {})
                if lbl.endswith("_FC"):
                    dm = "FC"
                elif lbl.endswith("_GP"):
                    dm = "GP"
                else:
                    dm = mr.get("deme") or mr.get("cohort") or "Uganda"
                demes_seen[dm] = demes_seen.get(dm, 0) + 1
                yr = float(mr["year"]) if "year" in mr and mr["year"] else (root_yr + d)
                w.writerow([lbl, f"{d:.6f}", f"{yr:.4f}", dm, mr.get("accession", ""), mr.get("cohort", dm)])

        demes_sorted = sorted(demes_seen.keys())
        write_toml(ds_dir / "dataset.toml", {
            "id": ds_id,
            "name": name,
            "pathogen": "HIV-1 (pol protease + RT, 1,257 bp)",
            "category": "structured_phylogeography",
            "region": "Uganda (Lake Victoria & Rakai)",
            "tree_type": "dated",
            "time_unit": "years",
            "n_tips": len(tips),
            "n_demes": len(demes_sorted),
            "demes": demes_sorted,
            "deme_counts": demes_seen,
            "host_mode": "structured_2deme" if set(demes_sorted) == {"FC", "GP"} else "single",
            "root_year": round(root_yr, 4),
            "max_tip_year": round(max_yr, 4),
            "span_years": round(max_d, 4),
            "t0_year": round(root_yr, 4),
            "root_t": 0.0,
            "tf": round(max_d, 4),
            "has_sequences": True,
            "has_mgp_tree": False,
            "suggested_model": "2-Deme Asymmetric Structured Coalescent (Volz 2012 :SC) vs. Mk2 DTA",
            "notes": note,
            "files": {"tree": "tree.nwk", "tips": "tips.csv", "sequences": "sequences.fasta"},
        })
        write_toml(ds_dir / "provenance.toml", {
            "source_name": "NCBI GenBank (Bbosa et al. 2019 & Rakai Health Sciences Program)",
            "source_title": "Phylogeography of HIV-1 suggests that Ugandan fishing communities are a sink for, not a source of, virus from general populations",
            "source_url": "https://www.nature.com/articles/s41598-018-37458-x",
            "accessions": acc,
            "fetch_date": "2026-12-12",
            "clock_dated_locally": True,
            "citations": [
                "Bbosa N, Ssemwanga D, Nsubuga RN, et al. (2019). Phylogeography of HIV-1 suggests that Ugandan fishing communities are a sink for, not a source of, virus from general populations. Scientific Reports 9:1051."
            ],
            "dois": ["10.1038/s41598-018-37458-x"],
            "license": "Public domain NCBI GenBank nucleotide records; article CC-BY-4.0",
            "processing_steps": [
                "Downloaded GenBank records via NCBI E-utilities.",
                "Aligned all HIV-1 pol sequences in-frame (1,257 bp) using reference-anchored banded Needleman-Wunsch alignment.",
                "Reconstructed TN93 BioNJ phylogeny and dated with Phylodynamics.treedater_date using exact collection years.",
            ],
            "caveats": (
                "Per Bbosa et al.'s confidentiality policy, MG434786-MG435347 strip per-sequence FC/GP labels on GenBank; "
                "verified FC-vs-GP datasets strictly pair explicitly labeled JX4989* FC sequences with dated Rakai KX944* GP sequences without imputing missing labels."
            ),
        })
        write_checksums(ds_dir)
        catalog_entries.append({
            "id": ds_id,
            "name": name,
            "pathogen": "HIV-1 (pol, 1,257 bp)",
            "category": "structured_phylogeography",
            "tree_type": "dated",
            "time_unit": "years",
            "n_tips": len(tips),
            "n_demes": len(demes_sorted),
            "has_sequences": True,
            "source": "GenBank / Bbosa et al. 2019",
        })


def parse_decimal_year(s: str) -> float:
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
        d0 = date(y, 1, 1)
        d1 = date(y + 1, 1, 1)
        cur = date(y, mo, min(da, 28 if mo == 2 else 30 if mo in (4, 6, 9, 11) else 31))
        return y + (cur - d0).days / (d1 - d0).days
    m = re.search(r"(\d{4})-(\d{2})$", s)
    if m:
        return int(m.group(1)) + (int(m.group(2)) - 0.5) / 12.0
    m = re.search(r"(\d{4})$", s)
    if m:
        return int(m.group(1)) + 0.5
    return float("nan")


def build_zoonosis_ml(catalog_entries: list) -> None:
    # 1. MERS-CoV (Dudas et al. 2018 eLife, 274 tips: 100 camel, 174 human)
    mers_id = "mers-cov-camel-human-dudas2018"
    mers_dir = OUT_ROOT / mers_id
    mers_dir.mkdir(parents=True, exist_ok=True)
    mers_src = ZOO_ROOT / "data" / "mers.treefile"
    shutil.copy2(mers_src, mers_dir / "tree.nwk")
    tips = parse_newick_tips(mers_src.read_text())
    demes_seen = {}
    yrs = []
    with (mers_dir / "tips.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tip_id", "sample_time", "sample_year", "deme", "host"])
        for lbl, d, _ in tips:
            host = "camel" if "_camel_" in lbl.lower() else "human"
            dm = "camel" if host == "camel" else "human"
            demes_seen[dm] = demes_seen.get(dm, 0) + 1
            yr = parse_decimal_year(lbl)
            yrs.append(yr)
            w.writerow([lbl, f"{d:.8f}", f"{yr:.4f}", dm, host])
    write_toml(mers_dir / "dataset.toml", {
        "id": mers_id,
        "name": "MERS-CoV Camel-to-Human Spillover ML Tree (Dudas et al. 2018)",
        "pathogen": "Middle East Respiratory Syndrome Coronavirus (MERS-CoV)",
        "category": "zoonotic_spillover",
        "region": "Arabian Peninsula",
        "tree_type": "substitution",
        "time_unit": "substitutions_per_site",
        "sequence_length_nt": 29364,
        "n_tips": len(tips),
        "n_demes": 2,
        "demes": sorted(demes_seen.keys()),
        "deme_counts": demes_seen,
        "host_mode": "zoonotic_2host",
        "min_tip_year": round(min(yrs), 4),
        "max_tip_year": round(max(yrs), 4),
        "has_sequences": False,
        "has_mgp_tree": False,
        "suggested_model": "Clock Dating (lsd_date / treedater_date) + One-Way Zoonotic Spillover SC",
        "notes": "Unrooted IQ-TREE substitution-length phylogeny (29,364 nt coding region); ideal for benchmarking molecular clock dating and asymmetric camel -> human spillover inference.",
        "files": {"tree": "tree.nwk", "tips": "tips.csv"},
    })
    write_toml(mers_dir / "provenance.toml", {
        "source_name": "KEMRI-Wellcome Trust phylodynamics repository / Dudas et al. (2018)",
        "source_title": "MERS-CoV spillover at the camel-human interface",
        "source_url": "https://github.com/sdwfrost/kemri-phylodynamics",
        "fetch_date": "2026-12-07",
        "clock_dated_locally": False,
        "citations": [
            "Dudas G, Carvalho LM, Rambaut A, Bedford T (2018). MERS-CoV spillover at the camel-human interface. eLife 7:e31257."
        ],
        "dois": ["10.7554/eLife.31257"],
        "license": "CC-BY-4.0 (eLife open access / kemri-phylodynamics)",
        "processing_steps": [
            "Archived mers.treefile (274 complete coding genomes, IQ-TREE ML phylogeny) from https://github.com/sdwfrost/kemri-phylodynamics.",
            "Parsed exact ISO tip dates (YYYY-MM-DD / YYYY-MM) and camel/human host labels into tips.csv.",
        ],
        "caveats": "Branch lengths are in substitutions/site; root and time-scale with Phylodynamics.lsd_date or Phylodynamics.treedater_date before coalescent fitting.",
    })
    write_checksums(mers_dir)
    catalog_entries.append({
        "id": mers_id,
        "name": "MERS-CoV Camel-Human Spillover ML Tree",
        "pathogen": "MERS-CoV",
        "category": "zoonotic_spillover",
        "tree_type": "substitution",
        "time_unit": "substitutions_per_site",
        "n_tips": len(tips),
        "n_demes": 2,
        "has_sequences": False,
        "source": "Dudas et al. 2018",
    })

    # 2. Lassa virus L-segment (Andersen et al. 2015 Cell, 72 tips: 8 Mastomys, 64 human)
    lasv_id = "lassa-mastomys-human-andersen2015"
    lasv_dir = OUT_ROOT / lasv_id
    lasv_dir.mkdir(parents=True, exist_ok=True)
    lasv_src = ZOO_ROOT / "data" / "lasv.treefile"
    shutil.copy2(lasv_src, lasv_dir / "tree.nwk")
    tips = parse_newick_tips(lasv_src.read_text())
    demes_seen = {}
    yrs = []
    with (lasv_dir / "tips.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tip_id", "sample_time", "sample_year", "deme", "host"])
        for lbl, d, _ in tips:
            host = "rodent" if "mastomys" in lbl.lower() or "rodent" in lbl.lower() else "human"
            dm = "rodent" if host == "rodent" else "human"
            demes_seen[dm] = demes_seen.get(dm, 0) + 1
            yr = parse_decimal_year(lbl)
            yrs.append(yr)
            w.writerow([lbl, f"{d:.8f}", f"{yr:.4f}", dm, host])
    write_toml(lasv_dir / "dataset.toml", {
        "id": lasv_id,
        "name": "Lassa Virus L-Segment Rodent-to-Human Spillover ML Tree (Andersen et al. 2015)",
        "pathogen": "Lassa mammarenavirus (L segment)",
        "category": "zoonotic_spillover",
        "region": "West Africa (Sierra Leone & Nigeria)",
        "tree_type": "substitution",
        "time_unit": "substitutions_per_site",
        "sequence_length_nt": 7429,
        "n_tips": len(tips),
        "n_demes": 2,
        "demes": sorted(demes_seen.keys()),
        "deme_counts": demes_seen,
        "host_mode": "zoonotic_2host",
        "min_tip_year": round(min(yrs), 4),
        "max_tip_year": round(max(yrs), 4),
        "has_sequences": False,
        "has_mgp_tree": False,
        "suggested_model": "Clock Dating (lsd_date / treedater_date) + One-Way Zoonotic Spillover SC",
        "notes": "Unrooted IQ-TREE substitution-length phylogeny (7,429 nt L segment; 8 Mastomys natalensis rodent reservoir, 64 human isolates; 8:1 human:reservoir oversampling).",
        "files": {"tree": "tree.nwk", "tips": "tips.csv"},
    })
    write_toml(lasv_dir / "provenance.toml", {
        "source_name": "KEMRI-Wellcome Trust phylodynamics repository / Andersen et al. (2015)",
        "source_title": "Clinical sequencing uncovers origins and evolution of Lassa virus",
        "source_url": "https://github.com/sdwfrost/kemri-phylodynamics",
        "fetch_date": "2026-12-07",
        "clock_dated_locally": False,
        "citations": [
            "Andersen KG, Shapiro BJ, Matranga CB, et al. (2015). Clinical sequencing uncovers origins and evolution of Lassa virus. Cell 162(4):738-750."
        ],
        "dois": ["10.1016/j.cell.2015.07.020"],
        "license": "Open-access Cell article / kemri-phylodynamics teaching archive",
        "processing_steps": [
            "Archived lasv.treefile (72 L-segment sequences, IQ-TREE ML phylogeny) from https://github.com/sdwfrost/kemri-phylodynamics.",
            "Parsed sampling years (1976-2012) and Mastomys/human host labels into tips.csv.",
        ],
        "caveats": "Extreme 8:1 human-to-rodent oversampling makes this a classic test case for reservoir masking in discrete trait analysis vs. structured coalescent inference.",
    })
    write_checksums(lasv_dir)
    catalog_entries.append({
        "id": lasv_id,
        "name": "Lassa Virus Rodent-Human Spillover ML Tree",
        "pathogen": "Lassa mammarenavirus (L segment)",
        "category": "zoonotic_spillover",
        "tree_type": "substitution",
        "time_unit": "substitutions_per_site",
        "n_tips": len(tips),
        "n_demes": 2,
        "has_sequences": False,
        "source": "Andersen et al. 2015",
    })


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    entries = []
    build_nextstrain(entries)
    build_dudas_ebola(entries)
    build_bbosa_hiv(entries)
    build_zoonosis_ml(entries)

    entries.sort(key=lambda x: (x["category"], x["id"]))
    lines = [
        'schema_version = "1.0.0"',
        f"n_datasets = {len(entries)}",
        'generated_date = "2026-12-12"',
        "",
    ]
    for e in entries:
        lines.append("[[datasets]]")
        for k, v in e.items():
            lines.append(f"{k} = {toml_val(v)}")
        lines.append("")
    (OUT_ROOT / "catalog.toml").write_text("\n".join(lines), encoding="utf-8")
    print(f"Built {len(entries)} standardized benchmark datasets in {OUT_ROOT}")


if __name__ == "__main__":
    main()
