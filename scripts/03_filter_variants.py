#!/usr/bin/env python3
"""
03_filter_variants.py
=====================
Multi-tier variant filtering to remove artifacts and germline variants,
retaining high-confidence somatic calls for clinical/research reporting.

Filtering strategy
------------------
Filtering is applied in sequential layers — each variant can PASS or FAIL
each filter. A final FILTER_STATUS column records all failed filters
(like the FILTER field in a real VCF). Only variants with FILTER_STATUS
== "PASS" proceed to downstream analysis.

Filter layers
-------------
  QC filters (hard thresholds on sequencing quality):
    F01  DEPTH         — tumor DP < 20 or normal DP < 15
    F02  ALT_SUPPORT   — tumor AD_alt < 5 reads
    F03  LOW_VAF       — tumor VAF < 0.05
    F04  BASE_QUAL     — base quality < 20
    F05  MAP_QUAL      — mapping quality < 30
    F06  STRAND_BIAS   — strand bias score > 0.60

  Germline / population filters:
    F07  GERMLINE       — normal VAF > 0.20 (likely germline het)
    F08  COMMON_VARIANT — gnomAD AF > 0.01  (common polymorphism)
    F09  LOW_FREQ_GERM  — gnomAD AF > 0.001 AND not in COSMIC

  Functional consequence filters:
    F10  NON_CODING     — consequence is intronic / intergenic
                          (unless in splice region or UTR of cancer gene)

Tiered classification of passing variants
-----------------------------------------
  Tier 1 — Strong clinical evidence
    • Pathogenic / likely_pathogenic in ClinVar, OR
    • Known hotspot in cancer gene panel, OR
    • COSMIC hit + high-impact consequence

  Tier 2 — Potential clinical relevance
    • Cancer gene panel + high-impact consequence (nonsense, frameshift, splice)
    • CADD ≥ 20 + cancer gene + missense

  Tier 3 — Unknown significance
    • All other PASS variants (missense in non-panel genes, low CADD, etc.)

Outputs
-------
results/tables/filter_summary.tsv   — per-filter pass/fail counts
results/tables/variants_filtered.tsv — all variants with FILTER_STATUS
results/tables/variants_tier1.tsv   — Tier 1 high-confidence somatic
results/tables/variants_tier2.tsv   — Tier 2 potential clinical relevance
results/tables/variants_tier3.tsv   — Tier 3 VUS / unknown significance
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data" / "processed"
TABLES    = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

# ── Thresholds (edit these to tune sensitivity/specificity) ──────────────────
QC = {
    "min_tumor_dp"    : 20,
    "min_normal_dp"   : 15,
    "min_alt_reads"   : 5,
    "min_tumor_vaf"   : 0.05,
    "min_base_qual"   : 20,
    "min_map_qual"    : 30,
    "max_strand_bias" : 0.60,
    "max_normal_vaf"  : 0.20,
    "max_gnomad_af"   : 0.01,
    "max_gnomad_af_cosmic": 0.001,
    "min_cadd_tier2"  : 20,
}

HIGH_IMPACT_CSQ = {
    "stop_gained", "frameshift_variant",
    "splice_acceptor_variant", "splice_donor_variant",
    "start_lost", "stop_lost",
}

NON_CODING_CSQ = {
    "intron_variant", "intergenic_variant",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Apply filters
# ─────────────────────────────────────────────────────────────────────────────

def apply_filters(df: pd.DataFrame,
                  gene_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all filter layers.  Returns df with new columns:

      filter_flags   — semicolon-separated list of failed filter IDs
      filter_status  — PASS | FAIL
    """
    panel_genes = set(gene_panel["gene"].values)
    n           = len(df)

    # Initialise a boolean mask matrix: True = FAIL for that filter
    flags = pd.DataFrame(False, index=df.index,
                         columns=["F01","F02","F03","F04","F05","F06",
                                  "F07","F08","F09","F10"])

    # ── QC filters ───────────────────────────────────────────────────────
    flags["F01"] = (df["tumor_dp"]  < QC["min_tumor_dp"]) | \
                   (df["normal_dp"] < QC["min_normal_dp"])
    flags["F02"] = df["tumor_ad_alt"] < QC["min_alt_reads"]
    flags["F03"] = df["tumor_vaf"]    < QC["min_tumor_vaf"]
    flags["F04"] = df["base_qual"]    < QC["min_base_qual"]
    flags["F05"] = df["map_qual"]     < QC["min_map_qual"]
    flags["F06"] = df["strand_bias"]  > QC["max_strand_bias"]

    # ── Germline / population filters ───────────────────────────────────
    flags["F07"] = df["normal_vaf"]  > QC["max_normal_vaf"]
    flags["F08"] = df["gnomad_af"]   > QC["max_gnomad_af"]

    # F09: low-frequency germline — rare in gnomAD but not confirmed somatic
    flags["F09"] = (
        (df["gnomad_af"] > QC["max_gnomad_af_cosmic"]) &
        (~df["in_cosmic"])
    )

    # ── Functional filter ────────────────────────────────────────────────
    # Fail non-coding variants UNLESS they are in a cancer gene panel
    is_non_coding   = df["consequence"].isin(NON_CODING_CSQ)
    not_panel_gene  = ~df["gene"].isin(panel_genes)
    flags["F10"]    = is_non_coding & not_panel_gene

    # ── Combine flags ────────────────────────────────────────────────────
    filter_flags = flags.apply(
        lambda row: ";".join(col for col in flags.columns if row[col]),
        axis=1,
    )
    filter_flags = filter_flags.replace("", "PASS")
    filter_status = filter_flags.apply(lambda x: "PASS" if x == "PASS" else "FAIL")

    df = df.copy()
    df["filter_flags"]  = filter_flags
    df["filter_status"] = filter_status

    # Attach individual flag columns for downstream inspection
    for col in flags.columns:
        df[f"flag_{col}"] = flags[col]

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tier classification
# ─────────────────────────────────────────────────────────────────────────────

def classify_tiers(df: pd.DataFrame, panel_genes: set) -> pd.Series:
    """
    Assign Tier 1 / 2 / 3 to PASS variants.

    FAIL variants get tier = 'FAIL'.
    """
    tiers = []
    for _, row in df.iterrows():
        if row["filter_status"] != "PASS":
            tiers.append("FAIL")
            continue

        gene       = row["gene"]
        csq        = row["consequence"]
        in_panel   = gene in panel_genes
        clin_sig   = row["clinvar_sig"]
        high_csq   = csq in HIGH_IMPACT_CSQ
        is_hotspot = row["is_hotspot"]
        in_cosmic  = row["in_cosmic"]
        cadd       = row["cadd_phred"]
        p_lp       = clin_sig in ("pathogenic", "likely_pathogenic")

        # ── Tier 1 ──────────────────────────────────────────────────────
        if p_lp:
            tiers.append("Tier1")
        elif is_hotspot and in_panel:
            tiers.append("Tier1")
        elif in_cosmic and high_csq and in_panel:
            tiers.append("Tier1")

        # ── Tier 2 ──────────────────────────────────────────────────────
        elif in_panel and high_csq:
            tiers.append("Tier2")
        elif in_panel and csq == "missense_variant" and cadd >= QC["min_cadd_tier2"]:
            tiers.append("Tier2")
        elif in_panel and csq in ("inframe_insertion", "inframe_deletion"):
            tiers.append("Tier2")

        # ── Tier 3 ──────────────────────────────────────────────────────
        else:
            tiers.append("Tier3")

    return pd.Series(tiers, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Summary statistics
# ─────────────────────────────────────────────────────────────────────────────

def filter_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-filter pass/fail summary.
    Reports how many variants each filter removes, in isolation and cumulatively.
    """
    filter_cols = [c for c in df.columns if c.startswith("flag_F")]
    rows = []
    descriptions = {
        "flag_F01": "Low depth (tumor<20x or normal<15x)",
        "flag_F02": "Insufficient alt read support (<5 reads)",
        "flag_F03": "Low tumor VAF (<0.05)",
        "flag_F04": "Low base quality (<20)",
        "flag_F05": "Low mapping quality (<30)",
        "flag_F06": "High strand bias (>0.60)",
        "flag_F07": "Likely germline (normal VAF > 0.20)",
        "flag_F08": "Common variant (gnomAD AF > 0.01)",
        "flag_F09": "Low-freq germline (gnomAD > 0.001, not COSMIC)",
        "flag_F10": "Non-coding, not in gene panel",
    }
    for col in filter_cols:
        n_fail = df[col].sum()
        rows.append({
            "filter"     : col.replace("flag_", ""),
            "description": descriptions.get(col, ""),
            "n_failed"   : int(n_fail),
            "pct_failed" : round(n_fail / len(df) * 100, 2),
        })

    summary_df = pd.DataFrame(rows)
    # Add row for final PASS
    n_pass = (df["filter_status"] == "PASS").sum()
    summary_df.loc[len(summary_df)] = {
        "filter"     : "FINAL_PASS",
        "description": "Passed all filters",
        "n_failed"   : int(len(df) - n_pass),
        "pct_failed" : round((len(df) - n_pass) / len(df) * 100, 2),
    }
    return summary_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Variant Filtering & Tier Classification")
    print("=" * 60)

    print("\n[1/5] Loading annotated variants and gene panel …")
    variants = pd.read_csv(DATA_PROC / "variants_annotated.tsv",
                           sep="\t", index_col="variant_id")
    gene_panel = pd.read_csv(DATA_PROC / "gene_panel.tsv", sep="\t")
    panel_genes = set(gene_panel["gene"].values)
    print(f"      Loaded {len(variants):,} annotated variants")
    print(f"      Gene panel: {len(panel_genes)} cancer genes")

    print("\n[2/5] Applying filters …")
    variants = apply_filters(variants, gene_panel)

    n_pass = (variants["filter_status"] == "PASS").sum()
    n_fail = (variants["filter_status"] == "FAIL").sum()
    print(f"      PASS : {n_pass:,}  ({n_pass/len(variants)*100:.1f}%)")
    print(f"      FAIL : {n_fail:,}  ({n_fail/len(variants)*100:.1f}%)")

    print("\n[3/5] Tier classification …")
    variants["tier"] = classify_tiers(variants, panel_genes)

    tier_counts = variants["tier"].value_counts()
    for t in ["Tier1", "Tier2", "Tier3", "FAIL"]:
        print(f"      {t:<8} : {tier_counts.get(t, 0):,}")

    print("\n[4/5] Saving outputs …")
    # Full filtered table
    variants.to_csv(TABLES / "variants_filtered.tsv", sep="\t")
    print(f"      variants_filtered.tsv  ({len(variants):,} rows)")

    # Tier tables
    for tier in ["Tier1", "Tier2", "Tier3"]:
        sub = variants[variants["tier"] == tier]
        fname = f"variants_{tier.lower()}.tsv"
        sub.to_csv(TABLES / fname, sep="\t")
        print(f"      {fname}  ({len(sub):,} rows)")

    # Filter summary
    summary = filter_summary(variants)
    summary.to_csv(TABLES / "filter_summary.tsv", sep="\t", index=False)
    print(f"      filter_summary.tsv")

    print("\n[5/5] Validation against ground truth …")
    # Compare our PASS calls to the known origin labels
    tp = ((variants["filter_status"] == "PASS") & (variants["origin"] == "somatic")).sum()
    fp = ((variants["filter_status"] == "PASS") & (variants["origin"] != "somatic")).sum()
    fn = ((variants["filter_status"] == "FAIL") & (variants["origin"] == "somatic")).sum()
    tn = ((variants["filter_status"] == "FAIL") & (variants["origin"] != "somatic")).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"      True Positives  (somatic PASS)    : {tp}")
    print(f"      False Positives (non-somatic PASS) : {fp}")
    print(f"      False Negatives (somatic FAIL)     : {fn}")
    print(f"      True Negatives  (non-somatic FAIL) : {tn}")
    print(f"      Precision : {precision:.3f}")
    print(f"      Recall    : {recall:.3f}")
    print(f"      F1 Score  : {f1:.3f}")

    print("\n── Filter summary ──")
    print(summary.to_string(index=False))

    print("\n[DONE] Filtering complete.\n")


if __name__ == "__main__":
    main()
