#!/usr/bin/env python3
"""
05_report.py
============
Generates two outputs:

1. A clinical-style variant report (TSV) for Tier 1 and Tier 2 variants,
   formatted for review by a molecular pathologist or oncologist.

2. A plain-text analysis summary suitable for a Methods/Results section.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date

ROOT    = Path(__file__).resolve().parent.parent
TABLES  = ROOT / "results" / "tables"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(exist_ok=True)

CLINICAL_COLUMNS = [
    "variant_key", "gene", "consequence", "hgvs_c", "hgvs_p",
    "transcript_id", "exon",
    "tumor_vaf", "tumor_dp", "tumor_ad_alt",
    "gnomad_af", "cadd_phred",
    "sift_pred", "polyphen_pred",
    "clinvar_sig", "clinvar_id",
    "in_cosmic", "is_hotspot", "dbsnp_id",
    "tier", "filter_flags",
]


def make_clinical_report(variants: pd.DataFrame) -> pd.DataFrame:
    """
    Select and format columns for a clinical variant report.
    Only Tier1 and Tier2 variants are included.
    """
    clinical = variants[variants["tier"].isin(["Tier1", "Tier2"])].copy()

    # Keep only defined columns that exist
    cols = [c for c in CLINICAL_COLUMNS if c in clinical.columns]
    clinical = clinical[cols]

    # Human-readable column names
    rename = {
        "variant_key"  : "Variant",
        "hgvs_c"       : "HGVS_coding",
        "hgvs_p"       : "HGVS_protein",
        "transcript_id": "Transcript",
        "tumor_vaf"    : "Tumor_VAF",
        "tumor_dp"     : "Tumor_depth",
        "tumor_ad_alt" : "Alt_reads",
        "gnomad_af"    : "gnomAD_AF",
        "cadd_phred"   : "CADD_PHRED",
        "sift_pred"    : "SIFT",
        "polyphen_pred": "PolyPhen2",
        "clinvar_sig"  : "ClinVar",
        "clinvar_id"   : "ClinVar_ID",
        "in_cosmic"    : "COSMIC",
        "is_hotspot"   : "Hotspot",
        "dbsnp_id"     : "dbSNP",
        "filter_flags" : "Filters",
    }
    clinical = clinical.rename(columns=rename)

    # Sort: Tier1 first, then by gene
    clinical = clinical.sort_values(["tier", "gene"])

    return clinical


def write_text_report(variants: pd.DataFrame, out: Path):
    """Write a structured plain-text analysis report."""
    n_total   = len(variants)
    n_pass    = (variants["filter_status"] == "PASS").sum()
    tier_counts = variants["tier"].value_counts()

    # Performance against ground truth
    tp = ((variants["filter_status"]=="PASS") & (variants["origin"]=="somatic")).sum()
    fp = ((variants["filter_status"]=="PASS") & (variants["origin"]!="somatic")).sum()
    fn = ((variants["filter_status"]=="FAIL") & (variants["origin"]=="somatic")).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0

    # Top genes
    t1_genes = (variants[variants["tier"]=="Tier1"]["gene"]
                .value_counts().head(10))
    t2_genes = (variants[variants["tier"]=="Tier2"]["gene"]
                .value_counts().head(10))

    # Consequence breakdown (PASS only)
    pass_csq = (variants[variants["filter_status"]=="PASS"]["consequence"]
                .value_counts().head(8))

    report = f"""
================================================================================
  Variant Annotation & Filtering Pipeline — Analysis Report
  Patient     : LUAD_T01 (Lung Adenocarcinoma)
  Generated   : {date.today().isoformat()}
================================================================================

1. STUDY OVERVIEW
-----------------
  Cancer type     : Lung adenocarcinoma
  Sample type     : Paired tumor / normal WES
  Genome build    : hg38
  Variant caller  : Simulated (Negative Binomial sequencing noise model)
  Raw variants    : {n_total:,}

2. VARIANT FILTERING SUMMARY
-----------------------------
  Filters applied (sequential):
    F01  Low sequencing depth (tumor <20x, normal <15x)
    F02  Insufficient alt read support (<5 reads)
    F03  Low tumor VAF (<0.05)
    F04  Low base quality (<20)
    F05  Low mapping quality (<30)
    F06  High strand bias (>0.60)
    F07  Likely germline (normal VAF >0.20)
    F08  Common population variant (gnomAD AF >0.01)
    F09  Low-frequency germline (gnomAD >0.001, not in COSMIC)
    F10  Non-coding variant not in cancer gene panel

  Raw input       : {n_total:,}
  After filtering : {n_pass:,}  ({n_pass/n_total*100:.1f}% retained)

3. TIER CLASSIFICATION
-----------------------
  Tier 1 (strong clinical evidence)   : {tier_counts.get('Tier1', 0):,}
  Tier 2 (potential clinical relevance): {tier_counts.get('Tier2', 0):,}
  Tier 3 (uncertain significance)     : {tier_counts.get('Tier3', 0):,}

  Tier 1 criteria:
    - ClinVar pathogenic / likely_pathogenic
    - Known oncogenic hotspot in gene panel
    - COSMIC + high-impact consequence in gene panel

  Tier 2 criteria:
    - High-impact consequence in gene panel (nonsense, frameshift, splice)
    - Missense in gene panel with CADD ≥ 20
    - In-frame indel in gene panel

4. PERFORMANCE AGAINST GROUND TRUTH
--------------------------------------
  (Ground truth known because data is simulated)
  True Positives  (somatic correctly PASS) : {tp:,}
  False Positives (non-somatic PASS)       : {fp:,}
  False Negatives (somatic FAIL)           : {fn:,}
  Precision : {precision:.3f}
  Recall    : {recall:.3f}
  F1 Score  : {f1:.3f}

5. TOP TIER 1 GENES
--------------------
{t1_genes.to_string()}

6. TOP TIER 2 GENES
--------------------
{t2_genes.to_string()}

7. CONSEQUENCE BREAKDOWN (PASS variants)
-----------------------------------------
{pass_csq.to_string()}

8. METHODS (draft for manuscript)
-----------------------------------
  Somatic variants were called from a simulated paired tumor/normal WES
  dataset (lung adenocarcinoma; tumor purity 75%). Raw variants (n={n_total:,})
  were filtered using a 10-step quality and biological filtering pipeline:
  (i) depth filters (tumor DP ≥ 20, normal DP ≥ 15); (ii) alt-read support
  ≥ 5; (iii) tumor VAF ≥ 0.05; (iv) base quality ≥ 20; (v) mapping quality
  ≥ 30; (vi) strand bias ≤ 0.60; (vii) normal VAF ≤ 0.20 to exclude
  germline variants; (viii) gnomAD v3.1 global AF < 0.01; (ix) gnomAD AF
  < 0.001 for variants not in COSMIC; (x) exclusion of non-coding variants
  outside the cancer gene panel.

  Passing variants (n={n_pass:,}) were annotated with VEP-style functional
  consequences, CADD PHRED scores, SIFT/PolyPhen-2 predictions, ClinVar
  classifications, and COSMIC somatic mutation status. Variants were
  classified into three tiers following AMP/ASCO/CAP 2017 guidelines:
  Tier 1 (strong evidence of clinical significance), Tier 2 (potential
  clinical significance), and Tier 3 (uncertain significance).

================================================================================
"""
    out.write_text(report.strip() + "\n")
    print(f"      Saved → {out}")


def main():
    print("=" * 60)
    print(" Clinical Report Generation")
    print("=" * 60)

    print("\n[1/3] Loading filtered variants …")
    variants = pd.read_csv(TABLES / "variants_filtered.tsv",
                           sep="\t", index_col="variant_id")
    print(f"      Loaded {len(variants):,} variants")

    print("\n[2/3] Generating clinical variant report …")
    clinical = make_clinical_report(variants)
    clinical.to_csv(REPORTS / "clinical_variant_report.tsv", sep="\t", index=False)
    print(f"      Tier 1+2 variants : {len(clinical):,}")
    print(f"      Saved → results/reports/clinical_variant_report.tsv")

    print("\n[3/3] Writing text analysis report …")
    write_text_report(variants, REPORTS / "analysis_report.txt")

    print("\n── Tier 1 variants ──")
    t1 = clinical[clinical["tier"] == "Tier1"][[
        "gene","consequence","HGVS_protein","Tumor_VAF","ClinVar","COSMIC","Hotspot"
    ]].head(15)
    print(t1.to_string(index=False))

    print("\n[DONE] Reporting complete.\n")


if __name__ == "__main__":
    main()
