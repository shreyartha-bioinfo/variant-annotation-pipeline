#!/usr/bin/env python3
"""
01_generate_variants.py
========================
Generates synthetic variant data simulating a paired tumor/normal whole-exome
sequencing (WES) study of a lung adenocarcinoma patient.

Biological context
------------------
Somatic variant calling on paired tumor/normal WES data produces a raw VCF
containing thousands of candidate variants — most of which are sequencing
artifacts, germline polymorphisms, or low-confidence calls. This pipeline
simulates the starting point of that process and annotates/filters down to
high-confidence somatic variants.

Variant types simulated
-----------------------
  SNV   — single nucleotide variants (most common)
  INS   — small insertions (1–20 bp)
  DEL   — small deletions  (1–20 bp)
  MNV   — multi-nucleotide variants (2–3 bp substitutions, rare)

Each variant has realistic attributes:
  - Genomic coordinates (chr, pos)
  - REF / ALT alleles
  - Tumor VAF (variant allele frequency) — bimodal: clonal ~0.5, subclonal ~0.15
  - Normal VAF — near-zero for somatic, ~0.5 for germline
  - Read depth (DP), allelic depths (AD_ref, AD_alt)
  - Base quality (BQ), mapping quality (MQ)
  - Strand bias (SB)
  - Variant origin: somatic / germline / artifact

Outputs
-------
data/raw/variants_raw.tsv          — tab-separated variant table (VCF-like)
data/raw/sample_info.tsv           — sample / study metadata
data/processed/gene_panel.tsv      — simulated gene panel (cancer genes)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 7
rng  = np.random.default_rng(SEED)

# ── Study parameters ─────────────────────────────────────────────────────────
N_SOMATIC_SNV   = 800    # true somatic SNVs
N_SOMATIC_INDEL = 150    # true somatic indels
N_GERMLINE      = 3000   # germline heterozygous variants
N_ARTIFACT      = 500    # sequencing / alignment artifacts
TUMOR_PURITY    = 0.75   # fraction of tumor cells in tumor sample

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_RAW  = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROC.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Reference genome building blocks
# ─────────────────────────────────────────────────────────────────────────────

CHROMOSOMES  = [str(c) for c in range(1, 23)] + ["X"]
# Approximate chromosome lengths (hg38, Mb)
CHR_LENGTHS  = {
    "1":232,"2":242,"3":198,"4":190,"5":181,"6":171,"7":159,"8":145,
    "9":138,"10":133,"11":135,"12":133,"13":114,"14":107,"15":102,
    "16":90, "17":83, "18":80, "19":58, "20":64, "21":46, "22":50,"X":156,
}
CHR_WEIGHTS  = np.array(list(CHR_LENGTHS.values()), dtype=float)
CHR_WEIGHTS /= CHR_WEIGHTS.sum()

BASES     = list("ACGT")
COMP      = {"A": "T", "T": "A", "C": "G", "G": "C"}

# COSMIC SBS4 (tobacco/LUAD) mutational signature — trinucleotide probabilities
# Simplified: favour C>A at [T/C]C context (APOBEC) and C>T at CpG
MUTATION_TYPES = {
    "C>A": 0.35,   # dominant in lung adenocarcinoma (tobacco)
    "C>T": 0.25,   # CpG methylation / UV
    "C>G": 0.08,
    "T>A": 0.10,
    "T>C": 0.12,
    "T>G": 0.10,
}
MUT_PROBS  = np.array(list(MUTATION_TYPES.values()))
MUT_PROBS /= MUT_PROBS.sum()
MUT_KEYS   = list(MUTATION_TYPES.keys())

# ─────────────────────────────────────────────────────────────────────────────
# 2. Cancer gene panel  (simulated COSMIC Cancer Gene Census subset)
# ─────────────────────────────────────────────────────────────────────────────

CANCER_GENES = {
    # Gene: (chromosome, role, common_mutation_type)
    "TP53":   ("17", "TSG",  "missense"),
    "KRAS":   ("12", "ONC",  "missense"),
    "EGFR":   ("7",  "ONC",  "missense"),
    "STK11":  ("19", "TSG",  "nonsense"),
    "KEAP1":  ("19", "TSG",  "missense"),
    "SMAD4":  ("18", "TSG",  "frameshift"),
    "CDKN2A": ("9",  "TSG",  "nonsense"),
    "RB1":    ("13", "TSG",  "frameshift"),
    "PTEN":   ("10", "TSG",  "nonsense"),
    "PIK3CA": ("3",  "ONC",  "missense"),
    "BRAF":   ("7",  "ONC",  "missense"),
    "MET":    ("7",  "ONC",  "missense"),
    "ERBB2":  ("17", "ONC",  "amplification"),
    "ALK":    ("2",  "ONC",  "fusion"),
    "ROS1":   ("6",  "ONC",  "fusion"),
    "RET":    ("10", "ONC",  "fusion"),
    "NTRK1":  ("1",  "ONC",  "fusion"),
    "MYC":    ("8",  "ONC",  "missense"),
    "MDM2":   ("12", "ONC",  "missense"),
    "NFE2L2": ("2",  "TSG",  "missense"),
    "ARID1A": ("1",  "TSG",  "frameshift"),
    "BRCA1":  ("17", "TSG",  "frameshift"),
    "BRCA2":  ("13", "TSG",  "frameshift"),
    "ATM":    ("11", "TSG",  "nonsense"),
    "POLE":   ("12", "TSG",  "missense"),
    "MLH1":   ("3",  "TSG",  "nonsense"),
    "MSH2":   ("2",  "TSG",  "frameshift"),
    "FBXW7":  ("4",  "TSG",  "missense"),
    "NOTCH1": ("9",  "TSG",  "nonsense"),
    "FAT1":   ("4",  "TSG",  "nonsense"),
}

def make_gene_panel() -> pd.DataFrame:
    rows = []
    for gene, (chrom, role, mut_type) in CANCER_GENES.items():
        start = int(rng.integers(1_000_000, CHR_LENGTHS[chrom] * 1_000_000 - 100_000))
        rows.append({
            "gene"      : gene,
            "chromosome": chrom,
            "start"     : start,
            "end"       : start + int(rng.integers(10_000, 80_000)),
            "role"      : role,          # TSG = tumour suppressor, ONC = oncogene
            "common_mut": mut_type,
        })
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Helper: draw sequencing quality metrics
# ─────────────────────────────────────────────────────────────────────────────

def draw_depth(n: int, mean: float = 120, sd: float = 35) -> np.ndarray:
    """Read depth ~ Truncated Normal (min 10)."""
    d = rng.normal(mean, sd, n).astype(int)
    return np.clip(d, 10, 500)


def draw_vaf_somatic(n: int, purity: float = TUMOR_PURITY) -> np.ndarray:
    """
    Tumor VAF for somatic variants.
    Bimodal: ~60% clonal (VAF ≈ purity/2 for het), ~40% subclonal (VAF << purity/2).
    """
    clonal    = rng.normal(purity / 2, 0.04, n)
    subclonal = rng.beta(2, 8, n) * purity / 2
    is_clonal = rng.random(n) < 0.6
    vaf = np.where(is_clonal, clonal, subclonal)
    return np.clip(vaf, 0.02, 0.95)


def draw_vaf_germline(n: int) -> np.ndarray:
    """Germline het VAF ≈ 0.5, with noise."""
    return np.clip(rng.normal(0.50, 0.05, n), 0.30, 0.70)


def draw_vaf_artifact(n: int) -> np.ndarray:
    """Artifacts have very low VAF (0.01–0.10)."""
    return rng.uniform(0.01, 0.10, n)


def allelic_depths(dp: np.ndarray, vaf: np.ndarray) -> tuple:
    """Given DP and VAF, draw AD_alt ~ Binomial, AD_ref = DP - AD_alt."""
    ad_alt = rng.binomial(dp, vaf)
    ad_ref = dp - ad_alt
    return ad_ref, ad_alt


# ─────────────────────────────────────────────────────────────────────────────
# 4. Variant generators
# ─────────────────────────────────────────────────────────────────────────────

def random_snv_alleles(n: int) -> tuple[list, list]:
    """Draw REF/ALT pairs following LUAD mutational signature."""
    refs, alts = [], []
    for _ in range(n):
        mut = rng.choice(MUT_KEYS, p=MUT_PROBS)
        ref_base, alt_base = mut.split(">")
        # Randomly put on either strand
        if rng.random() > 0.5:
            ref_base = COMP[ref_base]
            alt_base = COMP[alt_base]
        refs.append(ref_base)
        alts.append(alt_base)
    return refs, alts


def random_indel_alleles(n: int) -> tuple[list, list]:
    """Draw REF/ALT for insertions and deletions."""
    refs, alts = [], []
    for _ in range(n):
        size = int(rng.integers(1, 21))
        anchor = rng.choice(BASES)
        inserted = "".join(rng.choice(BASES, size=size))
        if rng.random() < 0.55:      # insertion
            refs.append(anchor)
            alts.append(anchor + inserted)
        else:                          # deletion
            refs.append(anchor + inserted)
            alts.append(anchor)
    return refs, alts


def build_variant_block(n: int, origin: str, var_type: str,
                        gene_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Build a block of variants with a given origin and type.

    Parameters
    ----------
    n          : number of variants
    origin     : 'somatic' | 'germline' | 'artifact'
    var_type   : 'SNV' | 'INDEL'
    gene_panel : cancer gene panel for targeted gene assignment
    """
    # Genomic positions
    chroms = rng.choice(CHROMOSOMES, size=n, p=CHR_WEIGHTS)
    positions = np.array([
        int(rng.integers(1_000, CHR_LENGTHS[c] * 1_000_000))
        for c in chroms
    ])

    # Alleles
    if var_type == "SNV":
        refs, alts = random_snv_alleles(n)
    else:
        refs, alts = random_indel_alleles(n)

    # Quality metrics
    tumor_dp  = draw_depth(n, mean=120, sd=35)
    normal_dp = draw_depth(n, mean=100, sd=30)

    if origin == "somatic":
        tumor_vaf  = draw_vaf_somatic(n)
        normal_vaf = np.clip(rng.normal(0.0, 0.01, n), 0, 0.05)
    elif origin == "germline":
        tumor_vaf  = draw_vaf_germline(n)
        normal_vaf = draw_vaf_germline(n)
    else:  # artifact
        tumor_vaf  = draw_vaf_artifact(n)
        normal_vaf = draw_vaf_artifact(n)

    t_ad_ref, t_ad_alt = allelic_depths(tumor_dp,  tumor_vaf)
    n_ad_ref, n_ad_alt = allelic_depths(normal_dp, normal_vaf)

    # Recompute observed VAF from allelic depths
    obs_tumor_vaf  = t_ad_alt / np.maximum(tumor_dp,  1)
    obs_normal_vaf = n_ad_alt / np.maximum(normal_dp, 1)

    # Quality scores
    bq = np.clip(rng.normal(35, 5, n), 15, 40).astype(int)
    mq = np.clip(rng.normal(60, 8, n), 20, 70).astype(int)
    # Strand bias — artifacts have high SB, real variants lower
    sb_mean = 0.6 if origin == "artifact" else 0.15
    sb = np.clip(rng.beta(2, max(1, int(10/max(sb_mean, 0.01))), n), 0, 1).round(3)

    # Assign ~15% of somatic variants to cancer genes
    genes = ["INTERGENIC"] * n
    if origin == "somatic":
        n_panel = max(1, int(n * 0.15))
        panel_idx = rng.choice(n, size=n_panel, replace=False)
        panel_genes = rng.choice(gene_panel["gene"].values, size=n_panel)
        for i, g in zip(panel_idx, panel_genes):
            genes[i] = g

    df = pd.DataFrame({
        "chrom"        : chroms,
        "pos"          : positions,
        "ref"          : refs,
        "alt"          : alts,
        "var_type"     : var_type,
        "origin"       : origin,           # ground truth (not used in pipeline)
        "gene"         : genes,
        "tumor_dp"     : tumor_dp,
        "tumor_ad_ref" : t_ad_ref,
        "tumor_ad_alt" : t_ad_alt,
        "tumor_vaf"    : obs_tumor_vaf.round(4),
        "normal_dp"    : normal_dp,
        "normal_ad_ref": n_ad_ref,
        "normal_ad_alt": n_ad_alt,
        "normal_vaf"   : obs_normal_vaf.round(4),
        "base_qual"    : bq,
        "map_qual"     : mq,
        "strand_bias"  : sb,
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Variant Data Generator — Lung Adenocarcinoma WES")
    print("=" * 60)

    print("\n[1/4] Building cancer gene panel …")
    gene_panel = make_gene_panel()
    gene_panel.to_csv(DATA_PROC / "gene_panel.tsv", sep="\t", index=False)
    print(f"      {len(gene_panel)} cancer genes  →  data/processed/gene_panel.tsv")

    print("\n[2/4] Generating variants …")
    blocks = [
        build_variant_block(N_SOMATIC_SNV,   "somatic",  "SNV",   gene_panel),
        build_variant_block(N_SOMATIC_INDEL, "somatic",  "INDEL", gene_panel),
        build_variant_block(N_GERMLINE,      "germline", "SNV",   gene_panel),
        build_variant_block(N_ARTIFACT,      "artifact", "SNV",   gene_panel),
    ]
    variants = pd.concat(blocks, ignore_index=True)

    # Shuffle so origin is not ordered
    variants = variants.sample(frac=1, random_state=SEED).reset_index(drop=True)
    variants.index.name = "variant_id"

    # Add unique variant key
    variants.insert(0, "variant_key",
        variants["chrom"].astype(str) + ":"
        + variants["pos"].astype(str) + ":"
        + variants["ref"] + ">"
        + variants["alt"])

    print(f"      Total variants   : {len(variants):,}")
    print(f"        Somatic SNV    : {N_SOMATIC_SNV}")
    print(f"        Somatic INDEL  : {N_SOMATIC_INDEL}")
    print(f"        Germline       : {N_GERMLINE}")
    print(f"        Artifacts      : {N_ARTIFACT}")

    print("\n[3/4] Saving raw variant table …")
    variants.to_csv(DATA_RAW / "variants_raw.tsv", sep="\t")
    print(f"      Saved → data/raw/variants_raw.tsv  ({len(variants):,} rows)")

    print("\n[4/4] Writing sample metadata …")
    meta = pd.DataFrame([{
        "sample_id"     : "LUAD_T01",
        "sample_type"   : "tumor",
        "paired_normal" : "LUAD_N01",
        "tumor_purity"  : TUMOR_PURITY,
        "sequencing"    : "WES",
        "mean_depth_T"  : variants["tumor_dp"].mean().round(1),
        "mean_depth_N"  : variants["normal_dp"].mean().round(1),
        "n_raw_variants": len(variants),
        "cancer_type"   : "Lung adenocarcinoma",
        "genome_build"  : "hg38",
    }])
    meta.to_csv(DATA_RAW / "sample_info.tsv", sep="\t", index=False)
    print("      Saved → data/raw/sample_info.tsv")

    print("\n── Sanity checks ──")
    print(f"  VAF (somatic SNV)  mean : {variants[variants['origin']=='somatic']['tumor_vaf'].mean():.3f}")
    print(f"  VAF (germline)     mean : {variants[variants['origin']=='germline']['tumor_vaf'].mean():.3f}")
    print(f"  VAF (artifact)     mean : {variants[variants['origin']=='artifact']['tumor_vaf'].mean():.3f}")
    print(f"  Tumor mean depth        : {variants['tumor_dp'].mean():.1f}x")
    print("\n[DONE] Data generation complete.\n")


if __name__ == "__main__":
    main()
