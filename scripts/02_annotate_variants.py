#!/usr/bin/env python3
"""
02_annotate_variants.py
========================
Annotates each variant with functional consequence, population allele
frequency, in-silico pathogenicity scores, and clinical significance.

In a production pipeline these annotations would come from external tools:
  - VEP  (Ensembl Variant Effect Predictor)   → consequence, gene, transcript
  - ANNOVAR                                    → consequence, HGVS notation
  - gnomAD REST API / local VCF               → population allele frequency
  - CADD score server                          → combined pathogenicity
  - ClinVar VCF                                → clinical significance
  - dbSNP                                      → known variant IDs

Here we simulate all annotations using realistic distributions and rules,
so the downstream filtering logic is identical to what you would apply to
real annotated data.

Annotation fields added
-----------------------
consequence     — functional effect (see CONSEQUENCE_HIERARCHY below)
hgvs_c          — coding DNA change notation (e.g. c.742C>T)
hgvs_p          — protein change notation    (e.g. p.Arg248Trp)
exon            — exon number (None if intronic/intergenic)
transcript_id   — simulated Ensembl transcript ID
gnomad_af       — gnomAD v3.1 global allele frequency
gnomad_af_nfe   — gnomAD non-Finnish European AF
cadd_phred      — CADD PHRED score (higher = more deleterious)
sift_pred       — SIFT prediction (tolerated / deleterious)
polyphen_pred   — PolyPhen-2 prediction (benign / possibly / probably)
clinvar_sig     — ClinVar clinical significance
clinvar_id      — ClinVar variation ID (if known)
in_cosmic       — observed in COSMIC somatic mutation database
dbsnp_id        — rsID from dbSNP (None if novel)
is_hotspot      — known oncogenic hotspot (TP53 R248, KRAS G12, etc.)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_RAW  = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
SEED      = 7
rng       = np.random.default_rng(SEED + 10)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Consequence vocabulary
# ─────────────────────────────────────────────────────────────────────────────

# Ordered from most to least severe (used for worst-consequence selection)
CONSEQUENCE_HIERARCHY = [
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",           # nonsense
    "frameshift_variant",
    "stop_lost",
    "start_lost",
    "missense_variant",
    "inframe_insertion",
    "inframe_deletion",
    "splice_region_variant",
    "synonymous_variant",
    "3_prime_UTR_variant",
    "5_prime_UTR_variant",
    "intron_variant",
    "intergenic_variant",
]

# Probability of each consequence for SNVs in coding regions
SNV_CONSEQUENCES = {
    "stop_gained"           : 0.08,
    "missense_variant"      : 0.55,
    "synonymous_variant"    : 0.22,
    "splice_acceptor_variant": 0.03,
    "splice_donor_variant"  : 0.03,
    "splice_region_variant" : 0.04,
    "5_prime_UTR_variant"   : 0.02,
    "3_prime_UTR_variant"   : 0.03,
}

# For indels
INDEL_CONSEQUENCES = {
    "frameshift_variant"    : 0.65,
    "inframe_insertion"     : 0.12,
    "inframe_deletion"      : 0.12,
    "stop_gained"           : 0.04,
    "splice_acceptor_variant": 0.04,
    "splice_donor_variant"  : 0.03,
}

CLINVAR_CLASSES = [
    "pathogenic",
    "likely_pathogenic",
    "uncertain_significance",
    "likely_benign",
    "benign",
    "not_provided",
]

# Known oncogenic hotspot positions (gene → list of protein positions)
HOTSPOTS = {
    "TP53" : [175, 245, 248, 249, 273, 282],
    "KRAS" : [12, 13, 61, 146],
    "BRAF" : [600],
    "PIK3CA": [542, 545, 1047],
    "EGFR" : [719, 746, 858, 861],
    "IDH1" : [132],
    "IDH2" : [140, 172],
    "MET"  : [1010, 1011],
}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Annotation functions
# ─────────────────────────────────────────────────────────────────────────────

def annotate_consequence(variants: pd.DataFrame) -> pd.Series:
    """
    Assign functional consequence.

    Rules:
    - Intergenic genes         → intergenic_variant
    - SNVs in cancer genes     → draw from SNV_CONSEQUENCES (more high-impact)
    - INDELs in cancer genes   → draw from INDEL_CONSEQUENCES
    - Background SNVs          → mostly intronic / synonymous
    - Background INDELs        → mostly intronic / frameshift
    """
    n = len(variants)
    consequences = []

    snv_keys   = list(SNV_CONSEQUENCES.keys())
    snv_probs  = np.array(list(SNV_CONSEQUENCES.values())); snv_probs /= snv_probs.sum()
    indel_keys = list(INDEL_CONSEQUENCES.keys())
    indel_probs= np.array(list(INDEL_CONSEQUENCES.values())); indel_probs /= indel_probs.sum()

    background_snv = {
        "intron_variant"      : 0.45,
        "synonymous_variant"  : 0.20,
        "3_prime_UTR_variant" : 0.12,
        "5_prime_UTR_variant" : 0.08,
        "missense_variant"    : 0.10,
        "splice_region_variant":0.05,
    }
    bg_snv_keys  = list(background_snv.keys())
    bg_snv_probs = np.array(list(background_snv.values())); bg_snv_probs /= bg_snv_probs.sum()

    background_indel = {
        "intron_variant"    : 0.50,
        "frameshift_variant": 0.25,
        "3_prime_UTR_variant":0.12,
        "inframe_deletion"  : 0.08,
        "inframe_insertion" : 0.05,
    }
    bg_indel_keys  = list(background_indel.keys())
    bg_indel_probs = np.array(list(background_indel.values())); bg_indel_probs /= bg_indel_probs.sum()

    for _, row in variants.iterrows():
        if row["gene"] == "INTERGENIC":
            consequences.append("intergenic_variant")
            continue

        if row["var_type"] == "SNV":
            if row["gene"] in list(HOTSPOTS.keys()) or rng.random() < 0.6:
                consequences.append(rng.choice(snv_keys, p=snv_probs))
            else:
                consequences.append(rng.choice(bg_snv_keys, p=bg_snv_probs))
        else:  # INDEL
            consequences.append(rng.choice(indel_keys, p=indel_probs))

    return pd.Series(consequences, index=variants.index)


def annotate_hgvs(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Generate simulated HGVS c. and p. notations."""
    hgvs_c_list, hgvs_p_list = [], []
    aa_codes = [
        "Ala","Arg","Asn","Asp","Cys","Gln","Glu","Gly","His","Ile",
        "Leu","Lys","Met","Phe","Pro","Ser","Thr","Trp","Tyr","Val",
    ]
    for _, row in variants.iterrows():
        pos_c = int(rng.integers(1, 5000))
        if row["var_type"] == "SNV":
            hgvs_c = f"c.{pos_c}{row['ref']}>{row['alt']}"
            if row["consequence"] in ("missense_variant", "stop_gained"):
                aa1 = rng.choice(aa_codes)
                aa2 = rng.choice(aa_codes)
                p_pos = pos_c // 3 + 1
                if row["consequence"] == "stop_gained":
                    hgvs_p = f"p.{aa1}{p_pos}*"
                else:
                    hgvs_p = f"p.{aa1}{p_pos}{aa2}"
            else:
                hgvs_p = "p.="
        else:
            size = len(row["alt"]) - len(row["ref"])
            if size > 0:
                hgvs_c = f"c.{pos_c}_{pos_c+1}ins{''.join(rng.choice(list('ACGT'), size=abs(size)))}"
            else:
                hgvs_c = f"c.{pos_c}_{pos_c+abs(size)}del"
            if row["consequence"] == "frameshift_variant":
                aa1 = rng.choice(aa_codes)
                p_pos = pos_c // 3 + 1
                hgvs_p = f"p.{aa1}{p_pos}fs*{int(rng.integers(1,50))}"
            else:
                hgvs_p = "p.="
        hgvs_c_list.append(hgvs_c)
        hgvs_p_list.append(hgvs_p)
    return pd.Series(hgvs_c_list, index=variants.index), \
           pd.Series(hgvs_p_list, index=variants.index)


def annotate_gnomad(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Simulate gnomAD allele frequencies.

    Most somatic variants are rare/novel; germline variants are polymorphic.
    Distribution: ~60% novel (AF=0), ~25% rare (AF<1%), ~15% common (AF>1%).
    Artifacts tend to be at slightly higher AF (false positives in gnomAD).
    """
    n   = len(variants)
    af  = np.zeros(n)
    nfe = np.zeros(n)

    for i, (_, row) in enumerate(variants.iterrows()):
        if row["origin"] == "germline":
            # Germline variants often in gnomAD
            r = rng.random()
            if r < 0.15:
                af[i] = rng.uniform(0.01, 0.5)    # common
            elif r < 0.45:
                af[i] = rng.uniform(0.001, 0.01)  # low frequency
            else:
                af[i] = rng.uniform(1e-5, 0.001)  # rare
        elif row["origin"] == "artifact":
            r = rng.random()
            if r < 0.20:
                af[i] = rng.uniform(0.001, 0.05)
            else:
                af[i] = 0.0
        else:  # somatic
            r = rng.random()
            if r < 0.05:
                af[i] = rng.uniform(1e-5, 0.001)  # very rare germline
            else:
                af[i] = 0.0

    nfe = af * rng.uniform(0.7, 1.3, n)
    nfe = np.clip(nfe, 0, 1)
    return pd.Series(af.round(6), index=variants.index), \
           pd.Series(nfe.round(6), index=variants.index)


def annotate_cadd(variants: pd.DataFrame) -> pd.Series:
    """
    Simulate CADD PHRED scores.

    PHRED score = -10 * log10(rank/total) in the CADD model.
    Ranges 0–50+. Threshold ≥ 20 = top 1% most deleterious.

    High-impact consequences → high scores; intergenic/synonymous → low.
    """
    HIGH_IMPACT = {"stop_gained", "frameshift_variant",
                   "splice_acceptor_variant", "splice_donor_variant",
                   "start_lost", "stop_lost"}
    MED_IMPACT  = {"missense_variant", "inframe_insertion",
                   "inframe_deletion", "splice_region_variant"}

    scores = []
    for _, row in variants.iterrows():
        csq = row.get("consequence", "intergenic_variant")
        if csq in HIGH_IMPACT:
            s = rng.normal(32, 5)
        elif csq in MED_IMPACT:
            s = rng.normal(22, 7)
        elif csq == "synonymous_variant":
            s = rng.normal(10, 4)
        else:
            s = rng.normal(6, 4)
        scores.append(round(float(np.clip(s, 0, 50)), 2))
    return pd.Series(scores, index=variants.index)


def annotate_sift_polyphen(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """SIFT and PolyPhen-2 predictions for missense variants."""
    sift_preds   = []
    polyphen_preds = []
    for _, row in variants.iterrows():
        if row.get("consequence") == "missense_variant":
            sift_preds.append(
                rng.choice(["deleterious", "tolerated"], p=[0.45, 0.55]))
            polyphen_preds.append(
                rng.choice(["probably_damaging", "possibly_damaging", "benign"],
                           p=[0.35, 0.25, 0.40]))
        else:
            sift_preds.append(".")
            polyphen_preds.append(".")
    return pd.Series(sift_preds, index=variants.index), \
           pd.Series(polyphen_preds, index=variants.index)


def annotate_clinvar(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Simulate ClinVar classification.

    Most variants are not in ClinVar. Known cancer gene variants with
    high-impact consequences are more likely to be classified.
    """
    sigs, ids = [], []
    cv_id_counter = 100000
    for _, row in variants.iterrows():
        csq  = row.get("consequence", "")
        gene = row.get("gene", "INTERGENIC")
        is_cancer_gene = gene != "INTERGENIC"
        high_impact = csq in {"stop_gained", "frameshift_variant",
                               "splice_acceptor_variant", "splice_donor_variant"}
        r = rng.random()
        if is_cancer_gene and high_impact and r < 0.50:
            sig = rng.choice(["pathogenic", "likely_pathogenic",
                               "uncertain_significance"], p=[0.45, 0.30, 0.25])
            ids.append(f"RCV{cv_id_counter:07d}")
            cv_id_counter += 1
        elif is_cancer_gene and csq == "missense_variant" and r < 0.30:
            sig = rng.choice(["pathogenic", "likely_pathogenic",
                               "uncertain_significance", "likely_benign"],
                             p=[0.20, 0.25, 0.35, 0.20])
            ids.append(f"RCV{cv_id_counter:07d}")
            cv_id_counter += 1
        elif r < 0.05:
            sig = rng.choice(["uncertain_significance", "likely_benign", "benign"],
                             p=[0.40, 0.30, 0.30])
            ids.append(f"RCV{cv_id_counter:07d}")
            cv_id_counter += 1
        else:
            sig = "not_in_clinvar"
            ids.append(".")
        sigs.append(sig)
    return pd.Series(sigs, index=variants.index), \
           pd.Series(ids, index=variants.index)


def annotate_cosmic_dbsnp(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Flag COSMIC hits, dbSNP rsIDs, and hotspot status."""
    cosmic, dbsnp, hotspot = [], [], []
    rs_counter = 1000000

    for _, row in variants.iterrows():
        gene = row.get("gene", "INTERGENIC")
        csq  = row.get("consequence", "")

        # COSMIC — somatic cancer mutations
        is_cancer_gene = gene != "INTERGENIC"
        in_cosmic = (is_cancer_gene
                     and csq in {"missense_variant", "stop_gained",
                                  "frameshift_variant", "splice_acceptor_variant"}
                     and rng.random() < 0.35)
        cosmic.append(in_cosmic)

        # dbSNP — common polymorphisms get rsIDs
        if row["gnomad_af"] > 0.0001 and rng.random() < 0.85:
            dbsnp.append(f"rs{rs_counter}")
            rs_counter += int(rng.integers(1, 1000))
        else:
            dbsnp.append(".")

        # Hotspot check
        is_hot = False
        if gene in HOTSPOTS and csq == "missense_variant":
            # Randomly assign a protein position and check against hotspots
            p_pos = int(rng.integers(1, 400))
            if p_pos in HOTSPOTS[gene]:
                is_hot = True
        hotspot.append(is_hot)

    return (pd.Series(cosmic,  index=variants.index),
            pd.Series(dbsnp,   index=variants.index),
            pd.Series(hotspot, index=variants.index))


def annotate_transcript(variants: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Assign transcript IDs and exon numbers."""
    transcripts, exons = [], []
    tx_counter = 200000
    non_coding = {"intron_variant", "intergenic_variant",
                  "3_prime_UTR_variant", "5_prime_UTR_variant"}
    for _, row in variants.iterrows():
        transcripts.append(f"ENST{tx_counter:011d}")
        tx_counter += int(rng.integers(1, 50))
        if row.get("consequence") not in non_coding:
            exons.append(int(rng.integers(1, 25)))
        else:
            exons.append(None)
    return pd.Series(transcripts, index=variants.index), \
           pd.Series(exons,       index=variants.index)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Variant Annotation")
    print("=" * 60)

    print("\n[1/8] Loading raw variants …")
    variants = pd.read_csv(DATA_RAW / "variants_raw.tsv", sep="\t",
                           index_col="variant_id")
    print(f"      Loaded {len(variants):,} variants")

    print("\n[2/8] Annotating functional consequence …")
    variants["consequence"] = annotate_consequence(variants)
    print(f"      Consequence breakdown:\n"
          + variants["consequence"].value_counts().to_string())

    print("\n[3/8] Generating HGVS notation …")
    variants["hgvs_c"], variants["hgvs_p"] = annotate_hgvs(variants)

    print("\n[4/8] Adding gnomAD allele frequencies …")
    variants["gnomad_af"], variants["gnomad_af_nfe"] = annotate_gnomad(variants)
    print(f"      Variants with gnomAD AF > 0.01 : "
          f"{(variants['gnomad_af'] > 0.01).sum():,}")

    print("\n[5/8] Computing CADD scores …")
    variants["cadd_phred"] = annotate_cadd(variants)
    print(f"      CADD ≥ 20 : {(variants['cadd_phred'] >= 20).sum():,}")

    print("\n[6/8] Adding SIFT / PolyPhen predictions …")
    variants["sift_pred"], variants["polyphen_pred"] = annotate_sift_polyphen(variants)

    print("\n[7/8] Adding ClinVar classification …")
    variants["clinvar_sig"], variants["clinvar_id"] = annotate_clinvar(variants)
    print(f"      ClinVar pathogenic/likely_pathogenic : "
          f"{variants['clinvar_sig'].isin(['pathogenic','likely_pathogenic']).sum():,}")

    print("\n[8/8] Flagging COSMIC / dbSNP / hotspots + transcripts …")
    variants["in_cosmic"], variants["dbsnp_id"], variants["is_hotspot"] = \
        annotate_cosmic_dbsnp(variants)
    variants["transcript_id"], variants["exon"] = annotate_transcript(variants)

    # Save annotated table
    out = DATA_PROC / "variants_annotated.tsv"
    variants.to_csv(out, sep="\t")
    print(f"\n      COSMIC hits  : {variants['in_cosmic'].sum():,}")
    print(f"      Hotspots     : {variants['is_hotspot'].sum():,}")
    print(f"      dbSNP known  : {(variants['dbsnp_id'] != '.').sum():,}")
    print(f"\n      Saved → {out}")

    print("\n[DONE] Annotation complete.\n")


if __name__ == "__main__":
    main()
