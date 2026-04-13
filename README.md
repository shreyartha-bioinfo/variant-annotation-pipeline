# Variant Annotation & Filtering Pipeline

**Problem:** Given raw somatic variant calls from paired tumor/normal whole-exome sequencing (WES) of a lung adenocarcinoma patient, annotate each variant with functional consequence, population frequency, pathogenicity scores, and clinical significance — then apply multi-tier filtering to identify high-confidence actionable somatic mutations.

---

## Biological Context

Whole-exome sequencing of tumor/normal pairs is a standard approach in cancer genomics. A typical variant caller (GATK Mutect2, Strelka2, VarScan2) outputs thousands of raw candidate variants. The majority are:

- **Sequencing artifacts** — low-quality bases, misaligned reads, strand bias
- **Germline polymorphisms** — inherited variants present in both tumor and normal
- **Common population variants** — high-frequency SNPs in gnomAD

The goal of this pipeline is to systematically remove noise and classify the remaining high-confidence **somatic variants** into clinical tiers following [AMP/ASCO/CAP 2017 guidelines](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5153855/).

The simulated dataset models **lung adenocarcinoma (LUAD)** biology:
- COSMIC SBS4-like mutational signature (tobacco/C>A dominant)
- 75% tumor purity
- Bimodal VAF: clonal (~0.375) and subclonal (~0.10)
- 30 cancer genes from COSMIC Cancer Gene Census

---

## Pipeline Overview

```
data/raw/variants_raw.tsv
         │
         ▼
┌──────────────────────────────┐
│ 01 · Data Generation         │  Simulate WES variant calls + metadata
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ 02 · Annotation              │  Consequence, gnomAD, CADD, SIFT,
│                              │  PolyPhen-2, ClinVar, COSMIC, hotspots
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ 03 · Filtering               │  10-step QC + germline + population
│                              │  + functional filters → Tier 1/2/3
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ 04 · Visualization           │  9 diagnostic + QC figures
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ 05 · Clinical Report         │  AMP/ASCO/CAP tier report + text summary
└──────────────────────────────┘
```

---

## Directory Structure

```
variant-annotation-pipeline/
├── run_pipeline.py                      # Master runner
├── requirements.txt
├── scripts/
│   ├── 01_generate_variants.py          # Simulate raw VCF-like variants
│   ├── 02_annotate_variants.py          # Add all annotation fields
│   ├── 03_filter_variants.py            # 10-filter cascade + tier classification
│   ├── 04_visualize.py                  # 9 diagnostic figures
│   └── 05_report.py                     # Clinical report + text summary
├── data/
│   ├── raw/
│   │   ├── variants_raw.tsv             # Simulated raw variant calls
│   │   └── sample_info.tsv             # Sample / study metadata
│   └── processed/
│       ├── gene_panel.tsv              # 30-gene cancer panel
│       └── variants_annotated.tsv      # Annotated variant table
└── results/
    ├── figures/                         # PNG plots (01–09)
    ├── tables/                          # Filtered variant TSVs + filter summary
    └── reports/                         # Clinical report + text summary
```

---

## Quick Start

```bash
pip install pandas numpy scipy matplotlib seaborn statsmodels
python run_pipeline.py
```

Run a single step:
```bash
python run_pipeline.py --only 3    # filtering only
python run_pipeline.py --step 4    # from visualization onward
```

---

## Methods Detail

### Data simulation (`01_generate_variants.py`)

| Category | Count | Description |
|----------|-------|-------------|
| Somatic SNV | 800 | True somatic mutations |
| Somatic INDEL | 150 | True somatic insertions/deletions |
| Germline | 3,000 | Heterozygous germline variants |
| Artifacts | 500 | Sequencing/alignment artifacts |

**Mutational signature:** COSMIC SBS4-like (tobacco smoke, LUAD):
`C>A (35%) > C>T (25%) > T>C (12%) > T>A (10%) > T>G (10%) > C>G (8%)`

**VAF model:**
- Somatic clonal: `N(purity/2, 0.04)` — peak ~0.375 at 75% purity
- Somatic subclonal: `Beta(2, 8) × purity/2` — right-skewed, low VAF
- Germline: `N(0.50, 0.05)` — heterozygous
- Artifact: `Uniform(0.01, 0.10)` — very low VAF

### Annotation (`02_annotate_variants.py`)

| Field | Source (real pipeline) | Simulated as |
|-------|------------------------|-------------|
| `consequence` | VEP / ANNOVAR | Rule-based with consequence priors |
| `gnomad_af` | gnomAD v3.1 VCF | Origin-dependent Beta/Uniform |
| `cadd_phred` | CADD v1.6 server | Consequence-dependent Normal |
| `sift_pred` | SIFT4G | Bernoulli on missense only |
| `polyphen_pred` | PolyPhen-2 HVAR | Multinomial on missense only |
| `clinvar_sig` | ClinVar VCF | Rule-based, cancer gene enriched |
| `in_cosmic` | COSMIC v97 | Binomial, panel gene enriched |
| `is_hotspot` | cancerhotspots.org | Exact position matching |
| `dbsnp_id` | dbSNP VCF | gnomAD AF–dependent |

### Filtering (`03_filter_variants.py`)

Ten sequential filters — a variant fails if **any** flag is set:

| ID | Filter | Threshold |
|----|--------|-----------|
| F01 | Low sequencing depth | Tumor DP < 20 or Normal DP < 15 |
| F02 | Insufficient alt reads | Tumor AD_alt < 5 |
| F03 | Low tumor VAF | Tumor VAF < 0.05 |
| F04 | Low base quality | BQ < 20 |
| F05 | Low mapping quality | MQ < 30 |
| F06 | Strand bias | SB > 0.60 |
| F07 | Likely germline | Normal VAF > 0.20 |
| F08 | Common variant | gnomAD AF > 0.01 |
| F09 | Low-freq germline | gnomAD AF > 0.001 AND not in COSMIC |
| F10 | Non-coding | Intronic/intergenic AND not in panel |

### Tier classification (`03_filter_variants.py`)

Following **AMP/ASCO/CAP 2017** somatic variant classification:

**Tier 1** — Strong clinical significance:
- ClinVar pathogenic or likely_pathogenic, OR
- Known oncogenic hotspot in gene panel, OR
- COSMIC hit + high-impact consequence (nonsense, frameshift, splice)

**Tier 2** — Potential clinical relevance:
- High-impact consequence in gene panel, OR
- Missense in gene panel with CADD ≥ 20, OR
- In-frame indel in gene panel

**Tier 3** — Uncertain significance:
- All other PASS variants

---

## Output Figures

| File | Description |
|------|-------------|
| `01_vaf_distribution.png` | Tumor VAF histograms by origin and by tier |
| `02_variant_types.png` | SNV/INDEL composition before/after filtering |
| `03_consequence_landscape.png` | Functional consequence counts pre/post filter |
| `04_titv_spectrum.png` | Ti/Tv ratio + 6-class SBS substitution spectrum |
| `05_cadd_distribution.png` | CADD PHRED score violin by tier |
| `06_filtering_funnel.png` | Variant count at each filter step |
| `07_tier_by_gene.png` | Tier 1/2/3 breakdown for top 15 genes |
| `08_gnomad_vs_vaf.png` | gnomAD AF vs tumor VAF (germline check) |
| `09_clinical_overlap.png` | Tier 1 evidence sources (ClinVar / COSMIC / hotspot) |

---

## Output Tables

| File | Description |
|------|-------------|
| `variants_filtered.tsv` | All variants with FILTER_STATUS, tier, and all annotation fields |
| `variants_tier1.tsv` | Tier 1 high-confidence somatic variants |
| `variants_tier2.tsv` | Tier 2 potentially relevant variants |
| `variants_tier3.tsv` | Tier 3 VUS variants |
| `filter_summary.tsv` | Per-filter pass/fail counts |
| `clinical_variant_report.tsv` | Clinical-formatted Tier 1+2 report |

---

## Real-World Equivalent Tools

| This pipeline | Production tools |
|--------------|-----------------|
| Rule-based consequence | VEP, ANNOVAR, SnpEff |
| Simulated gnomAD AF | gnomAD VCF / API |
| CADD-like scoring | CADD, REVEL, SpliceAI |
| ClinVar annotation | ClinVar VCF download |
| COSMIC lookup | COSMIC VCF / API |
| Hotspot annotation | cancerhotspots.org, OncoKB |
| Overall pipeline | GATK Best Practices, vcf2maf, Funcotator |

---

## References

1. **AMP/ASCO/CAP Guidelines**: Li MM et al. (2017). Standards and guidelines for the interpretation and reporting of sequence variants in cancer. *J Mol Diagn* 19:4–23.
2. **CADD**: Rentzsch P et al. (2019). CADD: predicting the deleteriousness of variants throughout the human genome. *NAR* 47:D886–D894.
3. **gnomAD**: Karczewski KJ et al. (2020). The mutational constraint spectrum quantified from variation in 141,456 humans. *Nature* 581:434–443.
4. **COSMIC**: Tate JG et al. (2019). COSMIC: the Catalogue Of Somatic Mutations In Cancer. *NAR* 47:D941–D947.
5. **VEP**: McLaren W et al. (2016). The Ensembl Variant Effect Predictor. *Genome Biology* 17:122.
6. **Mutect2**: Benjamin D et al. (2019). Calling Somatic SNVs and Indels with Mutect2. *bioRxiv*.
