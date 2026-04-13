#!/usr/bin/env python3
"""
04_visualize.py
===============
Generates all figures for the variant annotation and filtering pipeline.

Figure inventory
----------------
01  VAF distribution         — tumor VAF histogram split by origin / tier
02  Variant type breakdown   — SNV vs INDEL donut chart pre/post filter
03  Consequence landscape    — stacked bar of functional consequences
04  Ti/Tv ratio              — transitions vs transversions
05  Mutational signatures    — SBS contribution (COSMIC SBS style)
06  CADD score distribution  — CADD by tier, with score thresholds
07  Filtering funnel         — waterfall showing variant count at each step
08  Tier breakdown           — stacked bar of tier 1/2/3 by gene (top 15)
09  Clinical classification  — ClinVar / COSMIC / hotspot overlap (UpSet-like)
10  gnomAD AF vs VAF         — scatter to visualise germline contamination

All saved to results/figures/ as PNG at 150 dpi.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGS   = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)

TIER_PALETTE  = {"Tier1": "#D62728", "Tier2": "#FF7F0E",
                 "Tier3": "#2CA02C", "FAIL":  "#AAAAAA"}
ORIGIN_PALETTE = {"somatic": "#E63946", "germline": "#457B9D",
                  "artifact": "#B2BABB"}
CSQ_COLORS = {
    "stop_gained"           : "#C0392B",
    "frameshift_variant"    : "#E74C3C",
    "splice_acceptor_variant":"#9B59B6",
    "splice_donor_variant"  : "#8E44AD",
    "missense_variant"      : "#E67E22",
    "inframe_insertion"     : "#F39C12",
    "inframe_deletion"      : "#F1C40F",
    "splice_region_variant" : "#2ECC71",
    "synonymous_variant"    : "#3498DB",
    "intron_variant"        : "#BDC3C7",
    "intergenic_variant"    : "#95A5A6",
    "5_prime_UTR_variant"   : "#1ABC9C",
    "3_prime_UTR_variant"   : "#16A085",
    "start_lost"            : "#7F8C8D",
    "stop_lost"             : "#717D7E",
}


def load_data():
    variants = pd.read_csv(TABLES / "variants_filtered.tsv",
                           sep="\t", index_col="variant_id")
    summary  = pd.read_csv(TABLES / "filter_summary.tsv", sep="\t")
    return variants, summary


# ─────────────────────────────────────────────────────────────────────────────

def plot_vaf_distribution(df: pd.DataFrame, out: Path):
    """VAF histogram: tumor VAF split by tier."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: by origin (ground truth)
    for origin, grp in df.groupby("origin"):
        axes[0].hist(grp["tumor_vaf"], bins=60, alpha=0.55,
                     label=origin, color=ORIGIN_PALETTE[origin], density=True)
    axes[0].set_xlabel("Tumor VAF", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("VAF distribution by variant origin", fontsize=13, fontweight="bold")
    axes[0].legend(frameon=False)
    axes[0].axvline(0.05, color="black", lw=1.2, ls="--", label="VAF=0.05")

    # Right: PASS variants only, coloured by tier
    pass_df = df[df["filter_status"] == "PASS"]
    for tier in ["Tier1", "Tier2", "Tier3"]:
        sub = pass_df[pass_df["tier"] == tier]
        axes[1].hist(sub["tumor_vaf"], bins=40, alpha=0.65,
                     label=tier, color=TIER_PALETTE[tier], density=True)
    axes[1].set_xlabel("Tumor VAF", fontsize=12)
    axes[1].set_ylabel("Density", fontsize=12)
    axes[1].set_title("VAF distribution (PASS variants, by tier)", fontsize=13, fontweight="bold")
    axes[1].legend(frameon=False)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_variant_types(df: pd.DataFrame, out: Path):
    """Donut charts: variant type composition before and after filtering."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, label, sub in [
        (axes[0], "All variants",  df),
        (axes[1], "PASS variants", df[df["filter_status"] == "PASS"]),
    ]:
        counts = sub["var_type"].value_counts()
        colours = ["#E63946", "#457B9D", "#2CA02C", "#F39C12"][:len(counts)]
        wedges, texts, autotexts = ax.pie(
            counts.values, labels=counts.index,
            colors=colours, autopct="%1.1f%%",
            pctdistance=0.75, startangle=90,
            wedgeprops=dict(width=0.45, edgecolor="white"),
        )
        for t in autotexts:
            t.set_fontsize(9)
        ax.set_title(f"{label}\n(n={len(sub):,})", fontsize=12, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_consequence_landscape(df: pd.DataFrame, out: Path):
    """Stacked horizontal bar of consequences, pre vs post filter."""
    csq_order = [
        "stop_gained", "frameshift_variant",
        "splice_acceptor_variant", "splice_donor_variant",
        "missense_variant", "inframe_insertion", "inframe_deletion",
        "splice_region_variant", "synonymous_variant",
        "intron_variant", "intergenic_variant",
        "5_prime_UTR_variant", "3_prime_UTR_variant",
    ]

    all_csq  = df["consequence"].value_counts().reindex(csq_order, fill_value=0)
    pass_csq = df[df["filter_status"]=="PASS"]["consequence"].value_counts().reindex(csq_order, fill_value=0)

    fig, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(csq_order))
    ax.barh(y - 0.2, all_csq.values,  height=0.35,
            color=[CSQ_COLORS.get(c, "#999") for c in csq_order],
            alpha=0.5, label="All variants")
    ax.barh(y + 0.2, pass_csq.values, height=0.35,
            color=[CSQ_COLORS.get(c, "#999") for c in csq_order],
            alpha=1.0, label="PASS variants")
    ax.set_yticks(y)
    ax.set_yticklabels(csq_order, fontsize=9)
    ax.set_xlabel("Number of variants", fontsize=12)
    ax.set_title("Functional consequence landscape", fontsize=13, fontweight="bold")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_titv(df: pd.DataFrame, out: Path):
    """
    Transition / Transversion ratio plot.
    Only applies to SNVs. Ti: A>G, G>A, C>T, T>C. Tv: everything else.
    """
    snvs = df[(df["var_type"] == "SNV") & (df["filter_status"] == "PASS")].copy()
    # Normalise to pyrimidine context
    def classify_titv(ref, alt):
        ti_pairs = {("A","G"),("G","A"),("C","T"),("T","C")}
        if (ref, alt) in ti_pairs:
            return "Transition"
        return "Transversion"

    snvs["titv"] = snvs.apply(lambda r: classify_titv(r["ref"], r["alt"]), axis=1)

    # SBS-style 6-class substitution
    def sub_class(ref, alt):
        pyrimidine = {"C","T"}
        if ref not in pyrimidine:
            ref = {"A":"T","T":"A","G":"C","C":"G"}[ref]
            alt = {"A":"T","T":"A","G":"C","C":"G"}[alt]
        return f"{ref}>{alt}"

    snvs["sub"] = snvs.apply(lambda r: sub_class(r["ref"], r["alt"]), axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Ti/Tv counts
    titv_counts = snvs["titv"].value_counts()
    ti_tv_ratio = titv_counts.get("Transition",0) / max(titv_counts.get("Transversion",1), 1)
    colours = ["#E63946", "#457B9D"]
    axes[0].bar(titv_counts.index, titv_counts.values, color=colours, edgecolor="white")
    axes[0].set_title(f"Ti/Tv ratio = {ti_tv_ratio:.2f}", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Count", fontsize=12)
    for i, (k, v) in enumerate(titv_counts.items()):
        axes[0].text(i, v + 2, str(v), ha="center", fontsize=10)

    # 6-class substitution spectrum
    sub_counts = snvs["sub"].value_counts().reindex(
        ["C>A","C>G","C>T","T>A","T>C","T>G"], fill_value=0)
    sub_colors = ["#62B3E0","#000000","#E62725","#CBCACB","#A1CE63","#EDC8C5"]
    axes[1].bar(sub_counts.index, sub_counts.values, color=sub_colors, edgecolor="white")
    axes[1].set_title("SBS substitution spectrum (PASS SNVs)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].set_xlabel("Substitution class", fontsize=12)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_cadd_distribution(df: pd.DataFrame, out: Path):
    """CADD PHRED score violin by tier."""
    pass_df = df[df["filter_status"] == "PASS"].copy()

    fig, ax = plt.subplots(figsize=(9, 5))
    tier_order = ["Tier1", "Tier2", "Tier3"]
    data_by_tier = [pass_df[pass_df["tier"] == t]["cadd_phred"].dropna()
                    for t in tier_order]
    parts = ax.violinplot(data_by_tier, positions=range(len(tier_order)),
                          showmedians=True, showextrema=True)
    for pc, tier in zip(parts["bodies"], tier_order):
        pc.set_facecolor(TIER_PALETTE[tier])
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("black")
    parts["cbars"].set_color("black")
    parts["cmaxes"].set_color("black")
    parts["cmins"].set_color("black")

    ax.axhline(20, color="grey", lw=1.5, ls="--", label="CADD ≥ 20")
    ax.axhline(30, color="orange", lw=1.2, ls="--", label="CADD ≥ 30")
    ax.set_xticks(range(len(tier_order)))
    ax.set_xticklabels(tier_order, fontsize=11)
    ax.set_ylabel("CADD PHRED score", fontsize=12)
    ax.set_title("CADD score distribution by tier", fontsize=13, fontweight="bold")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_filtering_funnel(summary: pd.DataFrame, df: pd.DataFrame, out: Path):
    """
    Waterfall / funnel chart showing how many variants remain after
    each filter is applied cumulatively.
    """
    # Simulate cumulative filtering in filter order
    filter_order = ["F01","F02","F03","F04","F05","F06",
                    "F07","F08","F09","F10"]
    filter_labels = [
        "F01 Low depth", "F02 Alt support", "F03 Low VAF",
        "F04 Base qual", "F05 Map qual", "F06 Strand bias",
        "F07 Germline", "F08 Common var", "F09 Low-freq germ",
        "F10 Non-coding",
    ]

    remaining = [len(df)]
    mask = pd.Series([True] * len(df), index=df.index)
    for filt in filter_order:
        col = f"flag_{filt}"
        if col in df.columns:
            mask = mask & ~df[col]
        remaining.append(mask.sum())

    labels = ["Raw"] + filter_labels
    counts = remaining

    fig, ax = plt.subplots(figsize=(13, 5))
    colours = ["#457B9D"] + ["#E63946" if counts[i] < counts[i-1] else "#2CA02C"
                              for i in range(1, len(counts))]
    bars = ax.bar(range(len(labels)), counts, color=colours, edgecolor="white")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Variants remaining", fontsize=12)
    ax.set_title("Variant filtering funnel", fontsize=13, fontweight="bold")
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f"{n:,}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_tier_by_gene(df: pd.DataFrame, out: Path):
    """Stacked bar: Tier 1/2/3 counts per cancer gene (top 15 by total)."""
    pass_panel = df[(df["filter_status"] == "PASS") &
                    (df["gene"] != "INTERGENIC")]
    gene_tier = (pass_panel.groupby(["gene", "tier"])
                            .size().unstack(fill_value=0))
    for t in ["Tier1","Tier2","Tier3"]:
        if t not in gene_tier.columns:
            gene_tier[t] = 0
    gene_tier = gene_tier[["Tier1","Tier2","Tier3"]]
    gene_tier["total"] = gene_tier.sum(axis=1)
    gene_tier = gene_tier.nlargest(15, "total").drop(columns="total")

    fig, ax = plt.subplots(figsize=(12, 5))
    gene_tier.plot(kind="bar", stacked=True, ax=ax,
                   color=[TIER_PALETTE[t] for t in gene_tier.columns],
                   edgecolor="white")
    ax.set_xlabel("Gene", fontsize=12)
    ax.set_ylabel("Variants (PASS)", fontsize=12)
    ax.set_title("PASS variant tier breakdown — top 15 cancer genes",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_gnomad_vs_vaf(df: pd.DataFrame, out: Path):
    """
    Scatter: gnomAD AF (x) vs tumor VAF (y).
    Used to identify germline contamination: germline variants cluster at
    VAF ~0.5 AND gnomAD AF > 0.

    Colour by origin (ground truth) and mark filter status.
    """
    # Subsample for readability
    sub = df.sample(min(3000, len(df)), random_state=42)
    sub_plot = sub[sub["gnomad_af"] > 0]   # only show variants in gnomAD

    fig, ax = plt.subplots(figsize=(9, 6))
    for origin in ["somatic", "germline", "artifact"]:
        grp = sub_plot[sub_plot["origin"] == origin]
        ax.scatter(grp["gnomad_af"], grp["tumor_vaf"],
                   alpha=0.4, s=12, label=origin,
                   color=ORIGIN_PALETTE[origin])

    ax.axhline(0.20, color="grey", lw=1.2, ls="--", label="normal VAF=0.20 threshold")
    ax.axvline(0.01, color="black", lw=1.2, ls="--", label="gnomAD AF=0.01 threshold")
    ax.set_xscale("log")
    ax.set_xlabel("gnomAD allele frequency (log scale)", fontsize=12)
    ax.set_ylabel("Tumor VAF", fontsize=12)
    ax.set_title("gnomAD AF vs Tumor VAF\n(variants in gnomAD, n=subsample)",
                 fontsize=13, fontweight="bold")
    ax.legend(markerscale=2, frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


def plot_clinical_overlap(df: pd.DataFrame, out: Path):
    """
    Bar chart showing Tier 1 variants broken down by evidence type:
    ClinVar P/LP, COSMIC, hotspot, and combinations.
    """
    t1 = df[df["tier"] == "Tier1"].copy()
    if len(t1) == 0:
        print(f"      (No Tier1 variants — skipping clinical overlap plot)")
        return

    t1["is_clinvar_plp"] = t1["clinvar_sig"].isin(["pathogenic","likely_pathogenic"])
    t1["is_cosmic"]      = t1["in_cosmic"]
    t1["is_hotspot"]     = t1["is_hotspot"]

    cats = {
        "ClinVar P/LP only"        : (t1["is_clinvar_plp"] & ~t1["is_cosmic"] & ~t1["is_hotspot"]).sum(),
        "COSMIC only"              : (~t1["is_clinvar_plp"] & t1["is_cosmic"] & ~t1["is_hotspot"]).sum(),
        "Hotspot only"             : (~t1["is_clinvar_plp"] & ~t1["is_cosmic"] & t1["is_hotspot"]).sum(),
        "ClinVar + COSMIC"         : (t1["is_clinvar_plp"] & t1["is_cosmic"] & ~t1["is_hotspot"]).sum(),
        "ClinVar + Hotspot"        : (t1["is_clinvar_plp"] & ~t1["is_cosmic"] & t1["is_hotspot"]).sum(),
        "COSMIC + Hotspot"         : (~t1["is_clinvar_plp"] & t1["is_cosmic"] & t1["is_hotspot"]).sum(),
        "All three"                : (t1["is_clinvar_plp"] & t1["is_cosmic"] & t1["is_hotspot"]).sum(),
    }
    cats = {k: v for k, v in cats.items() if v > 0}

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(list(cats.keys()), list(cats.values()),
            color="#D62728", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Number of Tier 1 variants", fontsize=12)
    ax.set_title("Tier 1 variant evidence breakdown\n(ClinVar P/LP, COSMIC, Hotspot)",
                 fontsize=13, fontweight="bold")
    for i, (k, v) in enumerate(cats.items()):
        ax.text(v + 0.1, i, str(v), va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(" Visualization")
    print("=" * 60)

    print("\n[1/1] Loading data …")
    variants, summary = load_data()
    print(f"      Loaded {len(variants):,} variants")

    print("\nGenerating figures …")
    plot_vaf_distribution(variants,             FIGS / "01_vaf_distribution.png")
    plot_variant_types(variants,                FIGS / "02_variant_types.png")
    plot_consequence_landscape(variants,        FIGS / "03_consequence_landscape.png")
    plot_titv(variants,                         FIGS / "04_titv_spectrum.png")
    plot_cadd_distribution(variants,            FIGS / "05_cadd_distribution.png")
    plot_filtering_funnel(summary, variants,    FIGS / "06_filtering_funnel.png")
    plot_tier_by_gene(variants,                 FIGS / "07_tier_by_gene.png")
    plot_gnomad_vs_vaf(variants,                FIGS / "08_gnomad_vs_vaf.png")
    plot_clinical_overlap(variants,             FIGS / "09_clinical_overlap.png")

    print("\n[DONE] Visualization complete.\n")


if __name__ == "__main__":
    main()
