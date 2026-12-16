#!/usr/bin/env python3
"""Clustered ANI heatmap for one species/antibiotic pair, with colour bars for
the recoded phenotype, the binned MIC and the CAMDA dataset split. No tick
labels: everything is read from the colour bars.

The ANI scale is fixed (VMIN-100) so heatmaps of different species are
directly comparable.

Usage:
    python3 05-plot-ani-heatmap.py <out_dir> "<title>" [vmin] [cmap] [suffix]

Reads  <out_dir>/ani-matrix.csv and labels.tsv
Writes <out_dir>/ani-heatmap.png|pdf, ani-matrix.tsv, ani-group-summary.tsv
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

out_dir, title = sys.argv[1], sys.argv[2]
VMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 97.0
# A colour family other than the phenotype bar's, so the two do not blur together
CMAP = sys.argv[4] if len(sys.argv) > 4 else "rocket_r"
SUFFIX = sys.argv[5] if len(sys.argv) > 5 else ""

MIC_ORDER = ["(0.0, 0.09]", "(0.09, 0.188]", "(0.188, 0.375]", "(0.375, 0.75]",
             "(0.75, 1.5]", "(1.5, 3.0]", "(3.0, 6.0]", "(6.0, 12.0]",
             "(12.0, 24.0]", "(24.0, 48.0]", "(48.0, 1024.0]"]
# Colour bars to draw, innermost last. Add "Dataset" to bring back the
# train/test/balance bar: it is still built below, just not plotted.
BARS = ["MIC", "Phenotype"]

NA_GREY = "#C8C8C8"
# Same pair used in the group's genus figures (viridis endpoints, colourblind safe)
PHENO_COLORS = {"resistant": "#453781", "susceptible": "#35B779", "NA": NA_GREY}
# Dataset split, collapsed to its role; balance-only kept apart
DATASET_COLORS = {"train": "#D95F02", "test": "#7570B3", "train+test": "#1B9E77",
                  "balance": "#E7D4A6", "other": NA_GREY}


def dataset_role(s):
    """Collapse 'c25_train c25_balance' etc. to a role, dropping the edition."""
    parts = {p.split("_", 1)[-1] for p in str(s).split()}
    has_tr, has_te = "train" in parts, "test" in parts
    if has_tr and has_te:
        return "train+test"
    if has_tr:
        return "train"
    if has_te:
        return "test"
    if "balance" in parts:
        return "balance"
    return "other"

# sourmash compare --ani --csv: square matrix, header = signature names
ani = pd.read_csv(f"{out_dir}/ani-matrix.csv")
ani.index = ani.columns
ani = ani * 100
ani.to_csv(f"{out_dir}/ani-matrix.tsv", sep="\t")

# keep_default_na: the literal "NA" of amr_phenotype/mic_interval is a value
lab = pd.read_csv(f"{out_dir}/labels.tsv", sep="\t",
                  keep_default_na=False, na_values=[""]).set_index("accession")
lab["adjusted_mic"] = pd.to_numeric(lab.adjusted_mic, errors="coerce")
lab = lab.reindex(ani.index)

# Cluster once on the ANI distance and reuse for rows and columns
dist = (100 - ani.values)
np.fill_diagonal(dist, 0)
dist = (dist + dist.T) / 2
link = linkage(squareform(dist, checks=False), method="average")

# Colours are assigned over the full interval list, not the observed subset, so
# the same MIC interval keeps the same colour in every species/antibiotic plot.
mic_cmap = dict(zip(MIC_ORDER, sns.color_palette("YlOrBr", len(MIC_ORDER))))
mic_cmap["NA"] = NA_GREY
mic_cats = [m for m in MIC_ORDER if m in set(lab.mic_interval)]

lab["dataset_role"] = lab.dataset.map(dataset_role)
colors = pd.DataFrame({
    "Dataset": lab.dataset_role.map(DATASET_COLORS),
    "MIC": lab.mic_interval.map(mic_cmap),
    "Phenotype": lab.amr_phenotype.map(PHENO_COLORS),
}, index=ani.index)[BARS]

g = sns.clustermap(ani, row_linkage=link, col_linkage=link,
                   cmap=CMAP, vmin=VMIN, vmax=100,
                   row_colors=colors, col_colors=colors,
                   xticklabels=False, yticklabels=False,
                   figsize=(12.5, 11), cbar_pos=(0.03, 0.80, 0.03, 0.15),
                   cbar_kws={"label": "ANI (%)"},
                   dendrogram_ratio=(0.13, 0.13), colors_ratio=0.028)
g.ax_heatmap.set_xlabel("reference")
g.ax_heatmap.set_ylabel("query")
g.figure.suptitle(f"{title}  (n = {len(ani)} genomes)", y=0.99, fontsize=13)

def header(text):
    return Patch(facecolor="white", edgecolor="none", label=text)


# Phenotype NA and MIC NA are the same genomes (no MIC), so list NA only once
handles = [header("Phenotype")]
handles += [Patch(facecolor=PHENO_COLORS[k], edgecolor="grey", label=v)
            for k, v in [("resistant", "Resistant"), ("susceptible", "Susceptible"),
                         ("NA", "NA (no MIC)")]]
handles += [header(""), header("MIC interval")]
handles += [Patch(facecolor=mic_cmap[m], edgecolor="grey", label=m)
            for m in mic_cats]
if "Dataset" in BARS:
    handles += [header(""), header("Dataset")]
    handles += [Patch(facecolor=DATASET_COLORS[d], edgecolor="grey", label=d)
                for d in DATASET_COLORS if d in set(lab.dataset_role)]
g.ax_heatmap.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                    frameon=True, fontsize=8, handlelength=1.2)

for ext in ("png", "pdf"):
    g.figure.savefig(f"{out_dir}/ani-heatmap{SUFFIX}.{ext}", dpi=200,
                     bbox_inches="tight")

# Mean ANI within and between phenotype groups
iu = np.triu_indices(len(ani), k=1)
pairs = pd.DataFrame({
    "ani": ani.values[iu],
    "group": ["-".join(sorted([lab.amr_phenotype.iloc[i], lab.amr_phenotype.iloc[j]]))
              for i, j in zip(*iu)],
})
summary = pairs.groupby("group").ani.agg(["count", "mean", "std", "min", "max"]).round(3)
summary.to_csv(f"{out_dir}/ani-group-summary.tsv", sep="\t")

print(f"genomes: {len(ani)} | pairs: {len(pairs):,}")
print("ANI range: %.3f - %.3f" % (pairs.ani.min(), pairs.ani.max()))
if pairs.ani.min() < VMIN:
    n = int((pairs.ani < VMIN).sum())
    print(f"WARNING: {n:,} pairs fall below the fixed scale minimum {VMIN} "
          "and are drawn clipped")
print(lab.amr_phenotype.value_counts().to_string())
print("\nMean ANI by phenotype pair:\n", summary.to_string())
