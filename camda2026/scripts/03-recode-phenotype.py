#!/usr/bin/env python3
"""Recode AMR phenotype from MIC using CLSI/VET01S breakpoints, and bin MIC
into the intervals used by the group.

Breakpoints are applied per genus (gtdb_genus), since within a genus the MIC
values and breakpoints are the same -- so e.g. the Acinetobacter baumannii
ceftazidime breakpoint also covers A. pittii and A. nosocomialis.

Intermediate is merged into resistant, so a genome is resistant when
adjusted_mic > the susceptible breakpoint. Genomes without an MIC value, or in
a genus/antibiotic pair with no breakpoint defined, get NA.

Usage:
    python3 03-recode-phenotype.py <metadata.csv> <accession-status.tsv> <out.tsv>
"""
import sys

import pandas as pd

meta_path, status_path, out_path = sys.argv[1:4]

# Susceptible breakpoint (S <= value) per genus. Resistant = mic > value,
# which folds the intermediate category into resistant as agreed.
# Values are the S limit of the group's CLSI/VET01S breakpoint list.
BREAKPOINTS = {
    # S <= 8, I 16, R >= 32   /   meropenem S <= 2, I 4, R >= 8
    ("Acinetobacter", "ceftazidime"): 8,
    ("Acinetobacter", "meropenem"): 2,
    # ciprofloxacin S <= 1, I 2, R >= 4   /   tetracycline S <= 4, I 8, R >= 16
    ("Campylobacter", "ciprofloxacin"): 1,
    ("Campylobacter", "tetracycline"): 4,
    # Enterobacteriaceae meropenem S <= 1, I 2, R >= 4
    ("Enterobacter", "meropenem"): 1,
    ("Escherichia", "meropenem"): 1,
    ("Klebsiella", "meropenem"): 1,
    # ciprofloxacin S <= 0.25, I 0.5, R >= 1   /   gentamicin S <= 2, I 4, R >= 8
    ("Escherichia", "ciprofloxacin"): 0.25,
    ("Escherichia", "gentamicin"): 2,
    ("Klebsiella", "gentamicin"): 2,
    # ciprofloxacin S <= 0.06, I 0.12-0.5, R >= 1. The table's "0.06" is the
    # 0.0625 dilution, which is how the MIC is recorded, so use 0.0625 here --
    # with 0.06 those genomes would wrongly come out resistant.
    ("Neisseria", "ciprofloxacin"): 0.0625,
    ("Salmonella", "ciprofloxacin"): 0.0625,
    # tetracycline S <= 0.25, I 0.5-1, R >= 2
    ("Neisseria", "tetracycline"): 0.25,
    # S <= 8, I 16, R >= 32   /   meropenem S <= 2, I 4, R >= 8
    ("Pseudomonas", "ceftazidime"): 8,
    ("Pseudomonas", "meropenem"): 2,
    # VET01S 2A, from the group's first breakpoint table. The later list says
    # "NO HAY INFO" for this pair -- confirm before publishing.
    ("Salmonella", "gentamicin"): 2,
    # erythromycin S <= 0.5, I 1-4, R >= 8
    ("Staphylococcus", "erythromycin"): 0.5,
    # erythromycin S <= 0.25, I 0.5, R >= 1 (pneumoniae and agalactiae alike)
    ("Streptococcus", "erythromycin"): 0.25,
}

MIC_BINS = [0, 0.09, 0.1875, 0.375, 0.75, 1.5, 3, 6, 12, 24, 48, 1024]

df = pd.read_csv(meta_path).merge(pd.read_csv(status_path, sep="\t"),
                                  on="accession", how="left")

bp = df.set_index(["gtdb_genus", "antibiotic"]).index.map(BREAKPOINTS)
df["breakpoint_s"] = pd.Series(bp, index=df.index, dtype="float")
df["amr_phenotype"] = "NA"
known = df.breakpoint_s.notna() & df.adjusted_mic.notna()
df.loc[known, "amr_phenotype"] = (
    df.loc[known, "adjusted_mic"] > df.loc[known, "breakpoint_s"]
).map({True: "resistant", False: "susceptible"})

df["mic_interval"] = pd.cut(df.adjusted_mic, bins=MIC_BINS).astype(str)
df.loc[df.adjusted_mic.isna(), "mic_interval"] = "NA"

df.to_csv(out_path, sep="\t", index=False)

print("rows:", len(df), "| accessions:", df.accession.nunique())
print(df.amr_phenotype.value_counts().to_string())
print("\nAgreement with adjusted_phenotype (intermediate->resistant), "
      "rows with a breakpoint and an MIC:")
ref = df.loc[known, "adjusted_phenotype"].replace("intermediate", "resistant")
print((df.loc[known, "amr_phenotype"] == ref).value_counts().to_string())

print("\nStill NA -- genus/antibiotic pairs with no breakpoint:")
gap = (df[df.breakpoint_s.isna()]
       .groupby(["gtdb_genus", "antibiotic"]).accession.nunique()
       .sort_values(ascending=False))
print(gap.to_string())
print("\nStill NA -- covered pair but no MIC value:")
print(df[df.breakpoint_s.notna() & df.adjusted_mic.isna()]
      .groupby(["gtdb_species", "antibiotic"]).accession.nunique()
      .sort_values(ascending=False).to_string())
