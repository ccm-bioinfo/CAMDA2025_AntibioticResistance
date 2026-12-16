#!/usr/bin/env python3
"""Check which genomes in the project metadata have a readable sourmash .sig
in the shared annotations folder, and summarise by species and antibiotic.

Usage:
    python3 02-check-sig-access.py <annotations_dir> <metadata.csv> <out_dir>

Status per accession:
    sig_ok      folder readable and <ID>.sourmash.sig present
    no_access   folder exists but is not readable by the current user
    incomplete  folder readable but without .sig (annotation did not finish)
    no_folder   accession not present in the annotations folder
"""
import os
import sys

import pandas as pd

ann_dir, meta_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)


def status(acc):
    d = os.path.join(ann_dir, acc)
    if not os.path.isdir(d):
        return "no_folder"
    if not os.access(d, os.R_OK | os.X_OK):
        return "no_access"
    if os.path.isfile(os.path.join(d, f"{acc}.sourmash.sig")):
        return "sig_ok"
    return "incomplete"


meta = pd.read_csv(meta_path)
accs = pd.Series(meta["accession"].unique(), name="accession")
st = pd.DataFrame({"accession": accs, "status": accs.map(status)})
st.to_csv(os.path.join(out_dir, "accession-status.tsv"), sep="\t", index=False)

df = meta.merge(st, on="accession")
order = ["sig_ok", "no_access", "incomplete", "no_folder"]


def summarise(keys, name):
    t = (df.drop_duplicates(keys + ["accession"])
           .pivot_table(index=keys, columns="status", values="accession",
                        aggfunc="nunique", fill_value=0)
           .reindex(columns=order, fill_value=0))
    t["total"] = t.sum(axis=1)
    t["pct_ok"] = (100 * t["sig_ok"] / t["total"]).round(1)
    t.to_csv(os.path.join(out_dir, name), sep="\t")
    return t


by_sp = summarise(["species"], "summary-species.tsv")
by_sp_ab = summarise(["species", "antibiotic"], "summary-species-antibiotic.tsv")
by_ds = summarise(["dataset"], "summary-dataset.tsv")

# Lists to request access / re-run
for s in ["no_access", "incomplete", "no_folder"]:
    st.loc[st.status == s, "accession"].to_csv(
        os.path.join(out_dir, f"accessions-{s}.txt"), index=False, header=False)

# Annotation folders not in metadata
extra = sorted(set(os.listdir(ann_dir)) - set(accs))
with open(os.path.join(out_dir, "annotations-not-in-metadata.txt"), "w") as fh:
    fh.write("\n".join(extra) + ("\n" if extra else ""))

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 500)
print("== Metadata rows:", len(meta), "| unique accessions:", len(accs))
print(st.status.value_counts().reindex(order, fill_value=0).to_string())
print("== Annotation folders not in metadata:", len(extra))
print("\n== By species\n", by_sp.to_string())
print("\n== By dataset\n", by_ds.to_string())
print("\n== By species x antibiotic\n", by_sp_ab.to_string())
