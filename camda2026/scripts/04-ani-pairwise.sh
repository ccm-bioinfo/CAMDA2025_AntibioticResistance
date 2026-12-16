#!/usr/bin/env bash
# All-vs-all ANI for one species/antibiotic pair, from the sourmash signatures
# in the shared annotation folder.
#
# Usage:
#   bash 04-ani-pairwise.sh "Acinetobacter baumannii" ceftazidime <out_dir> [cores]
#
# Writes <out_dir>/siglist.txt, labels.tsv and ani-matrix.csv
set -euo pipefail

SPECIES="$1"; ANTIBIOTIC="$2"; OUT="$3"; CORES="${4:-32}"
ANN=/qnap/camda2026/annotations
META=/files2/camda2026/haydee/metadata-phenotype.tsv
SOURMASH=/miniconda3/envs/sourmash/bin/sourmash

mkdir -p "$OUT"

# One row per genome: only those of this species/antibiotic with a readable .sig
SPECIES="$SPECIES" ANTIBIOTIC="$ANTIBIOTIC" ANN="$ANN" OUT="$OUT" \
python3 - "$META" <<'EOF'
import os, sys
import pandas as pd

# keep_default_na: the literal "NA" of amr_phenotype/mic_interval is a value
df = pd.read_csv(sys.argv[1], sep="\t", keep_default_na=False, na_values=[""])
d = df[(df.gtdb_species == os.environ["SPECIES"]) &
       (df.antibiotic == os.environ["ANTIBIOTIC"])].drop_duplicates("accession")
ok = d[d.status == "sig_ok"].copy()
ann, out = os.environ["ANN"], os.environ["OUT"]
ok["sig"] = [f"{ann}/{a}/{a}.sourmash.sig" for a in ok.accession]
ok.sig.to_csv(f"{out}/siglist.txt", index=False, header=False)
ok[["accession", "amr_phenotype", "mic_interval", "adjusted_mic",
    "dataset"]].to_csv(f"{out}/labels.tsv", sep="\t", index=False)
print(f"{len(d)} genomes in this pair, {len(ok)} with a readable .sig")
print(ok.amr_phenotype.value_counts().to_string())
EOF

"$SOURMASH" compare --from-file "$OUT/siglist.txt" \
    -k 31 --ani --csv "$OUT/ani-matrix.csv" -p "$CORES"

echo "Matrix written to $OUT/ani-matrix.csv"
