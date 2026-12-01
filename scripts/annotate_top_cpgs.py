"""Annotate top CpGs with the official Illumina 450k manifest v1-2 (hg19)."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
mp = ROOT / "data/illumina450k_manifest_v1-2.csv"
skip = 0
with open(mp) as f:
    for i, line in enumerate(f):
        if line.startswith("IlmnID"):
            skip = i
            break
cols = ["Name", "UCSC_RefGene_Name", "UCSC_RefGene_Group", "CHR", "MAPINFO", "Relation_to_UCSC_CpG_Island"]
mf = pd.read_csv(mp, skiprows=skip, usecols=cols, dtype=str)
print("manifest rows:", len(mf), "header skipped:", skip, flush=True)
top = pd.read_csv(ROOT / "results/top_cpgs.csv")
ann = top.merge(mf, left_on="cpg", right_on="Name", how="left").drop(columns=["Name"])
ann.to_csv(ROOT / "results/top_cpgs_annotated.csv", index=False)
print(ann.to_string(index=False), flush=True)
