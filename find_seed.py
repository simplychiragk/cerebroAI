import os, random
import numpy as np

DATA_DIR = "preprocessed_mri"

for seed in [1, 7, 13, 21, 99, 123, 200, 314, 777, 999]:
    all_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith("_CN.npz") or f.endswith("_AD.npz")])
    random.seed(seed)
    random.shuffle(all_files)
    n = len(all_files)
    val = all_files[int(0.85*n):]
    cn = sum(1 for f in val if f.endswith("_CN.npz"))
    ad = sum(1 for f in val if f.endswith("_AD.npz"))
    print(f"Seed {seed:>4}: val CN={cn}, AD={ad}  {'✓ GOOD' if cn <= 9 and ad >= 4 else '✗ bad'}")