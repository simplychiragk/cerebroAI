import os, random

DATA_DIR = "preprocessed_mri"

for seed in [1, 7, 13, 21, 99, 123, 200, 314, 777, 999]:
    all_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".npz")])
    random.seed(seed)
    random.shuffle(all_files)
    n = len(all_files)
    val = all_files[int(0.85*n):]
    cn  = sum(1 for f in val if f.endswith("_CN.npz"))
    mci = sum(1 for f in val if f.endswith("_MCI.npz"))
    ad  = sum(1 for f in val if f.endswith("_AD.npz"))
    total = cn + mci + ad
    # good = all 3 classes represented, AD >= 3, MCI >= 5
    good = ad >= 3 and mci >= 4 and cn >= 3
    print(f"Seed {seed:>4}: val CN={cn}, MCI={mci}, AD={ad}  {'✓ GOOD' if good else '✗ bad'}")