"""Training data sources compiled under DATA_DIR/sources/.

Kaggle krithi9977/bharatanatyam-mudra-dataset-balanced (CC BY-NC-SA 4.0): 28 single-hand classes, green-screen
studio photos. Most photos also exist as three edited copies (_b0, _b1, _h), and the dataset's own train/val
split leaks copies across splits. We re-split by photo, in contiguous runs of photo numbers (neighbouring
numbers are near-identical shots), 80/10/10, and keep edited copies for training only.
"""
import re
import shutil
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from django.conf import settings

KAGGLE_REF = "krithi9977/bharatanatyam-mudra-dataset-balanced"
KAGGLE_LICENSE = "CC BY-NC-SA 4.0"
SPLIT = {"train": 0.80, "val": 0.10, "test": 0.10}
SEED = 42
BLOCKS = 20
PATTERN = re.compile(r"^images/(?P<kaggle_split>train|val)/(?P<label>[^_]+?(?:\(\d\)|_\d))_.*?_(?P<photo_id>\d+)"
                     r"(?:_(?P<copy>[a-z0-9]+))?\.(?:jpe?g|png)$", re.I)


def kaggle_dir():
    return settings.DATA_DIR / "sources" / "kaggle" / KAGGLE_REF.replace("/", "-")


def download_kaggle(log=print):
    """Public dataset: downloads without Kaggle credentials. Skipped when images are already present."""
    root = kaggle_dir()
    if (root / "images").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "download.zip"
    for attempt in range(5):
        try:
            log("Downloading 1.4 GB from Kaggle...")
            with urllib.request.urlopen(f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}",
                                        timeout=120) as r, open(zip_path, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            break
        except Exception as e:  # Kaggle's API returns the odd stray 404
            if attempt == 4:
                raise
            log(f"  retrying after {e}")
            time.sleep(2 ** attempt)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    zip_path.unlink()


def kaggle_index():
    """One row per image file: path (relative to DATA_DIR), label, photo_id, copy, split, used."""
    root = kaggle_dir()
    rows = []
    for p in sorted((root / "images").rglob("*")):
        m = PATTERN.match(p.relative_to(root).as_posix())
        if m:
            rows.append({**m.groupdict(), "path": p.relative_to(settings.DATA_DIR).as_posix()})
    df = pd.DataFrame(rows)
    df["label"] = df["label"].str.replace(r"\(\d\)$", "", regex=True)
    df["photo_id"] = df["photo_id"].astype(int)
    df["copy"] = df["copy"].fillna("original")

    rng = np.random.default_rng(SEED)
    photos = df[["label", "photo_id"]].drop_duplicates().sort_values(["label", "photo_id"])
    photos["split"] = ""
    n_val, n_test = round(BLOCKS * SPLIT["val"]), round(BLOCKS * SPLIT["test"])
    for _, idx in photos.groupby("label").groups.items():
        blocks = np.array_split(np.asarray(idx), BLOCKS)
        for rank, b in enumerate(rng.permutation(BLOCKS)):
            photos.loc[blocks[b], "split"] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    df = df.merge(photos, on=["label", "photo_id"])
    df["used"] = (df["split"] == "train") | (df["copy"] == "original")
    return df[["path", "label", "photo_id", "copy", "kaggle_split", "split", "used"]]
