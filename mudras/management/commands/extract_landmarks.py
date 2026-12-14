"""Hand landmarks + hand crops for every used Kaggle image -> DATA_DIR/features/kaggle_landmarks.npz."""
import time

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from mudras.services import datasets, extraction


class Command(BaseCommand):
    help = "Run the hand detector over the training images (a few minutes on all cores)."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=0, help="only the first N images per split (smoke test)")
        parser.add_argument("--workers", type=int, default=0)

    def handle(self, *args, **opts):
        df = pd.read_csv(datasets.kaggle_dir() / "index.csv")
        df = df[df["used"]].reset_index(drop=True)
        if opts["limit"]:
            df = df.groupby("split").head(opts["limit"]).reset_index(drop=True)
        df["crop"] = ("features/crops/" + df["split"] + "/" + df["label"] + "/" +
                      df["path"].str.rsplit("/", n=1).str[1])
        self.stdout.write(f"{len(df):,} images, {df['label'].nunique()} classes")
        t = time.time()
        res = extraction.stack(extraction.run(list(zip(df["path"], df["crop"])), workers=opts["workers"] or None))
        out = settings.DATA_DIR / "features" / "kaggle_landmarks.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        found = res["n_hands"] >= 1
        df.loc[~found, "crop"] = ""
        np.savez_compressed(out, path=df["path"].to_numpy(), label=df["label"].to_numpy(),
                            split=df["split"].to_numpy(), copy=df["copy"].to_numpy(),
                            photo_id=df["photo_id"].to_numpy(), crop=df["crop"].to_numpy(), **res)
        rate = pd.Series(found).groupby(df["split"]).mean().round(4).to_dict()
        self.stdout.write(f"hand found rate by split: {rate}  ({time.time() - t:.0f}s)")
        self.stdout.write(self.style.SUCCESS(f"Wrote {out}"))
