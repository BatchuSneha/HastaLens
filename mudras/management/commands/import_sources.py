"""Register every labelled image under DATA_DIR/sources and the glossary references in LabeledImage."""
from django.core.management.base import BaseCommand
from django.db import transaction

from mudras.models import LabeledImage, Mudra
from mudras.services import datasets
from mudras.services.glossary import class_to_slug, load_json, sync_glossary


class Command(BaseCommand):
    help = "Download (if missing) and index the Kaggle dataset, and register dataset + glossary images."

    def add_arguments(self, parser):
        parser.add_argument("--no-download", action="store_true", help="fail instead of downloading the dataset")

    def handle(self, *args, **opts):
        sync_glossary()
        if not opts["no_download"]:
            datasets.download_kaggle(log=self.stdout.write)
        df = datasets.kaggle_index()
        out = datasets.kaggle_dir() / "index.csv"
        df.to_csv(out, index=False)
        self.stdout.write(f"Kaggle: {df['label'].nunique()} classes, {df.groupby(['label', 'photo_id']).ngroups:,} "
                          f"photos, {len(df):,} files -> {out}")
        self.stdout.write(df[df["used"]].groupby("split").size().to_string())

        slugs = class_to_slug()
        mudras = {m.slug: m for m in Mudra.objects.all()}
        rows = [LabeledImage(path=r.path, mudra=mudras.get(slugs.get(r.label)), label=r.label,
                             source=LabeledImage.KAGGLE, dataset=datasets.KAGGLE_REF, license=datasets.KAGGLE_LICENSE,
                             split=r.split if r.used else "unused", is_augmented=r.copy != "original")
                for r in df.itertuples()]
        for m in load_json()["mudras"]:
            for ref in m.get("reference_images", []):
                rows.append(LabeledImage(path=ref, mudra=mudras[m["slug"]], label=m["slug"],
                                         source=LabeledImage.GLOSSARY, dataset="SAMPADA course book",
                                         license="Copyrighted book photo; personal/educational reference only",
                                         split="reference"))
        with transaction.atomic():
            LabeledImage.objects.filter(source__in=[LabeledImage.KAGGLE, LabeledImage.GLOSSARY]).delete()
            LabeledImage.objects.bulk_create(rows, batch_size=2000)
        self.stdout.write(self.style.SUCCESS(f"Registered {len(rows):,} labelled images"))
