"""Download openly licensed hasta photos from Wikimedia Commons (free API, no key) into
DATA_DIR/sources/wikimedia/, with license + attribution, and register them as LabeledImage rows.

Two sets, both curated by file title so the labels are trustworthy:
  LABELLED      single photos of one hasta each (the 'Hasthamudra' series is captioned in Malayalam; the
                captions were read and mapped to glossary slugs by hand). Used as an external test set.
  DANCE_POSES   full-body Bharatanatyam performance photos (no single label) to try the pose-crop path.
Requests are sequential with a pause between them, per Wikimedia's API etiquette.
"""
import json
import re
import time
import urllib.parse
import urllib.request

from django.conf import settings
from django.core.management.base import BaseCommand

from mudras.models import LabeledImage, Mudra

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "HastaLens/0.1 (educational hasta recognizer; low-volume)"}
OPEN_LICENSES = re.compile(r"^(CC BY(-SA)? [0-9.]+|CC0|Public domain)", re.I)

# Commons file title -> glossary slug. Caption on Commons in brackets.
LABELLED = {
    "File:Hasthamudra.JPG": "swastika",          # സ്വസ്തികഹസ്തം
    "File:Hasthamudra1.JPG": "pataka",           # പതാക ഹസ്തം
    "File:Hasthamudra2.JPG": "shikhara",         # ശിഖര ഹസ്തം
    "File:Hasthamudra3.JPG": "tripataka",        # ത്രിപതാക ഹസ്തം
    "File:Hasthamudra4.JPG": "katakamukha",      # കടകാമുഖഹസ്തം
    "File:Hasthamudra5.JPG": "chandrakala",      # ചന്ദ്രകലാ ഹസ്തം
    "File:Hasthamudra6.JPG": "simhamukha",       # സിംഹ മുഖഹസ്തം
    "File:Hasthamudra7.JPG": "tamrachuda",       # താമ്രചൂഡഹസ്തം
    "File:Hasthamudra8.JPG": "anjali",           # അഞലി ഹസ്തം
    "File:Hasthamudra9.JPG": "kartarimukha",     # കർത്തരീ മുഖഹസ്തം
    "File:Hasthamudra10.JPG": "chatura",         # ചതുരഹസ്തം
    "File:Hasthamudra11.JPG": "hamsasya",        # ഹംസാസ്യഹസ്തം
    "File:Hasthamudra12.JPG": "sarpashirsha",    # സർപശീർഷഹസ്തം
    "File:Hasthamudra13.JPG": "karkata",         # കർക്കടഹസ്തം
    "File:Hasthamudra14.JPG": "shivalinga",      # ശിവലിംഗഹസ്തം
    "File:Hasthamudra15.JPG": "hamsapaksha",     # ഹംസപക്ഷഹസ്തം
    "File:Hasthamudra16.JPG": "suchi",           # സുചീഹസ്തം
    "File:Hasthamudra17.JPG": "padmakosha",      # പദ്മകോശഹസ്തം
    "File:Hasthamudra18.JPG": "trishula",        # തൃശൂലഹസ്തം
    "File:Hasthamudra19.JPG": "alapadma",        # അലപദ്മഹസ്തം
    "File:Alapadma-Hasta.jpg": "alapadma",       # "photo of Alapadma-Hasta"
}
DANCE_POSES = [
    "File:Bharatanatyam dancer munnar.jpg",
    "File:Bharata Natyam Performance DS.jpg",
    "File:Mithun Shyam at Kalakshetra.jpg",
    "File:Bharatanatyam dance.jpg",
]


def _get(params):
    params = {**params, "format": "json", "maxlag": 5}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=UA)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))  # rate limited: back off


def _download(url, dest):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


def _strip(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()


class Command(BaseCommand):
    help = "Download curated, openly licensed hasta photos from Wikimedia Commons."

    def add_arguments(self, parser):
        parser.add_argument("--width", type=int, default=1280)

    def handle(self, *args, **opts):
        root = settings.DATA_DIR / "sources" / "wikimedia"
        root.mkdir(parents=True, exist_ok=True)
        titles = list(LABELLED) + DANCE_POSES
        meta = {}
        for i in range(0, len(titles), 10):  # small batches
            d = _get({"action": "query", "titles": "|".join(titles[i:i + 10]), "prop": "imageinfo",
                      "iiprop": "url|extmetadata|size", "iiurlwidth": opts["width"]})
            for p in d["query"]["pages"].values():
                if "imageinfo" in p:
                    meta[p["title"]] = p["imageinfo"][0]
            time.sleep(1)

        mudras = {m.slug: m for m in Mudra.objects.all()}
        attribution, n = [], 0
        for title in titles:
            ii = meta.get(title)
            if ii is None:
                self.stdout.write(self.style.WARNING(f"  missing on Commons: {title}"))
                continue
            em = ii.get("extmetadata", {})
            lic = _strip(em.get("LicenseShortName", {}).get("value"))
            if not OPEN_LICENSES.match(lic):
                self.stdout.write(self.style.WARNING(f"  skipped (license {lic!r}): {title}"))
                continue
            slug = LABELLED.get(title, "")
            folder = root / (slug or "dance_poses")
            folder.mkdir(exist_ok=True)
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", title.split(":", 1)[1])
            name = name.rsplit(".", 1)[0] + ".jpg"
            dest = folder / name
            if not dest.exists():
                _download(ii.get("thumburl") or ii["url"], dest)
                time.sleep(1)
            artist = _strip(em.get("Artist", {}).get("value"))
            rec = {"file": dest.relative_to(settings.DATA_DIR).as_posix(), "title": title, "label": slug,
                   "license": lic, "license_url": em.get("LicenseUrl", {}).get("value", ""), "artist": artist,
                   "source_page": ii.get("descriptionurl", ""),
                   "description": _strip(em.get("ImageDescription", {}).get("value"))[:300]}
            attribution.append(rec)
            LabeledImage.objects.update_or_create(path=rec["file"], defaults={
                "mudra": mudras.get(slug), "label": slug, "source": LabeledImage.WIKIMEDIA,
                "dataset": "Wikimedia Commons", "license": lic,
                "attribution": f"{artist} · {rec['source_page']}", "split": "external_test" if slug else "pose_demo"})
            n += 1
        (root / "attribution.json").write_text(json.dumps(attribution, indent=1, ensure_ascii=False))
        self.stdout.write(self.style.SUCCESS(f"{n} images in {root} (attribution.json written)"))
