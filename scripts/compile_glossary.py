"""Compile the master glossary: data/glossary/mudras.json and ./mudras.md.

Inputs
  data/glossary/sampada/text/IMG_*.json   transcribed textbook pages (SAMPADA / Potti Sreeramulu Telugu
                                          University course book), one entry per hasta, with the reference
                                          photo's box on the upright page
  data/glossary/sampada/pages/IMG_*.jpg   the page photos (EXIF-rotated phone shots: always exif_transpose)
  CURATION below                          canonical name/slug, meaning and a short plain-English shape
                                          (condensed from Abhinaya Darpana), dataset class names, and for
                                          samyuta hastas which geometric relations of the two hands fit

Outputs
  data/glossary/sampada/refs/<slug>.jpg   reference photo cropped from the book page
  data/glossary/mudras.json               merged master glossary (loaded by `manage.py build_glossary`)
  mudras.md                               human-readable directory of supported hastas

Usage:  .venv/bin/python scripts/compile_glossary.py
"""
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
GLOSS = ROOT / "data" / "glossary"
BOOK = GLOSS / "sampada"
BOOK_SOURCE = "SAMPADA Bharatanatyam course book (affiliated with Potti Sreeramulu Telugu University)"
AD_SOURCE = "Abhinaya Darpana of Nandikeshvara (condensed)"

# Kaggle dataset class folder -> glossary slug (the classifier is trained on these class names)
DATASET_CLASSES = {
    "Pathaka": "pataka", "Ardhapathaka": "ardhapataka", "Katrimukha": "kartarimukha", "Mayura": "mayura",
    "Ardhachandran": "ardhachandra", "Aralam": "arala", "Shukatundam": "shukatunda", "Mushti": "mushti",
    "Sikharam": "shikhara", "Kapith": "kapittha", "Katakamukha_1": "katakamukha",
    "Katakamukha_2": "katakamukha", "Katakamukha_3": "katakamukha", "Suchi": "suchi",
    "Chandrakala": "chandrakala", "Padmakosha": "padmakosha", "Sarpasirsha": "sarpashirsha",
    "Mrigasirsha": "mrigashirsha", "Simhamukham": "simhamukha", "Kangulam": "kangula",
    "Alapadmam": "alapadma", "Chaturam": "chatura", "Bramaram": "bhramara", "Hamsasyam": "hamsasya",
    "Hamsapaksha": "hamsapaksha", "Mukulam": "mukula", "Tamarachudam": "tamrachuda", "Trishulam": "trishula",
    # double-hand classes (21 of the 24 samyuta hastas; Dola, Utsanga and Avahittha have no photos)
    "Anjali": "anjali", "Kapotham": "kapota", "Karkatta": "karkata", "Swastikam": "swastika",
    "Pushpaputa": "pushpaputa", "Shivalinga": "shivalinga", "Katakavardhana": "katakavardhana",
    "Kartariswastika": "kartariswastika", "Sakata": "shakata", "Shanka": "shankha", "Chakra": "chakra",
    "Samputa": "samputa", "Pasha": "pasha", "Kilaka": "kilaka", "Matsya": "matsya", "Kurma": "kurma",
    "Varaha": "varaha", "Garuda": "garuda", "Nagabandha": "nagabandha", "Khatva": "khatva", "Berunda": "bherunda",
}

# Asamyuta, in Abhinaya Darpana order (= the book's numbering 1-28):
# slug, name, meaning, shape
ASAMYUTA = [
    ("pataka", "Pataka", "Flag", "All fingers straight and together; thumb bent against the base of the index finger."),
    ("tripataka", "Tripataka", "Three parts of a flag", "Pataka with the ring finger bent."),
    ("ardhapataka", "Ardhapataka", "Half flag", "Tripataka with the little finger also bent."),
    ("kartarimukha", "Kartarimukha", "Scissors' face", "Index and middle fingers straight and spread like scissor blades; ring and little fingers bent, held by the thumb."),
    ("mayura", "Mayura", "Peacock", "Ring finger tip touches the thumb tip; other fingers straight."),
    ("ardhachandra", "Ardhachandra", "Half moon", "Pataka with the thumb stretched away from the fingers."),
    ("arala", "Arala", "Bent", "Pataka with the index finger bent in a curve."),
    ("shukatunda", "Shukatunda", "Parrot's beak", "Arala with the ring finger also bent."),
    ("mushti", "Mushti", "Fist", "Fingers curled into the palm with the thumb pressed over them."),
    ("shikhara", "Shikhara", "Peak / spire", "Mushti with the thumb raised straight up."),
    ("kapittha", "Kapittha", "Wood apple", "Shikhara with the index finger bent over the tip of the thumb."),
    ("katakamukha", "Katakamukha", "Opening in a bracelet", "Thumb, index and middle fingertips come together; ring and little fingers raised."),
    ("suchi", "Suchi", "Needle", "Index finger pointing straight up; other fingers folded under the thumb."),
    ("chandrakala", "Chandrakala", "Digit of the moon", "Suchi with the thumb stretched out, so thumb and index finger form a crescent."),
    ("padmakosha", "Padmakosha", "Lotus bud", "Fingers spread apart and curved, palm hollowed, as if holding a ball."),
    ("sarpashirsha", "Sarpashirsha", "Snake's head", "Pataka with the fingertips bent and the palm hollowed."),
    ("mrigashirsha", "Mrigashirsha", "Deer's head", "Sarpashirsha with the thumb and little finger raised."),
    ("simhamukha", "Simhamukha", "Lion's face", "Middle and ring fingertips touch the thumb; index and little fingers straight."),
    ("kangula", "Kangula", "Tail / small bell", "Padmakosha with the ring finger bent down."),
    ("alapadma", "Alapadma", "Full-blown lotus", "All fingers spread and fanned out, each turned a little more than the one before."),
    ("chatura", "Chatura", "Square / clever", "Index, middle and ring fingers together and straight; little finger raised apart; thumb at the base of the middle finger."),
    ("bhramara", "Bhramara", "Bee", "Middle finger touches the thumb; index finger bent; ring and little fingers straight."),
    ("hamsasya", "Hamsasya", "Swan's beak", "Index fingertip touches the thumb tip; other three fingers straight and apart."),
    ("hamsapaksha", "Hamsapaksha", "Swan's wing", "Sarpashirsha with the little finger stretched out."),
    ("sandamsha", "Sandamsha", "Pincers / grasping", "Padmakosha fingertips repeatedly joined and separated (a moving gesture)."),
    ("mukula", "Mukula", "Bud", "All five fingertips brought together at one point."),
    ("tamrachuda", "Tamrachuda", "Rooster", "Mukula with the index finger curved like a hook."),
    ("trishula", "Trishula", "Trident", "Thumb holds the bent little finger; index, middle and ring fingers straight."),
]

# Samyuta, in Abhinaya Darpana order (= the book's numbering 1-24):
# slug, name, meaning, component asamyuta slugs, relation key, accepted geometric relations
# Relation keys are what services/samyuta.py measures between the two detected hands:
#   touching  hands next to each other with boxes touching/overlapping, not crossed
#   stacked   one hand on top of / over the other (boxes overlap, one clearly above)
#   crossed   hands (forearms) cross at the wrists
#   apart     hands clearly separate
SAMYUTA = [
    ("anjali", "Anjali", "Salutation", ["pataka", "pataka"], "joined", ["touching"]),
    ("kapota", "Kapota", "Dove", ["pataka", "pataka"], "joined", ["touching"]),
    ("karkata", "Karkata", "Crab", [], "interlocked", ["touching", "stacked"]),
    ("swastika", "Swastika", "Crossed", ["pataka", "pataka"], "crossed", ["crossed"]),
    ("dola", "Dola", "Swing", ["pataka", "pataka"], "apart", ["apart"]),
    ("pushpaputa", "Pushpaputa", "Flower casket", ["sarpashirsha", "sarpashirsha"], "joined", ["touching"]),
    ("utsanga", "Utsanga", "Embrace", ["mrigashirsha", "mrigashirsha"], "crossed", ["crossed", "apart"]),
    ("shivalinga", "Shivalinga", "Shiva's linga", ["shikhara", "ardhachandra"], "stacked", ["stacked", "touching"]),
    ("katakavardhana", "Katakavardhana", "Link of increase (coronation)", ["katakamukha", "katakamukha"], "crossed", ["crossed"]),
    ("kartariswastika", "Kartariswastika", "Crossed scissors", ["kartarimukha", "kartarimukha"], "crossed", ["crossed"]),
    ("shakata", "Shakata", "Cart / demon", ["bhramara", "bhramara"], "facing", ["touching", "apart"]),
    ("shankha", "Shankha", "Conch", ["shikhara", "shikhara"], "joined", ["touching", "stacked"]),
    ("chakra", "Chakra", "Discus", ["ardhachandra", "ardhachandra"], "joined", ["touching", "stacked"]),
    ("samputa", "Samputa", "Casket", [], "joined", ["touching", "stacked"]),
    ("pasha", "Pasha", "Noose", ["suchi", "suchi"], "interlocked", ["touching"]),
    ("kilaka", "Kilaka", "Bond", ["mrigashirsha", "mrigashirsha"], "interlocked", ["touching"]),
    ("matsya", "Matsya", "Fish", ["pataka", "pataka"], "stacked", ["stacked", "touching"]),
    ("kurma", "Kurma", "Tortoise", [], "stacked", ["stacked", "touching"]),
    ("varaha", "Varaha", "Boar", ["mrigashirsha", "mrigashirsha"], "stacked", ["stacked", "touching"]),
    ("garuda", "Garuda", "Eagle", ["ardhachandra", "ardhachandra"], "joined", ["touching", "crossed"]),
    ("nagabandha", "Nagabandha", "Serpents entwined", ["sarpashirsha", "sarpashirsha"], "crossed", ["crossed"]),
    ("khatva", "Khatva", "Cot", ["chatura", "chatura"], "joined", ["touching"]),
    ("bherunda", "Bherunda", "Pair of birds", ["kapittha", "kapittha"], "joined", ["touching"]),
    ("avahittha", "Avahittha", "Dissimulation", ["alapadma", "alapadma"], "facing", ["touching", "apart"]),
]
# Samyuta hastas that need the body pose as well as the hands (where the hands are held)
ZONES = {"dola": "thighs", "avahittha": "chest", "utsanga": "shoulders"}


def clean_uses(items):
    out = []
    for u in items:
        u = re.sub(r"^\s*etc\.?\s*", "", u.strip()).strip().rstrip(".").strip()
        u = re.sub(r"\s*etc\.?$", "", u).strip().rstrip(",").strip()
        if u and u.lower() not in {"etc", "and"}:
            out.append(u[0].upper() + u[1:] if u[0].islower() and len(u) > 1 else u)
    return out


def load_book():
    book = {"asamyuta": {}, "samyuta": {}}
    for f in sorted((BOOK / "text").glob("IMG_*.json")):
        page = json.loads(f.read_text())
        for e in page["entries"]:
            if e["category_guess"] in book and e.get("number"):
                e["page"] = page["page"]
                book[e["category_guess"]][e["number"]] = e
    return book


def crop_ref(page, bbox, out):
    img = ImageOps.exif_transpose(Image.open(BOOK / "pages" / f"{page}.jpg")).convert("RGB")
    w, h = img.size
    box = (round(bbox[0] * w), round(bbox[1] * h), round(bbox[2] * w), round(bbox[3] * h))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.crop(box).save(out, quality=90)
    return out.relative_to(ROOT / "data").as_posix()


def main():
    book = load_book()
    assert len(book["asamyuta"]) == 28 and len(book["samyuta"]) == 24, {k: len(v) for k, v in book.items()}
    trained = set(DATASET_CLASSES.values())
    mudras = []

    for n, (slug, name, meaning, shape) in enumerate(ASAMYUTA, start=1):
        e = book["asamyuta"][n]
        refs = [crop_ref(e["page"], e["photo_bbox"], BOOK / "refs" / f"{slug}.jpg")] if e.get("photo_bbox") else []
        if slug == "katakamukha":  # the book shows two variants; second photo box noted during transcription
            refs.append(crop_ref(e["page"], [0.784, 0.253, 0.896, 0.402], BOOK / "refs" / f"{slug}_2.jpg"))
        mudras.append({
            "slug": slug, "name": name, "book_name": e["name"], "number": n, "category": "asamyuta",
            "meaning": meaning, "gloss": e.get("gloss"), "shape": shape, "definition": e["definition"],
            "uses": clean_uses(e["usage"]), "composed_of": [], "relation": "", "relation_text": "",
            "accepted_relations": [], "reference_images": refs,
            "dataset_classes": sorted(k for k, v in DATASET_CLASSES.items() if v == slug),
            "recognizable": slug in trained, "recognition": "trained" if slug in trained else "none",
            "notes": ("No training photos in the Kaggle dataset, so the model cannot predict it yet." if slug not in trained
                      else "") + (" A moving gesture; a still photo shows Padmakosha." if slug == "sandamsha" else ""),
            "sources": [f"{BOOK_SOURCE}, page photo {e['page']}", AD_SOURCE],
            "book_unclear": e.get("unclear"),
        })

    for n, (slug, name, meaning, comps, rel, accepted) in enumerate(SAMYUTA, start=1):
        e = book["samyuta"][n]
        refs = [crop_ref(e["page"], e["photo_bbox"], BOOK / "refs" / f"{slug}.jpg")] if e.get("photo_bbox") else []
        composable = bool(comps) and all(c in trained for c in comps)
        how = "trained" if slug in trained else "rules" if composable else "none"
        ok = how != "none"
        notes = {"trained": "Recognised by a model trained on the Kaggle double-hand photos.",
                 "rules": "No training photos: recognised by rules from the book definition (both hands' shapes "
                          "plus how they are placed), so treat it as experimental.",
                 "none": "Cannot be recognised yet."}[how]
        mudras.append({
            "slug": slug, "name": name, "book_name": e["name"], "number": n, "category": "samyuta",
            "meaning": meaning, "gloss": e.get("gloss"),
            "shape": e["definition"], "definition": e["definition"], "uses": clean_uses(e["usage"]),
            "composed_of": comps, "relation": rel, "relation_text": e.get("relation") or "", "zone": ZONES.get(slug),
            "accepted_relations": accepted, "reference_images": refs,
            "dataset_classes": sorted(k for k, v in DATASET_CLASSES.items() if v == slug),
            "recognizable": ok, "recognition": how, "notes": notes,
            "sources": [f"{BOOK_SOURCE}, page photo {e['page']}", AD_SOURCE], "book_unclear": e.get("unclear"),
        })

    out = {
        "_about": "Master glossary for the mudra recognizer, compiled by scripts/compile_glossary.py from the "
                  "transcribed course book pages (definitions, uses, reference photos) plus short meanings/shapes "
                  "condensed from Abhinaya Darpana. 'recognizable' = the current models can predict it "
                  "(samyuta: by composing the two per-hand predictions with the hands' relation).",
        "sources": {"book": BOOK_SOURCE, "abhinaya_darpana": AD_SOURCE,
                    "kaggle": "krithi9977/bharatanatyam-mudra-dataset-balanced (CC BY-NC-SA 4.0)"},
        "dataset_classes": DATASET_CLASSES,
        "mudras": mudras,
    }
    (GLOSS / "mudras.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    write_markdown(mudras)
    n_rec = sum(m["recognizable"] for m in mudras)
    print(f"Wrote {GLOSS / 'mudras.json'} ({len(mudras)} hastas, {n_rec} recognizable) and mudras.md")


RECOGNITION_TEXT = {"trained": "Yes", "rules": "Experimental", "none": "No"}


def write_markdown(mudras):
    lines = [
        "# Supported mudras (hastas)",
        "",
        "Generated by `scripts/compile_glossary.py` from `data/glossary/mudras.json`. Do not edit by hand.",
        "",
        "Abhinaya Darpana lists 28 **asamyuta** (single-hand) and 24 **samyuta** (double-hand) hastas. "
        "Definitions and uses are from the SAMPADA course book (Potti Sreeramulu Telugu University). "
        "Short meanings and shapes are condensed from Abhinaya Darpana.",
        "",
        "**Recognised**: *Yes* means a model trained on the Kaggle Bharatanatyam mudra photos predicts it. "
        "*Experimental* means there are no training photos, so the app combines the two per-hand predictions "
        "with how and where the hands are held, following the book definition. *No* means it can't be "
        "recognised yet.",
        "",
    ]
    for cat, title in (("asamyuta", "Asamyuta hastas (single hand)"), ("samyuta", "Samyuta hastas (double hand)")):
        rows = [m for m in mudras if m["category"] == cat]
        n_tr = sum(m["recognition"] == "trained" for m in rows)
        n_ru = sum(m["recognition"] == "rules" for m in rows)
        lines += [f"## {title}: {n_tr} of {len(rows)} trained" + (f", {n_ru} experimental" if n_ru else ""), "",
                  "| # | Hasta | Meaning | Short description | Uses (examples) | Recognised |",
                  "|---|---|---|---|---|---|"]
        for m in rows:
            desc = m["shape"].replace("|", "/")
            uses = ", ".join(m["uses"][:6]).replace("|", "/")
            lines.append(f"| {m['number']} | **{m['name']}** | {m['meaning']} | {desc} | {uses} | "
                         f"{RECOGNITION_TEXT[m['recognition']]} |")
        lines.append("")
    (ROOT / "mudras.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
