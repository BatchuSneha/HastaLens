"""Glossary: load data/glossary/mudras.json into the Mudra table, and look mudras up by dataset class."""
import json
from functools import lru_cache

from django.conf import settings

from ..models import Mudra


def glossary_path():
    return settings.DATA_DIR / "glossary" / "mudras.json"


def load_json():
    return json.loads(glossary_path().read_text())


def sync_glossary():
    """Upsert every hasta from mudras.json. Returns (created, updated)."""
    data = load_json()
    created = updated = 0
    for m in data["mudras"]:
        refs = m.get("reference_images") or []
        fields = {
            "name": m["name"], "category": m["category"], "number": m["number"], "meaning": m["meaning"],
            "definition": m["definition"], "shape": m["shape"], "uses": m["uses"],
            "composed_of": m["composed_of"], "relation": ",".join(m.get("accepted_relations", [])),
            "relation_text": m.get("relation_text", ""), "reference_image": refs[0] if refs else "",
            "sources": m["sources"], "recognizable": m["recognizable"], "notes": m.get("notes", ""),
            "aliases": sorted({m["book_name"], *m.get("dataset_classes", [])} - {m["name"]}),
        }
        _, was_created = Mudra.objects.update_or_create(slug=m["slug"], defaults=fields)
        created += was_created
        updated += not was_created
    class_to_slug.cache_clear()
    name_index.cache_clear()
    return created, updated


@lru_cache(maxsize=1)
def class_to_slug():
    """Dataset class id (e.g. 'Katakamukha_2') -> glossary slug (e.g. 'katakamukha')."""
    return dict(load_json()["dataset_classes"])


def mudras_by_slug():
    return {m.slug: m for m in Mudra.objects.all()}


# ---------------------------------------------------------------- linking helpers
# Spellings used in the course book, the dataset and Wikipedia, so hasta names inside free text (book
# definitions, reasoning) can be turned into glossary links. Longest match wins (Ardhapataka before Pataka).
SPELLINGS = {
    "pataka": ["Pathaka", "Pataka"], "tripataka": ["Tripathaka", "Tripataka"],
    "ardhapataka": ["Ardhapathaka", "Ardhapataka"], "kartarimukha": ["Kartareemukha", "Kartarimukha", "Katrimukha"],
    "ardhachandra": ["Ardhachandra", "Ardhachandran"], "shukatunda": ["Shukathunda", "Shukatunda", "Shukatundam"],
    "shikhara": ["Shikhara", "Sikhara", "Sikharam"], "kapittha": ["Kapittha", "Kapitta", "Kapith"],
    "katakamukha": ["Katakaamukha", "Kataka-mukha", "Katakamukha"], "chandrakala": ["Chandra-kala", "Chandrakala"],
    "sarpashirsha": ["Sarpasheersha", "Sarpashirsha", "Sarpasirsha"],
    "mrigashirsha": ["Mrigasheersha", "Mrgasheersha", "Mrigashirsa", "Mrigashirsha", "Mrigasirsha"],
    "simhamukha": ["Simhamukha", "Simhamukham"], "kangula": ["Kaangula", "Laangula", "Kangula", "Kangulam"],
    "alapadma": ["Alapadma", "Alapadmam"], "chatura": ["Chathura", "Chatura", "Chaturam"],
    "bhramara": ["Bhramara", "Bramaram"], "hamsasya": ["Hamsaasya", "Hamsasya", "Hamsasyam"],
    "hamsapaksha": ["Hamsa-paksha", "Hamsapaksha"], "sandamsha": ["Samdamsha", "Sandamsha"],
    "tamrachuda": ["Taamra-chooda", "Taamrachooda", "Tamrachuda", "Tamarachudam"],
    "trishula": ["Trishoola", "Trishula", "Trishulam"], "mukula": ["Mukula", "Mukulam"],
    "swastika": ["Swasthika", "Swastika", "Swastikam"], "utsanga": ["Uthsanga", "Utsanga"],
    "shivalinga": ["Shiva-linga", "Shivalinga"], "katakavardhana": ["Katakaavardhana", "Katakavardhana"],
    "kartariswastika": ["Kartaree-swasthika", "Kartariswastika"], "shakata": ["Shakata", "Sakata"],
    "shankha": ["Shankha"], "samputa": ["Samputa"], "pasha": ["Paasha", "Pasha"], "kilaka": ["Keelaka", "Kilaka"],
    "kurma": ["Koorma", "Kurma"], "varaha": ["Varaaha", "Varaha"], "nagabandha": ["Naaga-bandha", "Nagabandha"],
    "khatva": ["Khatwaa", "Khatva"], "bherunda": ["Bherunda", "Berunda"], "avahittha": ["Avahittha"],
    "pushpaputa": ["Pushpaputa"], "kapota": ["Kapotha", "Kapota", "Kapotham"], "karkata": ["Karkata", "Karkatta"],
    "anjali": ["Anjali"], "dola": ["Dola"], "chakra": ["Chakra"], "matsya": ["Matsya"], "garuda": ["Garuda"],
    "mushti": ["Mushti"], "arala": ["Arala", "Aralam"], "mayura": ["Mayura"], "suchi": ["Suchi"],
    "padmakosha": ["Padmakosha"],
}

WIKI = "https://en.wikipedia.org/wiki/"
WIKI_MUDRA_LIST = WIKI + "List_of_mudras_(dance)"
# The spelling each hasta has on Wikipedia's "List of mudras (dance)" (checked 2026-11-29). Hastas missing from
# that page get no per-hasta Wikipedia link.
WIKI_LIST_SPELLING = {
    "pataka": "Pataka", "tripataka": "Tripataka", "ardhapataka": "Ardhapataka", "kartarimukha": "Kartarimukha",
    "mayura": "Mayura", "ardhachandra": "Ardhachandra", "arala": "Arala", "shukatunda": "Shukatunda",
    "shikhara": "Shikhara", "kapittha": "Kapitta", "katakamukha": "Katakamukha", "suchi": "Suchi",
    "chandrakala": "Chandrakala", "padmakosha": "Padmakosha", "sarpashirsha": "Sarpashirsha",
    "mrigashirsha": "Mrigashirsha", "simhamukha": "Simhamukha", "alapadma": "Alapadma", "chatura": "Chatura",
    "bhramara": "Bhramara", "hamsasya": "Hamsasya", "hamsapaksha": "Hamsapaksha", "sandamsha": "Sandamsha",
    "mukula": "Mukula", "tamrachuda": "Tamrachuda", "trishula": "Trishula", "anjali": "Anjali",
    "swastika": "Swastikam", "dola": "Dola", "shankha": "Shankha", "samputa": "Samputa", "pasha": "Pasha",
    "kilaka": "Kilaka", "matsya": "Matsya", "kurma": "Kurma", "varaha": "Varaha", "garuda": "Garuda",
    "bherunda": "Bherunda",
}
REFERENCE_LINKS = [
    ("Bharatanatyam", WIKI + "Bharatanatyam"),
    ("Abhinaya Darpana", WIKI + "Abhinaya_Darpana"),
    ("Nandikeshvara", WIKI + "Nandikeshvara"),
    ("Natya Shastra", WIKI + "Natya_Shastra"),
    ("List of mudras (dance)", WIKI_MUDRA_LIST),
]


@lru_cache(maxsize=1)
def name_index():
    """-> (compiled regex matching any hasta spelling, {spelling: slug})"""
    import re
    lookup = {}
    for m in Mudra.objects.all():
        for sp in [m.name, *SPELLINGS.get(m.slug, [])]:
            lookup.setdefault(sp, m.slug)
    alts = sorted(lookup, key=len, reverse=True)
    if not alts:  # glossary not loaded yet: match nothing
        return re.compile(r"(?!x)x"), lookup
    return re.compile(r"\b(?:" + "|".join(re.escape(a) for a in alts) + r")\b"), lookup


def wikipedia_link(slug):
    """Deep link into Wikipedia's mudra list, scrolled to this hasta (URL text fragment), or None."""
    from urllib.parse import quote
    sp = WIKI_LIST_SPELLING.get(slug)
    return f"{WIKI_MUDRA_LIST}#:~:text={quote(sp)}" if sp else None
