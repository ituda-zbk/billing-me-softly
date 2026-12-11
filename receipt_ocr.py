#!/usr/bin/env python3
"""Receipt parser powered by Gemini Vision."""

from __future__ import annotations
import argparse
import base64
from collections import deque
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sqlite3
import requests
import shutil
import ipaddress
import socket
import sys
import threading
import time
from dataclasses import dataclass, asdict
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit
from uuid import uuid4
from io import BytesIO
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from flask import Flask, Response, request, redirect, url_for, render_template_string, send_file, abort, jsonify
from markupsafe import Markup, escape
from werkzeug.utils import secure_filename
from config import (
    MAX_NEW_TOKENS,
    TOTAL_TOLERANCE,
    MAX_UPLOAD_FILES,
    UPLOAD_DIR,
    DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_LANG,
    DEFAULT_RESIZE_MAX,
    CLIENT_RESIZE_FACTOR,
    CLIENT_RESIZE_MIN_SHORT_SIDE,
    GEMINI_API_KEY_ENV,
    GEMINI_MODEL,
    GEMINI_ENDPOINT,
    GEMINI_MAX_PARALLEL,
    GEMINI_REQUESTS_PER_MINUTE,
    GEMINI_MAX_429_RETRIES,
    GEMINI_IMAGES_PER_REQUEST,
    ONEDRIVE_IMPORT_DIR,
    MOBILE_EXPORT_DIR,
    MOBILE_EXPORT_FILENAME,
)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass



def log_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[INFO {timestamp}] {message}"
    print(line, flush=True)


# Pravila za datum dijele jednoslikovni i batch prompt. Ne smije sadržavati vitičaste
# zagrade jer se batch predložak provlači kroz str.format().
# Model se ovdje koristi samo kao OCR datuma ("date_candidates"); odabir pravog datuma
# među njima radi _resolve_receipt_date() jer model bez "thinking" budžeta zna prepisati
# oba datuma ispravno, a onda ih krivo protumačiti (godina <-> dan).
_GEMINI_DATE_RULES = """
PRAVILA ZA DATUM:
- Račun često ima VIŠE datuma u RAZLIČITIM formatima (npr. DD.MM.YY u fiskalnom dijelu računa i YY/MM/DD na slipu kartičnog terminala).
- U "date_candidates" doslovno prepiši SVE datume s računa, znak po znak, točno kako su ispisani (isti separatori i isti broj znamenki). Samo datume, bez vremena; svaki različiti zapis samo jednom. Ako datum nije čitljiv ili ga nema na slici, vrati "date_candidates": [] i "date": null; NIKAD ne izmišljaj datum.
- U "date" upiši najbolju procjenu kao "YYYY-MM-DD". Točke znače DD.MM.YY(YY), dan je prvi; "YY/MM/DD" na slipovima terminala ima godinu prvu. Ako nisi siguran, vrati null.
""".strip()


# Pravila za popuste dijele oba prompta (bez vitičastih zagrada, zbog str.format()).
# Bez njih model u batchu nasumično izostavi retke popusta (Lidl), na računima sa
# stupcem "Popust" (Müller) doda kupon kao zasebnu stavku pa popust oduzme dvaput,
# a bodove ispod međuzbroja ne vidi; informativni "POPUST 1,50" (Konzum) oduzme, a
# na računima s iznosima bez i s PDV-om (METRO) uzme iznos bez PDV-a.
_GEMINI_DISCOUNT_RULES = """
- popusti, kuponi i umanjenja ispisani kao ZASEBAN REDAK s vlastitim negativnim iznosom (npr. "Lidl Plus popust -2,10", "Kupon Plus Gratis -2,35") su zasebne stavke s negativnim "total_price"; prepiši ih odmah ispod artikla na koji se odnose i daj im kategoriju tog artikla
- ako račun ima stupac "Popust" (popust je u ISTOM retku kao artikl, a "Iznos" je već umanjen), prepiši samo artikl, s "total_price" iz stupca "Iznos"; tekst kupona ispod takvog artikla (npr. "Kupon 10% popusta na sve*") NIJE stavka jer nema vlastiti iznos
- iskorišteni bodovi, poklon-bon ili vaučer između međuzbroja i iznosa za platiti (npr. "Müller bodovi 5,75") su stavka s negativnim "total_price" u kategoriji stavke s najvećim iznosom
- redak popusta s POZITIVNIM iznosom ispod artikla (npr. "POPUST 1,50" ispod artikla čiji je "Iznos" već umanjen) samo je informacija o uštedi: NIJE stavka
- ništa ispod iznosa za platiti nije stavka: rekapitulacija PDV-a, povratna naknada ("Pov. naknada"), ukupni popust i ušteda samo su informacija i već su uračunati u stavke
- ako račun ima iznose bez PDV-a i s PDV-om (npr. stupci "Iznos bez PDV-a" i "Iznos s PDV-om"), "total_price" uzmi iz iznosa S PDV-om, i za artikle i za popust
""".strip()


# Kategorije troškova su podaci u bazi (tablica categories), a postavlja ih
# korisnik u čarobnjaku (/setup/categories) pri prvom pokretanju ili kasnije iz
# Postavki. DEFAULT_CATEGORIES je preporučeni skup: (naziv, opis, ikona), gdje je
# ikona ključ iz CATEGORY_ICON_LIBRARY. Baza stavki sprema doslovni naziv, pa
# čarobnjak pri preimenovanju prepisuje i stavke. Opisi ne smiju sadržavati
# vitičaste zagrade jer pravila idu kroz str.format() batch predloška.
DEFAULT_CATEGORIES = [
    ("Namirnice",
     "Hrana i bezalkoholna pića kupljena u trgovini, pekari, mesnici ili na tržnici: "
     "kruh, mlijeko, meso, voće i povrće, slatkiši, grickalice, kava i čaj za kuću, voda i sokovi.",
     "apple"),
    ("Kava, piće i duhan",
     "Kava i pića popijena u kafiću ili baru, alkoholna pića kupljena bilo gdje (pivo, vino, žestice), "
     "cigarete, duhan, e-cigarete i punjenja.",
     "coffee"),
    ("Dom i kućanstvo",
     "Potrošni materijal za kućanstvo (sredstva za čišćenje i pranje, toaletni papir, higijena i kozmetika, "
     "vrećice, žarulje, baterije) te dom i održavanje: popravci, alat, građevinski materijal, namještaj, "
     "kućanski aparati, posuđe, vrt, usluge majstora.",
     "house"),
    ("Ljubimci",
     "Sve za kućne ljubimce: hrana i poslastice, pijesak, oprema i igračke, veterinar, cijepljenje, "
     "lijekovi za životinje, šišanje, čuvanje.",
     "paw"),
    ("Zdravlje",
     "Lijekovi i dodaci prehrani iz ljekarne, participacije, liječnički pregledi i privatne ordinacije, "
     "stomatolog, laboratorij, fizioterapija, optika (naočale, leće), medicinska pomagala.",
     "pill"),
    ("Odjeća i obuća",
     "Odjeća, obuća, donje rublje, modni dodaci (torbe, remeni, nakit), popravak i kemijsko čišćenje "
     "odjeće i obuće. Oprema za određeni sport ide u Sport i rekreacija.",
     "shirt"),
    ("Djeca i obrazovanje",
     "Vrtić, škola i fakultet (školarine, udžbenici, školski pribor, ekskurzije, produženi boravak, "
     "školska kuhinja), dječje izvanškolske aktivnosti i treninzi, igračke te tečajevi i edukacije odraslih.",
     "backpack"),
    ("Sport i rekreacija",
     "Sportska oprema i obuća za sport, bicikli i oprema, teretana, bazen, članarine sportskih klubova "
     "i rekreacije odraslih, najam terena, skijaške karte.",
     "sneaker"),
    ("Prijevoz",
     "Gorivo i punjenje električnog auta, servis, dijelovi i gume, autopraonica, registracija i tehnički "
     "pregled, parking, cestarine i vinjete, javni gradski prijevoz, taksi. Osiguranje vozila ide u Osiguranje.",
     "car"),
    ("Osiguranje",
     "Sve police osiguranja: obvezno (AO) i kasko osiguranje vozila, osiguranje stana ili kuće, životno, "
     "dopunsko i dodatno zdravstveno, putno osiguranje.",
     "umbrella"),
    ("Telekom i pretplate",
     "Internet, fiksni i mobilni telefon, bonovi, TV paketi i HRT pristojba, streaming servisi "
     "(Netflix, Spotify, YouTube Premium, Disney+), pretplate na aplikacije, cloud i softver, "
     "digitalne članarine i pretplate na novine.",
     "phone"),
    ("Struja",
     "Računi za električnu energiju (HEP ili drugi opskrbljivač), akontacije i godišnji obračun.",
     "bolt"),
    ("Voda",
     "Računi za vodoopskrbu i odvodnju (voda, odvodnja, pročišćavanje otpadnih voda). "
     "Naknada za uređenje voda (NUV) ide u Naknada za vode.",
     "droplet"),
    ("Plin",
     "Računi za plin: akontacije i obračun prirodnog plina, plinske boce.",
     "flame"),
    ("Odvoz otpada",
     "Računi za odvoz i zbrinjavanje komunalnog otpada, službene vrećice za otpad, odvoz glomaznog otpada.",
     "trash"),
    ("Komunalna naknada",
     "Komunalna naknada koju grad ili općina naplaćuje za stan, kuću, garažu ili poslovni prostor "
     "(obično u ratama), te jednokratni komunalni doprinos pri gradnji ili legalizaciji.",
     "landmark"),
    ("Naknada za vode",
     "Naknada za uređenje voda (NUV) i ostale državne vodne naknade, najčešće na zasebnim uplatnicama "
     "u ratama, te jednokratni vodni doprinos pri gradnji.",
     "waves"),
    ("Slobodno vrijeme",
     "Putovanja i odmor (smještaj, karte za put, ture), izleti, restorani, ručkovi i večere vani "
     "(uključujući pića uz obrok), dostava hrane, kino, kazalište, koncerti, muzeji, knjige, hobiji, "
     "ulaznice za događanja.",
     "ticket"),
    ("Ostalo",
     "Pokloni i darovi, donacije, upravne pristojbe i takse, bankovne naknade i sve što ne pripada "
     "nijednoj drugoj kategoriji.",
     "package"),
]
# Zamjenska kategorija: uvijek postoji, uvijek zadnja i ne može se preimenovati
# ni obrisati (dashboard, grafikon i "bez kategorije" se oslanjaju na nju).
FALLBACK_CATEGORY = "Ostalo"

# Manji skup za korisnika koji ne želi 19 kategorija: režije su spojene, a
# kava, piće i duhan su raspoređeni prema mjestu kupnje.
BASIC_CATEGORIES = [
    ("Namirnice",
     "Hrana i pića kupljena u trgovini, pekari, mesnici ili na tržnici, uključujući alkoholna pića, "
     "cigarete i duhan.",
     "apple"),
    ("Dom i kućanstvo",
     "Sredstva za čišćenje i pranje, higijena i kozmetika, toaletni papir, žarulje, baterije, "
     "popravci, alat, namještaj, kućanski aparati, posuđe, vrt.",
     "house"),
    ("Zdravlje",
     "Lijekovi iz ljekarne, liječnički pregledi, stomatolog, laboratorij, optika, medicinska pomagala.",
     "pill"),
    ("Odjeća i obuća",
     "Odjeća, obuća, modni dodaci, popravak i kemijsko čišćenje odjeće i obuće.",
     "shirt"),
    ("Prijevoz",
     "Gorivo, servis i dijelovi, registracija, osiguranje vozila, parking, cestarine, "
     "javni prijevoz, taksi.",
     "car"),
    ("Režije",
     "Struja, voda, plin, odvoz otpada, komunalna naknada, naknada za vode, internet, "
     "telefon, TV i pretplate.",
     "bolt"),
    ("Slobodno vrijeme",
     "Kafići i restorani, dostava hrane, putovanja, izleti, kino, koncerti, knjige, hobiji, sport.",
     "ticket"),
    ("Ostalo",
     "Pokloni, donacije, pristojbe, bankovne naknade i sve što ne pripada nijednoj drugoj kategoriji.",
     "package"),
]

# Polazišta u čarobnjaku: ključ -> (naslov, opis, kategorije).
CATEGORY_PRESETS = {
    "preporuceno": ("Preporučeni skup", "19 detaljnih kategorija, režije razdvojene po vrsti.",
                    DEFAULT_CATEGORIES),
    "osnovno": ("Osnovni skup", "8 širih kategorija, režije u jednoj.", BASIC_CATEGORIES),
    "prazno": ("Od nule", "Samo Ostalo; sve ostale kategorije dodaješ sam.",
               [c for c in DEFAULT_CATEGORIES if c[0] == FALLBACK_CATEGORY]),
}

# Aktivne kategorije. Puni ih set_active_categories() (iz baze u init_db(),
# do tada preporučeni skup). Mijenjaju se NA MJESTU, jer Jinja globali i
# ostatak koda drže reference na ove iste objekte.
CATEGORIES: List[tuple] = []          # (naziv, opis)
CATEGORY_NAMES: List[str] = []
CATEGORY_DESCRIPTIONS: Dict[str, str] = {}
CATEGORY_ICON_KEYS: Dict[str, str] = {}  # naziv -> ključ iz CATEGORY_ICON_LIBRARY
CATEGORY_ICONS: Dict[str, str] = {}      # naziv -> unutarnji SVG
CATEGORY_ICON_SVG: Dict[str, str] = {}   # naziv -> cijeli <svg> (za JS na računu)

# Stari naziv -> novi naziv (preimenovanje kategorija 2026-10). Koristi se za
# migraciju postojećih stavki u bazi i za normalizaciju odgovora modela.
LEGACY_CATEGORY_RENAMES = {
    "Hrana": "Namirnice",
    "Cigarete, alkohol, kave,...": "Kava, piće i duhan",
    "Kućne potrepštine": "Dom i kućanstvo",
    "Kućni ljubimci": "Ljubimci",
    "Lijekovi, troškovi liječenja": "Zdravlje",
    "Škola i dječje aktivnosti": "Djeca i obrazovanje",
    "Sport": "Sport i rekreacija",
    "Automobili": "Prijevoz",
    "Osiguranja": "Osiguranje",
    "Internet/mobitel/TV": "Telekom i pretplate",
    "Smeće": "Odvoz otpada",
    "Komunalni doprinos": "Komunalna naknada",
    "Vodni doprinos": "Naknada za vode",
    "Putovanja, izleti, ručkovi": "Slobodno vrijeme",
}


def normalize_category(category: Optional[str]) -> Optional[str]:
    """Stari naziv kategorije prevodi u novi; ostalo vraća nepromijenjeno."""
    if category is None or category in CATEGORY_DESCRIPTIONS:
        return category
    new_name = LEGACY_CATEGORY_RENAMES.get(category)
    return new_name if new_name in CATEGORY_DESCRIPTIONS else category


# Primjeri u pravilima spominju konkretne kategorije, pa ulaze u prompt samo
# kad su sve spomenute kategorije aktivne (s preporučenim skupom prompt je isti
# kao prije čarobnjaka).
_GEMINI_CATEGORY_EXAMPLE_RULES = [
    (("Namirnice", "Dom i kućanstvo", "Kava, piće i duhan"),
     "- Kategoriju biraj prema opisu ispod, za SVAKU stavku zasebno: jedan račun može imati stavke u više kategorija "
     "(npr. trgovina: kruh u Namirnice, deterdžent u Dom i kućanstvo, pivo u Kava, piće i duhan)."),
    (("Kava, piće i duhan", "Slobodno vrijeme"),
     "- Na računu kafića ili restorana: kava i piće bez obroka idu u Kava, piće i duhan; jelo i pića uz obrok u Slobodno vrijeme."),
]
_GEMINI_CATEGORY_GENERIC_RULE = (
    "- Kategoriju biraj prema opisu ispod, za SVAKU stavku zasebno: jedan račun može imati stavke u više kategorija."
)


def _gemini_category_enum() -> str:
    return " | ".join(CATEGORY_NAMES)


def _gemini_category_rules() -> str:
    """Pravila i popis aktivnih kategorija za prompt (bez vitičastih zagrada)."""
    active = set(CATEGORY_NAMES)
    rules = [
        "PRAVILA ZA KATEGORIJU:",
        "- \"category\" mora biti TOČNO jedan od ovih naziva, doslovno kako je napisan (s razmacima i velikim početnim slovom).",
    ]
    examples = [text for needed, text in _GEMINI_CATEGORY_EXAMPLE_RULES if active.issuperset(needed)]
    if not examples or not examples[0].startswith("- Kategoriju biraj"):
        rules.append(_GEMINI_CATEGORY_GENERIC_RULE)
    rules.extend(examples)
    rules.append(f"- Ako nijedna kategorija ne odgovara, koristi {FALLBACK_CATEGORY}.")
    rules.append("Kategorije:")
    rules.extend(
        f"- {name}: {description}" if description else f"- {name}"
        for name, description in CATEGORIES
    )
    return "\n".join(rules)


def gemini_vision_prompt() -> str:
    """Prompt za jednu sliku, s trenutno aktivnim kategorijama."""
    return """
Pročitaj račun sa slike i vrati isključivo valjani JSON bez markdowna.
JSON shema:
{
  "items": [
    {
      "description": string,
      "category": \"""" + _gemini_category_enum() + """\" | null,
      "quantity": number | null,
      "unit_price": number | null,
      "total_price": number | null
    }
  ],
  "total": number | null,
  "date_candidates": [string],
  "date": "YYYY-MM-DD" | null,
  "time": "HH:MM[:SS]" | null
}
Pravila:
- decimalne zareze pretvori u točku
- nepoznate vrijednosti postavi na null
""".lstrip() + _GEMINI_DISCOUNT_RULES + "\n\n" + _GEMINI_DATE_RULES + "\n\n" + _gemini_category_rules()


def gemini_batch_prompt(n: int) -> str:
    """Prompt za n slika u jednom zahtjevu, s trenutno aktivnim kategorijama."""
    return _GEMINI_VISION_BATCH_PROMPT_TEMPLATE.replace(
        "__CATEGORY_ENUM__", _gemini_category_enum()
    ).format(n=n, discount_rules=_GEMINI_DISCOUNT_RULES, date_rules=_GEMINI_DATE_RULES,
             category_rules=_gemini_category_rules())


_GEMINI_VISION_BATCH_PROMPT_TEMPLATE = """
Dobit ćeš {n} slika računa, tim redoslijedom kojim su poslane (prva slika = index 0, druga = index 1, itd).
Za SVAKU sliku vrati zaseban objekt u polju "receipts", s poljem "index" koje odgovara redoslijedu slike.
Ako neku sliku ne možeš pročitati, svejedno vrati objekt za taj index s praznim "items": [] i "unreadable": true.

Vrati isključivo valjani JSON bez markdowna, ove strukture:
{{
  "receipts": [
    {{
      "index": number,
      "items": [
        {{
          "description": string,
          "category": "__CATEGORY_ENUM__" | null,
          "quantity": number | null,
          "unit_price": number | null,
          "total_price": number | null
        }}
      ],
      "total": number | null,
      "date_candidates": [string],
      "date": "YYYY-MM-DD" | null,
      "time": "HH:MM[:SS]" | null
    }}
  ]
}}
Pravila:
- decimalne zareze pretvori u točku
- nepoznate vrijednosti postavi na null
{discount_rules}
- datum određuj za SVAKU sliku zasebno, samo iz te slike

{date_rules}

{category_rules}
""".strip()


@dataclass
class ReceiptItem:
    description: str
    total_price: Optional[float]
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    category: Optional[str] = None


@dataclass
class ReceiptData:
    image: str
    language: str
    items: List[ReceiptItem]
    items_sum: float
    total: Optional[float]
    date: Optional[str]
    time: Optional[str]
    warranty: bool = False
    image_hash: Optional[str] = None


_THREAD_LOCAL = threading.local()
# ~68 output tokena po stavci → 4000 pokriva račun od ~60 stavki.
_GEMINI_OUTPUT_TOKENS_PER_RECEIPT = 4000
_GEMINI_MAX_OUTPUT_TOKENS = min(MAX_NEW_TOKENS, 8192)
_GEMINI_IMAGE_MAX_SIZE = (1400, 2600)
_GEMINI_RATE_LOCK = threading.Lock()
_GEMINI_RECENT_REQUESTS: deque[float] = deque()
_GEMINI_WINDOW_SECONDS = 60.0
_GEMINI_MAX_PER_WINDOW = max(1, GEMINI_REQUESTS_PER_MINUTE)
_GEMINI_MIN_INTERVAL_SECONDS = _GEMINI_WINDOW_SECONDS / _GEMINI_MAX_PER_WINDOW


def get_db_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str) -> None:
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT UNIQUE NOT NULL,
                language TEXT,
                total REAL,
                items_sum REAL,
                date DATE,
                time TIME,
                warranty INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Ensure warranty column exists for older schemas
        try:
            conn.execute("ALTER TABLE receipts ADD COLUMN warranty INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass

        # image_hash: sha256 izvornih bajtova slike (prije EXIF/resize/format obrade),
        # koristi se za otkrivanje da je ista datoteka već uvezena (vidi find_receipt_by_hash).
        try:
            conn.execute("ALTER TABLE receipts ADD COLUMN image_hash TEXT")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_receipts_image_hash ON receipts(image_hash)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS receipt_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                description TEXT NOT NULL,
                category TEXT,
                quantity REAL,
                unit_price REAL,
                total_price REAL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_receipt_items_receipt_id ON receipt_items(receipt_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_receipt_items_category ON receipt_items(category)"
        )
        # Kategorije koje je korisnik postavio u čarobnjaku. Prazna tablica =
        # čarobnjak još nije završen (web sučelje tada prvo otvara /setup/categories).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS categories (
                name TEXT PRIMARY KEY,
                position INTEGER NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                icon TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.commit()

        _migrate_legacy_data_json(conn)
        _seed_categories_for_existing_data(conn)
        _activate_categories(conn)
        _migrate_category_names(conn)
        _repair_manual_placeholders(conn)
    finally:
        conn.close()


def _seed_categories_for_existing_data(conn: sqlite3.Connection) -> None:
    """Baza koja već ima stavke, a nema tablicu kategorija popunjenu, nastala je
    prije čarobnjaka: dobiva preporučeni skup (isti kao dotad u kodu), pa
    postojeći korisnik ne vidi čarobnjak. Nova, prazna baza ostaje bez
    kategorija i web sučelje otvara čarobnjak."""
    if conn.execute("SELECT 1 FROM categories LIMIT 1").fetchone():
        return
    if not conn.execute("SELECT 1 FROM receipt_items LIMIT 1").fetchone():
        return
    _write_category_rows(conn, DEFAULT_CATEGORIES)
    conn.commit()
    log_progress("Kategorije: postojeća baza dobila je preporučeni skup kategorija.")


def _write_category_rows(conn: sqlite3.Connection, rows: List[tuple]) -> None:
    conn.execute("DELETE FROM categories")
    conn.executemany(
        "INSERT INTO categories (name, position, description, icon) VALUES (?, ?, ?, ?)",
        [(name, position, description, icon) for position, (name, description, icon) in enumerate(rows)],
    )


def _read_category_rows(conn: sqlite3.Connection) -> List[tuple]:
    return [
        (row["name"], row["description"], row["icon"])
        for row in conn.execute("SELECT name, description, icon FROM categories ORDER BY position, name")
    ]


def _activate_categories(conn: sqlite3.Connection) -> None:
    """Učitaj kategorije iz baze u aktivne (prompt, dashboard, obrasci).
    Bez spremljenih kategorija (čarobnjak nije završen, npr. CLI na novoj bazi)
    vrijedi preporučeni skup, ali se ne zapisuje u bazu."""
    rows = _read_category_rows(conn)
    set_active_categories(rows or DEFAULT_CATEGORIES)


def categories_configured(db_path: str) -> bool:
    conn = get_db_connection(db_path)
    try:
        return conn.execute("SELECT 1 FROM categories LIMIT 1").fetchone() is not None
    finally:
        conn.close()


def category_item_counts(db_path: str) -> Dict[str, int]:
    """Broj stavki po nazivu kategorije (za upozorenja u čarobnjaku)."""
    conn = get_db_connection(db_path)
    try:
        return {
            row["category"]: row["n"]
            for row in conn.execute(
                "SELECT category, COUNT(*) AS n FROM receipt_items "
                "WHERE category IS NOT NULL GROUP BY category"
            )
        }
    finally:
        conn.close()


def save_categories(db_path: str, rows: List[tuple], renames: Dict[str, str], removed: List[str]) -> int:
    """Spremi kategorije iz čarobnjaka i prepiši postojeće stavke, sve u jednoj
    transakciji. renames: stari naziv -> novi; removed: obrisane kategorije,
    njihove stavke prelaze u FALLBACK_CATEGORY. Vraća broj promijenjenih stavki.

    Preimenovanja idu preko privremenih naziva, pa zamjena (A -> B, B -> A) i
    preimenovanje u naziv upravo obrisane kategorije rade ispravno."""
    conn = get_db_connection(db_path)
    changed = 0
    try:
        for name in removed:
            changed += conn.execute(
                "UPDATE receipt_items SET category = ? WHERE category = ?",
                (FALLBACK_CATEGORY, name),
            ).rowcount
        temp_names = {}
        for old_name in renames:
            temp_names[old_name] = f"\x00rename:{uuid4().hex}"
            changed += conn.execute(
                "UPDATE receipt_items SET category = ? WHERE category = ?",
                (temp_names[old_name], old_name),
            ).rowcount
        for old_name, new_name in renames.items():
            conn.execute(
                "UPDATE receipt_items SET category = ? WHERE category = ?",
                (new_name, temp_names[old_name]),
            )
        _write_category_rows(conn, rows)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    set_active_categories(rows)
    return changed


def _migrate_category_names(conn: sqlite3.Connection) -> None:
    """Preimenuje stare nazive kategorija u receipt_items prema
    LEGACY_CATEGORY_RENAMES. Idempotentno: kad starih naziva nema, ništa ne mijenja.
    Preskače par kad je stari naziv opet aktivna kategorija (korisnik ga je sam
    stvorio u čarobnjaku) ili novi naziv nije aktivan."""
    changed = 0
    for old_name, new_name in LEGACY_CATEGORY_RENAMES.items():
        if old_name in CATEGORY_DESCRIPTIONS or new_name not in CATEGORY_DESCRIPTIONS:
            continue
        cur = conn.execute(
            "UPDATE receipt_items SET category = ? WHERE category = ?",
            (new_name, old_name),
        )
        changed += cur.rowcount
    conn.commit()
    if changed:
        log_progress(f"Migracija kategorija: preimenovano {changed} stavki na nove nazive kategorija.")


def _repair_manual_placeholders(conn: sqlite3.Connection) -> None:
    """Vraća oznaku manual://<id> računima kojima ju je starija verzija spremila
    kao apsolutnu putanju (/…/manual:/<id>). Idempotentno."""
    fixed = 0
    for row in conn.execute("SELECT id, image_path FROM receipts WHERE image_path LIKE '%manual:%'").fetchall():
        match = re.search(r"[/\\]manual:[/\\]+([^/\\]+)$", row["image_path"])
        if _is_placeholder(row["image_path"]) or not match:
            continue
        fixed += conn.execute(
            "UPDATE OR IGNORE receipts SET image_path = ? WHERE id = ?", (f"manual://{match.group(1)}", row["id"])
        ).rowcount
    conn.commit()
    if fixed:
        log_progress(f"Popravljene oznake ručnih računa (manual://): {fixed}.")


def _migrate_legacy_data_json(conn: sqlite3.Connection) -> None:
    """Jednokratna migracija sa starije sheme (data_json/json_path blob) na
    normalizirane retke u receipt_items. Sigurno se poziva i kad stupci
    data_json/json_path ne postoje (no-op)."""
    existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(receipts)")}
    if "data_json" not in existing_columns:
        return

    cur = conn.execute("SELECT id, data_json FROM receipts")
    rows = cur.fetchall()
    for row in rows:
        already_has_items = conn.execute(
            "SELECT 1 FROM receipt_items WHERE receipt_id = ? LIMIT 1", (row["id"],)
        ).fetchone()
        if already_has_items:
            continue
        try:
            data = json.loads(row["data_json"]) if row["data_json"] else {}
        except json.JSONDecodeError:
            data = {}
        for position, item in enumerate(data.get("items", [])):
            conn.execute(
                """
                INSERT INTO receipt_items
                    (receipt_id, position, description, category, quantity, unit_price, total_price)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    position,
                    item.get("description") or "",
                    item.get("category"),
                    _to_optional_float(item.get("quantity")),
                    _to_optional_float(item.get("unit_price")),
                    _to_optional_float(item.get("total_price")),
                ),
            )
    conn.commit()

    sqlite_version = tuple(int(part) for part in sqlite3.sqlite_version.split("."))
    if sqlite_version >= (3, 35, 0):
        for column in ("data_json", "json_path"):
            if column in existing_columns:
                try:
                    conn.execute(f"ALTER TABLE receipts DROP COLUMN {column}")
                except sqlite3.OperationalError:
                    pass
        conn.commit()


def _replace_receipt_items(conn: sqlite3.Connection, receipt_id: int, items: List[dict]) -> None:
    """Zamijeni sve stavke računa novim skupom (unutar postojeće transakcije)."""
    conn.execute("DELETE FROM receipt_items WHERE receipt_id = ?", (receipt_id,))
    conn.executemany(
        """
        INSERT INTO receipt_items
            (receipt_id, position, description, category, quantity, unit_price, total_price)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                receipt_id,
                position,
                item.get("description") or "",
                item.get("category"),
                _to_optional_float(item.get("quantity")),
                _to_optional_float(item.get("unit_price")),
                _to_optional_float(item.get("total_price")),
            )
            for position, item in enumerate(items)
        ],
    )


def fetch_receipt_items(receipt_id: int, db_path: str) -> List[dict]:
    conn = get_db_connection(db_path)
    try:
        cur = conn.execute(
            """
            SELECT description, category, quantity, unit_price, total_price
            FROM receipt_items
            WHERE receipt_id = ?
            ORDER BY position ASC
            """,
            (receipt_id,),
        )
        return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


def fetch_receipt_payload(row: sqlite3.Row, db_path: str) -> dict:
    """Rekonstruira payload dict (image/language/items/...) iz normaliziranih
    stupaca — isti oblik koji su template-i prije dobivali iz data_json bloba."""
    return {
        "image": row["image_path"],
        "language": row["language"],
        "items": fetch_receipt_items(row["id"], db_path),
        "items_sum": row["items_sum"],
        "total": row["total"],
        "date": row["date"],
        "time": row["time"],
        "warranty": bool(row["warranty"]),
    }


def save_receipt_to_db(receipt: ReceiptData, db_path: str) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_db_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO receipts (image_path, language, total, items_sum, date, time, warranty, image_hash, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_path) DO UPDATE SET
                language=excluded.language,
                total=excluded.total,
                items_sum=excluded.items_sum,
                date=excluded.date,
                time=excluded.time,
                warranty=excluded.warranty,
                image_hash=excluded.image_hash,
                updated_at=excluded.updated_at
            RETURNING id
            """,
            (
                receipt.image,
                receipt.language,
                receipt.total,
                receipt.items_sum,
                receipt.date,
                receipt.time,
                1 if receipt.warranty else 0,
                receipt.image_hash,
                now,
                now,
            ),
        )
        receipt_id = cur.fetchone()["id"]
        _replace_receipt_items(conn, receipt_id, [asdict(item) for item in receipt.items])
        conn.commit()
    finally:
        conn.close()


_PLACEHOLDER_PREFIXES = ("manual://", "excel://")


def _is_placeholder(path: Optional[str]) -> bool:
    """Računi bez slike u image_path nose oznaku (manual://, excel://), a ne putanju."""
    return (path or "").startswith(_PLACEHOLDER_PREFIXES)


def _currency_for_date(value: Optional[str]) -> str:
    """Oznaka valute za prikaz: računi prije 2023. su u kunama (nema stupca valute)."""
    iso = _normalize_date_for_db(value)
    return "kn" if iso and iso < "2023-01-01" else "€"


def fetch_item_previews(db_path: str, receipt_ids: List[int], limit: int = 5) -> Dict[int, str]:
    """Prvih `limit` stavki po računu za popis računa na dashboardu (stupac
    "Stavke računa" i mobilne kartice), npr. "Mlijeko, Kruh, Jogurt, Sir, Med,..."
    — ",..." znači da račun ima još stavki. Upiti u komadima (SQLite limit varijabli)."""
    previews: Dict[int, List[str]] = {}
    counts: Dict[int, int] = {}
    if not receipt_ids:
        return {}
    conn = get_db_connection(db_path)
    try:
        for start in range(0, len(receipt_ids), 500):
            chunk = receipt_ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in conn.execute(
                f"SELECT receipt_id, description FROM receipt_items "
                f"WHERE receipt_id IN ({placeholders}) ORDER BY receipt_id, position, id",
                chunk,
            ):
                rid = row["receipt_id"]
                counts[rid] = counts.get(rid, 0) + 1
                if len(previews.setdefault(rid, [])) < limit and row["description"]:
                    previews[rid].append(row["description"])
    finally:
        conn.close()
    result = {}
    for rid, names in previews.items():
        more = counts[rid] > len(names)
        result[rid] = ", ".join(names) + (",..." if more else "")
    return result


def fetch_all_receipts(
    db_path: str,
    sort_by: str = "updated_at",
    direction: str = "desc",
    limit: Optional[int] = None,
    filters: Optional[dict] = None,
) -> List[sqlite3.Row]:
    allowed_columns = {"id", "image_path", "total", "items_sum", "date", "time", "updated_at", "warranty"}
    sort_column = sort_by if sort_by in allowed_columns else "updated_at"
    sort_direction = "ASC" if direction.lower() == "asc" else "DESC"

    filter_clauses = []
    params: List[object] = []
    if filters:
        date_from = _normalize_date_for_db(filters.get("date_from"))
        date_to = _normalize_date_for_db(filters.get("date_to"))
        warranty = filters.get("warranty")
        total_min = filters.get("total_min")
        total_max = filters.get("total_max")
        if date_from:
            filter_clauses.append("date >= ?")
            params.append(date_from)
        if date_to:
            filter_clauses.append("date <= ?")
            params.append(date_to)
        if warranty in {"0", "1"}:
            filter_clauses.append("warranty = ?")
            params.append(int(warranty))
        if total_min is not None:
            filter_clauses.append("total >= ?")
            params.append(total_min)
        if total_max is not None:
            filter_clauses.append("total <= ?")
            params.append(total_max)
        item_search = filters.get("item_search")
        if item_search:
            filter_clauses.append(
                """EXISTS (
                    SELECT 1 FROM receipt_items ri
                    WHERE ri.receipt_id = receipts.id
                    AND (ri.description LIKE ? OR ri.category LIKE ?)
                )"""
            )
            params.append(f"%{item_search}%")
            params.append(f"%{item_search}%")

    where_clause = f"WHERE {' AND '.join(filter_clauses)}" if filter_clauses else ""

    conn = get_db_connection(db_path)
    try:
        query_params = list(params)
        limit_clause = ""
        if limit is not None:
            limit_clause = " LIMIT ?"
            query_params.append(limit)
        cur = conn.execute(
            f"""
            SELECT id, image_path, total, items_sum, date, time, warranty, updated_at
            FROM receipts
            {where_clause}
            ORDER BY {sort_column} {sort_direction}{limit_clause}
            """,
            tuple(query_params),
        )
        return cur.fetchall()
    finally:
        conn.close()


def category_month_summary(db_path: str, year: int) -> tuple[dict, List[float]]:
    summary = {category: [0.0] * 12 for category in CATEGORY_NAMES}

    conn = get_db_connection(db_path)
    try:
        cur = conn.execute(
            """
            SELECT r.date AS entry_date, ri.category AS category, ri.total_price AS total_price
            FROM receipts r
            JOIN receipt_items ri ON ri.receipt_id = r.id
            """
        )
        rows = cur.fetchall()
        for row in rows:
            entry_date = row["entry_date"]
            if not entry_date:
                continue
            parsed = _parse_date(entry_date)
            if parsed is None or parsed.year != year:
                continue
            month_index = parsed.month - 1
            category = row["category"] or "Ostalo"
            total_price = row["total_price"] or 0.0
            if category not in summary:
                summary[category] = [0.0] * 12
            summary[category][month_index] += float(total_price or 0.0)
    finally:
        conn.close()
    monthly_totals = [0.0] * 12
    for values in summary.values():
        for idx, value in enumerate(values):
            monthly_totals[idx] += value
    return summary, monthly_totals


# Boje složenog grafikona: prvih 5 boja validirane kategorijske palete (dataviz
# skill), dodijeljene po RANGU unutar mjeseca (najveća kategorija mjeseca = prva
# boja, ...). Ista kategorija može u različitim mjesecima imati različitu boju —
# namjerno: koja je koja kaže oblačić na hover/dodir. "Ostalo" i sve izvan top 5
# idu u sivu "Ostale kategorije".
YEAR_CHART_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
YEAR_CHART_OTHER_COLOR = "#9aa196"
FALLBACK_OTHER_CATEGORY = "Ostalo"
YEAR_CHART_TOP_N = len(YEAR_CHART_COLORS)


def build_year_chart(monthly_totals: List[float], category_summary: Dict[str, List[float]]) -> Optional[dict]:
    """Podaci za grafikon "Po mjesecima" na dashboardu (odabrana godina). Crta ga
    JS u pregledniku u tri načina: ukupno, složeno po kategorijama, jedna
    kategorija. None kad u godini nema ništa."""
    if sum(monthly_totals) <= 0:
        return None
    categories = [
        {"name": name, "values": [round(v, 2) for v in values]}
        for name, values in category_summary.items()
        if sum(values) > 0
    ]
    return {
        "totals": [round(v, 2) for v in monthly_totals],
        "categories": categories,
        "colors": YEAR_CHART_COLORS,
        "other_color": YEAR_CHART_OTHER_COLOR,
        "other_name": FALLBACK_OTHER_CATEGORY,
        "top_n": YEAR_CHART_TOP_N,
    }


def format_money(value: float, year: Optional[int] = None) -> str:
    """Iznos s točkom za tisućice i zarezom za decimale: 7.363,20 € (kn prije 2023.)."""
    text = f"{value:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return text + (" kn" if year is not None and year < 2023 else " €")


def _sparkline_points(values: List[float], width: int = 84, height: int = 22) -> str:
    """Točke za <polyline> malog grafikona trenda (12 mjeseci), skalirano na red."""
    peak = max(values) or 1.0
    step = width / (len(values) - 1)
    return " ".join(
        f"{i * step:.1f},{height - 2 - (v / peak) * (height - 4):.1f}" for i, v in enumerate(values)
    )


def build_dashboard_stats(
    year: int,
    monthly_totals: List[float],
    category_summary: Dict[str, List[float]],
    previous_totals: Optional[List[float]],
    today: Optional[date] = None,
) -> Optional[dict]:
    """Brojke za kartice, udjele kategorija, trendove i toplinsku tablicu na
    početnoj. Usporedba s prošlom godinom uzima samo završene mjesece tekuće
    godine, da napola prošao mjesec ne iskrivi postotak."""
    total = sum(monthly_totals)
    if total <= 0:
        return None
    today = today or date.today()
    months_with_data = [i for i, v in enumerate(monthly_totals) if v > 0]
    is_current = year == today.year

    # Usporedba s prošlom godinom
    comparison = None
    if previous_totals and sum(previous_totals) > 0:
        months = range(today.month - 1) if is_current else range(12)
        span = list(months)
        if span:
            this_part = sum(monthly_totals[i] for i in span)
            prev_part = sum(previous_totals[i] for i in span)
            if prev_part > 0:
                label = (f"{MONTH_SHORT[span[0]].lower()}.–{MONTH_SHORT[span[-1]].lower()}."
                         if is_current and len(span) < 12 else "cijela godina")
                comparison = {"change": (this_part - prev_part) / prev_part * 100,
                              "label": f"u odnosu na {year - 1} ({label})"}

    # Treća kartica: tekući mjesec (tekuća godina) ili najskuplji mjesec
    if is_current:
        mi = today.month - 1
        prev_value = monthly_totals[mi - 1] if mi > 0 else (previous_totals[11] if previous_totals else 0)
        month_card = {"title": f"{MONTH_NAMES[mi]} {year}", "value": monthly_totals[mi],
                      "note": f"prošli mjesec {format_money(prev_value, year)}", "partial": True}
    else:
        mi = max(range(12), key=lambda i: monthly_totals[i])
        month_card = {"title": "Najskuplji mjesec", "value": monthly_totals[mi],
                      "note": MONTH_NAMES[mi], "partial": False}

    totals_by_cat = sorted(((sum(v), name) for name, v in category_summary.items() if sum(v) > 0), reverse=True)
    shares = [{"name": name, "value": value, "share": value / total * 100} for value, name in totals_by_cat]
    top_n = 7
    if len(shares) > top_n + 1:
        rest = shares[top_n:]
        shares = shares[:top_n] + [{"name": None, "value": sum(r["value"] for r in rest),
                                    "share": sum(r["share"] for r in rest), "count": len(rest)}]
    cell_peak = max((v for values in category_summary.values() for v in values), default=0) or 1.0
    return {
        "total": total,
        "comparison": comparison,
        "average": total / len(months_with_data),
        "months_with_data": len(months_with_data),
        "month_card": month_card,
        "top_category": shares[0] if shares and shares[0]["name"] else None,
        "shares": shares,
        "share_peak": max(s["value"] for s in shares),
        "sparks": {name: _sparkline_points(values) for name, values in category_summary.items() if sum(values) > 0},
        "heat": {name: [round(v / cell_peak, 3) for v in values] for name, values in category_summary.items()},
        "current_month": (today.month - 1) if is_current else None,
    }


def fetch_category_items_for_month(
    db_path: str,
    year: int,
    month: int,
    category: str,
) -> List[dict]:
    """
    Vrati sve stavke iz svih računa za zadani year+month i zadanu kategoriju.
    Svaka stavka nosi i ID računa, datum i vrijeme radi lakšeg klikanja natrag.
    """
    items: List[dict] = []
    conn = get_db_connection(db_path)
    try:
        cur = conn.execute(
            """
            SELECT r.id AS receipt_id, r.date AS entry_date, r.time AS entry_time,
                   ri.description AS description, ri.category AS category,
                   ri.quantity AS quantity, ri.unit_price AS unit_price, ri.total_price AS total_price
            FROM receipts r
            JOIN receipt_items ri ON ri.receipt_id = r.id
            """
        )
        for row in cur:
            entry_date = row["entry_date"]
            if not entry_date:
                continue

            parsed = _parse_date(entry_date)
            if parsed is None:
                continue

            if parsed.year != year or parsed.month != month:
                continue

            item_category = row["category"] or "Ostalo"
            if item_category != category:
                continue

            items.append(
                {
                    "receipt_id": row["receipt_id"],
                    "description": row["description"] or "",
                    "category": item_category,
                    "quantity": row["quantity"],
                    "unit_price": row["unit_price"],
                    "total_price": row["total_price"],
                    "raw_date": entry_date,
                    "time": row["entry_time"],
                }
            )
    finally:
        conn.close()

    # Sortiraj po datumu/vremenu čisto radi UX-a
    items.sort(key=lambda x: (x["raw_date"] or "", x["time"] or ""))
    return items



def fetch_years(db_path: str) -> List[int]:
    conn = get_db_connection(db_path)
    try:
        cur = conn.execute("SELECT date FROM receipts WHERE date IS NOT NULL")
        years = set()
        for (date_value,) in cur:
            parsed = _parse_date(date_value)
            if parsed:
                years.add(parsed.year)
        return sorted(years)
    finally:
        conn.close()


def fetch_receipt_record(receipt_id: int, db_path: str) -> sqlite3.Row:
    conn = get_db_connection(db_path)
    try:
        cur = conn.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,))
        row = cur.fetchone()
        return row
    finally:
        conn.close()


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _client_hash_or_none(value: Optional[str]) -> Optional[str]:
    """sha256 izvorne datoteke koji je izračunao preglednik prije smanjivanja
    slike (CLIENT_RESIZE_JS); None ako ga nema ili nije valjan hex."""
    value = (value or "").strip().lower()
    return value if _SHA256_HEX_RE.match(value) else None


def _sha256_of_file(path: str) -> str:
    """Sha256 sadržaja datoteke. Mora se zvati NA IZVORNIM bajtovima, prije
    normalize_image_orientation/ensure_gemini_compatible_image/resize_image —
    te funkcije mijenjaju sadržaj datoteke, pa bi hash izračunat nakon njih
    promašio duplikat kod ponovnog uploada iste izvorne slike."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_receipt_by_hash(image_hash: Optional[str], db_path: str) -> Optional[sqlite3.Row]:
    """Vrati postojeći račun s istim image_hash (bajt-identična slika već uvezena), ili None."""
    if not image_hash:
        return None
    conn = get_db_connection(db_path)
    try:
        return conn.execute(
            "SELECT id, date, total FROM receipts WHERE image_hash = ? LIMIT 1",
            (image_hash,),
        ).fetchone()
    finally:
        conn.close()


def update_receipt_record(receipt_id: int, data: dict, db_path: str) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE receipts
            SET total = ?, items_sum = ?, date = ?, time = ?, warranty = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                data.get("total"),
                data.get("items_sum"),
                data.get("date"),
                data.get("time"),
                1 if data.get("warranty") else 0,
                now,
                receipt_id,
            ),
        )
        _replace_receipt_items(conn, receipt_id, data.get("items", []))
        conn.commit()
    finally:
        conn.close()


def delete_receipt_record(receipt_id: int, db_path: str) -> None:
    """Briše račun iz baze; receipt_items se briše automatski (ON DELETE CASCADE, FK uključen)."""
    conn = get_db_connection(db_path)
    try:
        conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
        conn.commit()
    finally:
        conn.close()


def ensure_gemini_compatible_image(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return image_path

    target_path = os.path.splitext(image_path)[0] + ".jpg"
    with Image.open(image_path) as img:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(target_path, format="JPEG", optimize=True, quality=88)
    try:
        os.remove(image_path)
    except OSError:
        pass
    return target_path

def resize_image(image_path: str, max_size: tuple[int, int] = None) -> None:
    """
    Smanjuje sliku proporcionalno tako da širina/visina ne prelaze max_size.
    Ako je slika već manja od tih dimenzija – ne radi ništa.
    max_size dolazi iz configa ako nije ručno zadano.
    """

    if max_size is None:
        max_size = DEFAULT_RESIZE_MAX

    max_w, max_h = max_size

    try:
        with Image.open(image_path) as img:
            w, h = img.size

            # Ako je već dovoljno mala
            if w <= max_w and h <= max_h:
                return

            scale = min(max_w / w, max_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = img.resize((new_w, new_h), Image.LANCZOS)

            # Ako je PNG → spremi kao PNG bez quality parametra
            if image_path.lower().endswith(".png"):
                resized.save(image_path, optimize=True)
            else:
                # Za JPG/WebP/TIF → koristimo kvalitetu
                resized.save(image_path, optimize=True, quality=85)

    except Exception as exc:
        # Ne prekida rad aplikacije
        log_progress(f"Neuspjelo smanjenje slike '{image_path}': {exc}")



def rotate_image_file(image_path: str, direction: str = "right") -> None:
    """
    Rotira sliku za 90° ulijevo ili udesno.
    direction: "left" ili "right" (default: "right")
    """
    try:
        with Image.open(image_path) as img:
            if direction == "left":
                angle = 90
            else:
                # "right" ili bilo što drugo -> udesno
                angle = -90
            img = img.rotate(angle, expand=True)
            img.save(image_path)
    except Exception as exc:
        log_progress(f"Neuspjela rotacija slike '{image_path}' ({direction}): {exc}")



def normalize_image_orientation(image_path: str) -> None:
    """
    Normalizira orijentaciju slike prema EXIF oznaci (ako postoji),
    i sprema rezultat nazad. Nakon ovoga pikseli su 'kako treba',
    a EXIF orijentacija više ne utječe na prikaz.
    """
    try:
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            img.save(image_path)
    except Exception as exc:
        log_progress(f"Neuspjelo normaliziranje orijentacije '{image_path}': {exc}")


def _clean_string(value: Optional[object]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        value = f"{value}"
    text = str(value).strip()
    return text or None


def _to_optional_float(value: Optional[object]) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _format_decimal(value: Optional[float], decimals: int = 2) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}".replace(".", ",")


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*", "", stripped, count=1).strip()
        if stripped.endswith("```"):
            stripped = stripped[: stripped.rfind("```")].strip()
    return stripped


def _extract_json_object(s: str) -> str | None:
    """
    Pokušaj izvući jedan JSON objekt {...} iz stringa, uzimajući u obzir ugniježđene
    zagrade i string literal-e. Ne oslanja se na regex ".*" koji zna biti previše pohlepan.
    """
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i, ch in enumerate(s[start:], start=start):
        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    return None


def _truncate_broken_items_array(s: str, key: str = '"items"') -> str:
    """
    Ako postoji polje "items": [ ... ] (ili "receipts": [ ... ] za batch odgovore,
    gdje svaki element sam sadrži svoj ugniježđeni "items": [...]) i zadnji
    element liste je napola (ili je model nakon toga nastavio brbljati),
    odreži sve iza zadnjeg POTPUNO zatvorenog top-level elementa te liste,
    zatvori listu, pa zatvori sve zagrade koje su bile otvorene prije nje.

    Depth-aware (prati ugnježđivanje i ignorira zagrade unutar stringova) —
    naivan rfind("]") bi za "receipts" slučaj znao pogoditi zatvaranje
    UNUTARNJEG "items" niza umjesto vanjskog "receipts" niza.

    Ideja: bolje izgubiti 1 polu-razvijeni element nego cijeli JSON.
    """
    key_idx = s.find(key)
    if key_idx == -1:
        return s

    bracket_start = s.find("[", key_idx)
    if bracket_start == -1:
        return s

    depth = 0
    in_string = False
    escape = False
    last_complete_end = None
    for i in range(bracket_start + 1, len(s)):
        ch = s[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            if ch == "}" and depth == 1:
                last_complete_end = i
            depth -= 1
            if depth <= 0 and ch == "]":
                # Lista se čisto zatvorila — ništa nije bilo slomljeno.
                return s

    if last_complete_end is None:
        return s

    prefix = s[:bracket_start]
    open_count = 0
    p_in_string = False
    p_escape = False
    for ch in prefix:
        if p_escape:
            p_escape = False
            continue
        if ch == "\\":
            p_escape = True
            continue
        if ch == '"':
            p_in_string = not p_in_string
            continue
        if p_in_string:
            continue
        if ch in "{[":
            open_count += 1
        elif ch in "}]":
            open_count -= 1

    # Sve zagrade otvorene prije ove liste su, za naš JSON oblik
    # ({"items"/"receipts": [...]} , po potrebi ugniježđeno), uvijek objekti.
    new_s = prefix + s[bracket_start : last_complete_end + 1] + "]" + ("}" * max(open_count, 0))

    return re.sub(r",(\s*[}\]])", r"\1", new_s)


def _repair_json_str(s: str) -> str:
    """
    Pokušaj “popraviti” tipične sitne greške:
    - u tekstu ima svega i svačega prije/iza JSON-a → uzmi samo objekt
    - trailing comma:  {...,} ili [...,]
    """
    s = s.strip()

    # uzmi samo dio od prvog '{' do zadnjeg '}' ako ništa pametnije ne znamo
    extracted = _extract_json_object(s)
    if extracted is not None:
        s = extracted
    else:
        first = s.find("{")
        last = s.rfind("}")
        if first != -1 and last != -1 and last > first:
            s = s[first : last + 1]

    # makni višak zareza prije '}' ili ']'
    s = re.sub(r",(\s*[}\]])", r"\1", s)

    return s


def parse_llm_json(text: str, key: str = '"items"') -> dict:
    """
    Pokušaj više puta parsirati JSON:

    1) direktno (ako model već vraća čist JSON, nakon skidanja code fencea)
    2) “repair” tipične greške (višak teksta, trailing comma, ...)
    3) odreži zadnji napola napisani element niza `key` ("items", ili "receipts"
       za batch odgovore s više slika)

    Ako sve padne, digne ValueError s originalnim sadržajem (skraćenim u poruci).
    """
    stripped = _strip_code_fences(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    repaired = _repair_json_str(stripped)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    salvaged = _truncate_broken_items_array(repaired, key=key)
    try:
        return json.loads(salvaged)
    except json.JSONDecodeError as exc:
        preview = text if len(text) <= 1200 else text[:1200] + "... [skraceno]"
        raise ValueError(
            f"LLM response is not valid JSON ni nakon pokušaja popravka: {exc}\n\nSirovi odgovor modela:\n{preview}"
        )


def _guess_mime_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".png"}:
        return "image/png"
    if ext in {".webp"}:
        return "image/webp"
    if ext in {".jpg", ".jpeg", ".jfif"}:
        return "image/jpeg"
    # fallback – većina računa će biti jpg/png, ali neka
    return "image/jpeg"


class GeminiDailyQuotaExceeded(RuntimeError):
    """Iscrpljena dnevna Gemini kvota — retry nema smisla, čekaj do reset-a."""

    def __init__(self, reason: str, retry_after_seconds: Optional[float] = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


def _gemini_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "gemini_session", None)
    if session is not None:
        return session

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.4,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"POST"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    _THREAD_LOCAL.gemini_session = session
    return session


def _reserve_gemini_request_slot() -> None:
    """Klizni prozor: najviše _GEMINI_MAX_PER_WINDOW zahtjeva u 60 s, uz razmak između njih."""
    with _GEMINI_RATE_LOCK:
        while True:
            now = time.monotonic()
            cutoff = now - _GEMINI_WINDOW_SECONDS
            while _GEMINI_RECENT_REQUESTS and _GEMINI_RECENT_REQUESTS[0] <= cutoff:
                _GEMINI_RECENT_REQUESTS.popleft()

            if len(_GEMINI_RECENT_REQUESTS) >= _GEMINI_MAX_PER_WINDOW:
                # Prozor je pun – čekaj da najstariji zahtjev ispadne iz njega
                time.sleep(_GEMINI_RECENT_REQUESTS[0] + _GEMINI_WINDOW_SECONDS - now + 0.5)
                continue

            if _GEMINI_RECENT_REQUESTS:
                since_last = now - _GEMINI_RECENT_REQUESTS[-1]
                if since_last < _GEMINI_MIN_INTERVAL_SECONDS:
                    time.sleep(_GEMINI_MIN_INTERVAL_SECONDS - since_last)
                    continue

            _GEMINI_RECENT_REQUESTS.append(now)
            return


def _gemini_error_object(payload: object) -> dict:
    """Sigurno izvuci `error` objekt iz Gemini odgovora (prazan dict ako ga nema)."""
    if not isinstance(payload, dict):
        return {}
    error = payload.get("error")
    return error if isinstance(error, dict) else {}


def _gemini_error_details(payload: object) -> List[dict]:
    """Vrati `error.details` unose koji su dictovi (prazna lista ako ih nema)."""
    details = _gemini_error_object(payload).get("details")
    if not isinstance(details, list):
        return []
    return [detail for detail in details if isinstance(detail, dict)]


def _parse_retry_delay_seconds(response: requests.Response) -> float:
    default_delay = _GEMINI_MIN_INTERVAL_SECONDS
    try:
        payload = response.json()
    except ValueError:
        payload = None

    for detail in _gemini_error_details(payload):
        retry_value = detail.get("retryDelay")
        if isinstance(retry_value, str) and retry_value.endswith("s"):
            try:
                return max(float(retry_value[:-1]), 0.5)
            except ValueError:
                continue

    text = response.text or ""
    match = re.search(r"Please retry in ([0-9]+(?:\.[0-9]+)?)s", text)
    if match:
        try:
            return max(float(match.group(1)), 0.5)
        except ValueError:
            pass
    return default_delay


def _summarize_429_reason(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "")[:200]

    message = _gemini_error_object(payload).get("message", "")
    quota_id = ""
    quota_metric = ""
    for detail in _gemini_error_details(payload):
        violations = detail.get("violations")
        if not isinstance(violations, list):
            continue
        for violation in violations:
            if isinstance(violation, dict):
                quota_id = violation.get("quotaId") or quota_id
                quota_metric = violation.get("quotaMetric") or quota_metric

    parts = [part for part in (quota_id, quota_metric, message) if part]
    summary = " | ".join(parts) if parts else (response.text or "")
    return summary[:300]


def _classify_429(response: requests.Response) -> tuple[bool, str, float]:
    """Vrati (is_daily_quota, reason_summary, retry_after_seconds)."""
    reason = _summarize_429_reason(response)
    retry_after = _parse_retry_delay_seconds(response)
    is_daily = (
        "PerDay" in reason
        or "PerProjectPerModel-FreeTier" in reason
        or "free_tier_requests" in reason
    )
    return is_daily, reason, retry_after


def _gemini_api_key() -> str:
    api_key = os.environ.get(GEMINI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"Očekujem varijablu okoline {GEMINI_API_KEY_ENV} s Gemini API ključem."
        )
    return api_key


def _post_gemini_generate_content(payload: dict) -> dict:
    """POST na generateContent uz 429 retry i detekciju dnevne kvote.

    Zajednički za jednu-sliku i batch (multi-image) pozive — RPM/RPD budžet
    se troši po zahtjevu, bez obzira nosi li taj zahtjev 1 ili N slika.
    """
    api_key = _gemini_api_key()
    # Ključ ide u zaglavlje, ne u URL: requests ispisuje URL u porukama o mrežnim
    # greškama, a te poruke idu u log i na stranicu napretka učitavanja.
    url = f"{GEMINI_ENDPOINT}/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": api_key}
    for attempt in range(GEMINI_MAX_429_RETRIES + 1):
        _reserve_gemini_request_slot()
        resp = _gemini_session().post(url, json=payload, headers=headers, timeout=(10, 90))
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code != 429 or attempt >= GEMINI_MAX_429_RETRIES:
            raise RuntimeError(f"Gemini Vision API error {resp.status_code}: {resp.text}")
        is_daily, reason, sleep_seconds = _classify_429(resp)
        if is_daily:
            log_progress(f"Gemini DNEVNA kvota iscrpljena, prekidam batch. Razlog: {reason}")
            raise GeminiDailyQuotaExceeded(reason, retry_after_seconds=sleep_seconds)
        log_progress(
            f"Gemini quota/rate limit (429), čekam {sleep_seconds:.1f}s "
            f"prije ponovnog pokušaja ({attempt + 1}/{GEMINI_MAX_429_RETRIES}). "
            f"Razlog: {reason}"
        )
        time.sleep(sleep_seconds)
    raise AssertionError("unreachable")


def _image_to_inline_part(image_path: str) -> dict:
    mime_type = _guess_mime_type(image_path)
    with open(image_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")
    return {"inline_data": {"mime_type": mime_type, "data": img_base64}}


def _extract_model_text(data: dict, context: str) -> str:
    """Spoji tekst SVIH dijelova (parts) prvog kandidata u Gemini odgovoru.

    Gemini 3.x zna vratiti tekst razlomljen u više `parts` (2.5 Flash u praksi
    vraća jedan) — čitanje samo parts[0] tada daje odrezan JSON. Dijelovi s
    "thought": true (sažeci razmišljanja) i dijelovi bez teksta se preskaču.
    """
    try:
        candidate = data["candidates"][0]
        parts = candidate["content"]["parts"]
    except Exception as exc:
        raise RuntimeError(f"Neočekivan odgovor Gemini Vision modela ({context}): {data}") from exc

    text_parts = [p["text"] for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    finish_reason = candidate.get("finishReason")
    if len(text_parts) > 1 or finish_reason != "STOP":
        log_progress(
            f"Gemini odgovor ({context}): finishReason={finish_reason}, "
            f"dijelova s tekstom={len(text_parts)}/{len(parts)}"
        )
    if not text_parts:
        raise RuntimeError(
            f"Gemini Vision model ({context}) nije vratio tekst (finishReason={finish_reason}): {data}"
        )
    return "".join(text_parts)


def _gemini_generation_config(max_output_tokens: int) -> dict:
    """generationConfig prema modelu: 2.x i gemini-3.5-flash koriste thinkingBudget,
    ostali (npr. gemini-3.5-flash-lite) thinkingLevel i bez zastarjelog temperature."""
    config = {"maxOutputTokens": max_output_tokens}
    if GEMINI_MODEL.startswith("gemini-2") or GEMINI_MODEL == "gemini-3.5-flash":
        config["temperature"] = 0.2
        config["thinkingConfig"] = {"thinkingBudget": 0}
    else:
        config["thinkingConfig"] = {"thinkingLevel": "minimal"}
    return config


def call_gemini_vision_parser(image_path: str) -> dict:
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": gemini_vision_prompt()},
                    _image_to_inline_part(image_path),
                ]
            }
        ],
        "generationConfig": _gemini_generation_config(_GEMINI_MAX_OUTPUT_TOKENS),
    }

    data = _post_gemini_generate_content(payload)
    model_text = _extract_model_text(data, "jedna slika")

    return parse_llm_json(model_text)


def _gemini_batch_max_output_tokens(n: int) -> int:
    """Output-token budžet raste s brojem slika u zahtjevu.

    Stari cap (max(4096, 700*n)) računao je ~300 tokena po računu, ali dugi
    računi trebaju ~68 tokena po STAVCI: 5 računa s 141 stavkom = 9608 tokena,
    pa je Gemini stao na MAX_TOKENS nakon prvog računa i 4/5 slika je palo.
    """
    return min(MAX_NEW_TOKENS, max(8192, _GEMINI_OUTPUT_TOKENS_PER_RECEIPT * n))


def call_gemini_vision_batch_parser(image_paths: List[str]) -> Dict[int, Optional[dict]]:
    """Pošalji N slika u JEDNOM Gemini zahtjevu i vrati {index: raw_llm_payload}.

    KRITIČNO: ako Gemini ne vrati jasan, jedinstven "index" za neku sliku
    (nedostaje, dupliciran je, izvan raspona, ili je odgovor skraćen prije
    nego što je taj receipt stigao), ta slika NIJE obrađena — mapira se na
    None, i pozivatelj je NIKAD ne smije spremiti kao uspješan rezultat.
    """
    n = len(image_paths)
    batch_prompt = gemini_batch_prompt(n)
    parts = [{"text": batch_prompt}]
    parts.extend(_image_to_inline_part(p) for p in image_paths)

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": _gemini_generation_config(_gemini_batch_max_output_tokens(n)),
    }

    data = _post_gemini_generate_content(payload)
    model_text = _extract_model_text(data, f"batch od {n} slika")

    parsed = parse_llm_json(model_text, key='"receipts"')
    receipts = parsed.get("receipts", []) if isinstance(parsed, dict) else []

    by_index: Dict[int, dict] = {}
    for r in receipts:
        if not isinstance(r, dict):
            continue
        idx = r.get("index")
        if isinstance(idx, int) and 0 <= idx < n and idx not in by_index:
            by_index[idx] = r
        else:
            log_progress(f"Gemini batch: ignoriram receipt s nevaljanim/dupliciranim indexom {idx!r}")

    missing = [i for i in range(n) if i not in by_index]
    if missing:
        log_progress(f"Gemini batch: nije vraćen rezultat za {len(missing)}/{n} slika (indexi: {missing})")

    return {i: by_index.get(i) for i in range(n)}



def serialise_receipt(data: ReceiptData) -> dict:
    payload = asdict(data)
    payload["items"] = [asdict(item) for item in data.items]
    return payload


def prepare_image_for_gemini(image_path: str) -> str:
    normalize_image_orientation(image_path)
    image_path = ensure_gemini_compatible_image(image_path)
    resize_image(image_path, max_size=_GEMINI_IMAGE_MAX_SIZE)
    return image_path


def _package_processed_entry(used_path: str, receipt: ReceiptData, source_path: Optional[str]) -> dict:
    payload = serialise_receipt(receipt)
    payload.setdefault("warranty", False)
    return {
        "image_path": used_path,
        "payload": payload,
        "warranty": False,
        "source_path": source_path,
    }


def _validate_image_readable(path: str) -> None:
    """Baca iznimku ako datoteka ne postoji, prazna je (0 bajtova) ili je PIL
    ne prepoznaje kao sliku. Koristi se da jedna neispravna slika (npr. 0-byte
    datoteka nastala neuspjelim uploadom) ne obori CIJELI Gemini batch zahtjev
    — cijeli chunk inače ide kao JEDAN HTTP poziv, pa neispravna slika unutar
    njega uzrokuje 400 za sve slike iz tog chunka, ne samo za neispravnu.
    """
    if not os.path.exists(path):
        raise ValueError("datoteka ne postoji na disku")
    if os.path.getsize(path) == 0:
        raise ValueError("datoteka je prazna (0 bajtova) — upload vjerojatno nije uspio")
    with Image.open(path) as img:
        img.verify()


def process_image_chunk(
    chunk: List[tuple[int, str, Optional[str], Optional[str]]], language: str
) -> Dict[int, dict]:
    """Obradi do GEMINI_IMAGES_PER_REQUEST slika kroz JEDAN Gemini zahtjev.

    `chunk`: [(global_idx, image_path, source_path, image_hash), ...]
    Vraća {global_idx: {"ok": entry} | {"error": poruka}}.

    Slika za koju Gemini nije vratio jasan index (vidi
    call_gemini_vision_batch_parser) NIKAD ne prolazi kroz
    _build_receipt_data_from_payload/_package_processed_entry — uvijek
    završava kao "error", nikad kao lažno uspješan rezultat.

    Prije slanja Gemini-ju svaka se slika provjerava (_validate_image_readable)
    — neispravna/prazna slika odmah postaje "error" SAMO za taj indeks i
    izbacuje se iz zahtjeva, umjesto da sruši cijeli chunk (i time i ostale,
    ispravne slike iz istog zahtjeva).
    """
    out: Dict[int, dict] = {}
    prepared: List[tuple[int, str, Optional[str], Optional[str]]] = []
    for gidx, path, src, image_hash in chunk:
        used_path = prepare_image_for_gemini(path)
        try:
            _validate_image_readable(used_path)
        except Exception as exc:
            out[gidx] = {"error": f"Slika je neispravna i preskočena: {exc}"}
            continue
        prepared.append((gidx, used_path, src, image_hash))

    if not prepared:
        return out

    batch_payloads = call_gemini_vision_batch_parser([p for _, p, _, _ in prepared])

    for local_i, (gidx, used_path, src, image_hash) in enumerate(prepared):
        llm_payload = batch_payloads.get(local_i)
        if llm_payload is None:
            out[gidx] = {"error": "Gemini nije vratio rezultat za ovu sliku u ovom batchu"}
            continue
        receipt = _build_receipt_data_from_payload(llm_payload, used_path, language, image_hash=image_hash)
        out[gidx] = {"ok": _package_processed_entry(used_path, receipt, src)}
    return out


def process_images_batch(
    jobs: List[tuple[str, Optional[str], Optional[str]]],
    language: str,
    on_status: Optional[Callable[[int, str, Optional[str]], None]] = None,
) -> tuple[List[dict], List[str]]:
    """Vraća (uspješni_rezultati, lista_grešaka).

    `jobs`: [(image_path, source_path, image_hash), ...] — image_hash je sha256
    izvornih bajtova (izračunat prije ove funkcije, prije bilo kakve obrade slike).

    `on_status(idx, status, error)` je opcionalni callback (status je
    "processing" | "done" | "error") kojim pozivatelj može pratiti napredak
    po pojedinačnoj slici dok batch teče (npr. za prikaz u UI-u).

    Slike se grupiraju u chunkove od GEMINI_IMAGES_PER_REQUEST i šalju
    Gemini-ju kao jedan zahtjev po chunku (RPD kvota je po zahtjevu, ne po
    slici) — svaki chunk se izvršava kao jedan posao u thread poolu, ali
    on_status/rezultati/greške i dalje su po pojedinačnoj slici.
    """
    if not jobs:
        return [], []

    indexed_jobs = list(enumerate(jobs))
    chunk_size = max(1, GEMINI_IMAGES_PER_REQUEST)
    chunks = [
        [
            (gidx, path, source_path, image_hash)
            for gidx, (path, source_path, image_hash) in indexed_jobs[i : i + chunk_size]
        ]
        for i in range(0, len(indexed_jobs), chunk_size)
    ]

    workers = min(max(1, GEMINI_MAX_PARALLEL), len(chunks))
    results: List[Optional[dict]] = [None] * len(jobs)
    errors: List[str] = []
    daily_quota_hit = threading.Event()
    quota_reason = ""

    def process_chunk_job(chunk: List[tuple[int, str, Optional[str], Optional[str]]]) -> Dict[int, dict]:
        """Circuit breaker: kad je dnevna kvota potrošena, preostali chunkovi odmah odustaju."""
        nonlocal quota_reason
        if daily_quota_hit.is_set():
            raise GeminiDailyQuotaExceeded(quota_reason or "preskočeno zbog dnevne kvote")
        if on_status:
            for gidx, _path, _src, _hash in chunk:
                on_status(gidx, "processing", None)
        try:
            return process_image_chunk(chunk, language)
        except GeminiDailyQuotaExceeded as exc:
            quota_reason = exc.reason
            daily_quota_hit.set()
            raise

    log_progress(
        f"Paralelna obrada računa: {len(jobs)} datoteka u {len(chunks)} chunk(ova) "
        f"(do {chunk_size} slika/zahtjev), {workers} radnika."
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_chunk_job, chunk): chunk for chunk in chunks}
        for future in as_completed(futures):
            chunk = futures[future]
            try:
                chunk_results = future.result()
                for gidx, outcome in chunk_results.items():
                    if "ok" in outcome:
                        results[gidx] = outcome["ok"]
                        if on_status:
                            on_status(gidx, "done", None)
                    else:
                        failed_file = os.path.basename(jobs[gidx][0])
                        errors.append(f"{failed_file}: {outcome['error']}")
                        if on_status:
                            on_status(gidx, "error", outcome["error"])
            except GeminiDailyQuotaExceeded as exc:
                error_text = f"dnevna kvota ({exc.reason})"
                for gidx, _path, _src, _hash in chunk:
                    failed_file = os.path.basename(jobs[gidx][0])
                    errors.append(f"{failed_file}: {error_text}")
                    if on_status:
                        on_status(gidx, "error", error_text)
            except Exception as exc:
                log_progress(f"Greška pri obradi chunka: {exc}")
                for gidx, _path, _src, _hash in chunk:
                    failed_file = os.path.basename(jobs[gidx][0])
                    errors.append(f"{failed_file}: {exc}")
                    if on_status:
                        on_status(gidx, "error", str(exc))

    return [entry for entry in results if entry is not None], errors


# --- In-memory store za status batch obrade (za /batch/<id> live-status stranicu) ---
_upload_batches: Dict[str, dict] = {}
_upload_batches_lock = threading.Lock()
_BATCH_TTL_SECONDS = 7200  # 2h — čisti napuštene batcheve koje korisnik nikad nije pregledao


def _cleanup_expired_batches() -> None:
    now = time.time()
    with _upload_batches_lock:
        expired = [
            batch_id
            for batch_id, batch in _upload_batches.items()
            if now - batch["created_at"] > _BATCH_TTL_SECONDS
        ]
        for batch_id in expired:
            del _upload_batches[batch_id]


def _create_batch(
    jobs: List[tuple[str, Optional[str], Optional[str]]],
    lang: str,
    stored_verb: str,
    duplicates: Optional[List[dict]] = None,
) -> str:
    """`duplicates`: datoteke izbačene PRIJE OCR-a jer im je hash već u bazi —
    prikazuju se odvojeno na /batch/<id> (vidi BATCH_STATUS_TEMPLATE), nisu dio
    `jobs`/`files` liste pa ne ometaju idx-adresiranje u on_status callbacku."""
    _cleanup_expired_batches()
    _claim_import_sources([source for _path, source, _hash in jobs if source])
    batch_id = uuid4().hex
    files = [
        {"idx": idx, "name": os.path.basename(path), "status": "queued", "error": None}
        for idx, (path, _source, _hash) in enumerate(jobs)
    ]
    with _upload_batches_lock:
        _upload_batches[batch_id] = {
            "id": batch_id,
            "created_at": time.time(),
            "lang": lang,
            "stored_verb": stored_verb,
            "files": files,
            "duplicates": duplicates or [],
            "status": "running",
            "processed_entries": None,
            "batch_errors": None,
        }
    return batch_id


def _set_batch_status(batch_id: str, idx: int, status: str, error: Optional[str] = None) -> None:
    with _upload_batches_lock:
        batch = _upload_batches.get(batch_id)
        if not batch:
            return
        batch["files"][idx]["status"] = status
        batch["files"][idx]["error"] = error


def _finish_batch(
    batch_id: str, processed_entries: List[dict], batch_errors: List[str]
) -> None:
    with _upload_batches_lock:
        batch = _upload_batches.get(batch_id)
        if not batch:
            return
        batch["status"] = "done"
        batch["processed_entries"] = processed_entries
        batch["batch_errors"] = batch_errors


def _get_batch(batch_id: str) -> Optional[dict]:
    with _upload_batches_lock:
        return _upload_batches.get(batch_id)


def _pop_batch(batch_id: str) -> Optional[dict]:
    with _upload_batches_lock:
        return _upload_batches.pop(batch_id, None)


def _run_batch_in_background(
    batch_id: str, jobs: List[tuple[str, Optional[str], Optional[str]]], lang: str
) -> None:
    def on_status(idx: int, status: str, error: Optional[str] = None) -> None:
        _set_batch_status(batch_id, idx, status, error)

    try:
        processed_entries, batch_errors = process_images_batch(jobs, lang, on_status=on_status)
    except Exception as exc:
        log_progress(f"Batch {batch_id} neočekivano pukao: {exc}")
        processed_entries, batch_errors = [], [str(exc)]
    _remove_unprocessed_uploads(jobs, processed_entries)
    _finish_batch(batch_id, processed_entries, batch_errors)


def _safe_remove(path: str, done_message: str, failed_message: str) -> None:
    """Obriši datoteku ako postoji; ishod (i grešku) zapiši u log, nikad ne baca iznimku."""
    try:
        if os.path.isfile(path):
            os.remove(path)
            log_progress(done_message)
    except OSError as exc:
        log_progress(f"{failed_message}: {exc}")


def _unique_upload_path(original_name: str, default_ext: str, stem: Optional[str] = None) -> str:
    """Nova putanja u uploads/: <ime ili stem>_<ms>_<6 hex><ekstenzija>, da se
    datoteke istog imena nikad ne prepišu."""
    name, ext = os.path.splitext(original_name)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    unique_suffix = f"{int(datetime.now().timestamp() * 1000)}_{uuid4().hex[:6]}"
    return os.path.join(UPLOAD_DIR, f"{stem or name}_{unique_suffix}{ext or default_ext}")


def _duplicate_notice(name: str, existing: sqlite3.Row) -> dict:
    """Stavka popisa "Preskočeno — već postoji" na /batch/<id>."""
    return {"name": name, "receipt_id": existing["id"], "date": existing["date"], "total": existing["total"]}


MONTH_NAMES = ["Siječanj", "Veljača", "Ožujak", "Travanj", "Svibanj", "Lipanj",
               "Srpanj", "Kolovoz", "Rujan", "Listopad", "Studeni", "Prosinac"]
MONTH_SHORT = ["Sij", "Velj", "Ožu", "Tra", "Svi", "Lip", "Srp", "Kol", "Ruj", "Lis", "Stu", "Pro"]


def _remove_unprocessed_uploads(
    jobs: List[tuple[str, Optional[str], Optional[str]]], processed_entries: List[dict]
) -> None:
    """Slika ostaje u uploads/ samo ako je OCR uspio.

    Neuspjela slika (kvota, timeout, nečitljiva) se briše iz uploads/; izvornik
    (zajedničko mjesto / OneDrive) ostaje netaknut pa se može ponovno uvesti, a
    učitavanje s mobitela/PC-a treba ponoviti. Pazi na HEIC/TIFF -> .jpg
    konverziju u ensure_gemini_compatible_image(): briše se i ta varijanta."""
    kept = {os.path.abspath(entry.get("image_path") or "") for entry in processed_entries}
    for temp_path, source, _hash in jobs:
        candidates = {os.path.abspath(temp_path), os.path.abspath(os.path.splitext(temp_path)[0] + ".jpg")}
        if source and not candidates & kept:
            _release_import_source(source)  # izvornik ostaje i opet se broji kao nov
        for path in candidates - kept:
            if os.path.dirname(path) == os.path.abspath(UPLOAD_DIR):
                _safe_remove(
                    path,
                    f"Neobrađena slika obrisana iz uploads/: {os.path.basename(path)}",
                    f"Ne mogu obrisati neobrađenu sliku '{path}'",
                )


def _start_batch_or_redirect(
    upload_jobs: List[tuple[str, Optional[str], Optional[str]]],
    duplicate_notices: List[dict],
    upload_lang: str,
    stored_verb: str,
):
    """Zajednička logika za /upload i /import_onedrive nakon što su datoteke
    spremljene/kopirane na disk i podijeljene po image_hash provjeri u:
    `upload_jobs` (idu na OCR) i `duplicate_notices` (bajt-identične već
    postojećem računu, preskočene PRIJE OCR-a).

    Uvijek ide na /batch/<id> — bez obzira ima li tamo išta za OCR:
    - Ima nešto za OCR -> normalan batch u pozadini; duplikati (ako ih ima,
      bio to jedan ili više) prikazuju se uz njega kao "Preskočeno — već
      postoji" popis s linkovima na postojeće račune.
    - Sve je duplikat (upload_jobs prazan, a duplicate_notices nije, bio to
      jedan ili više) -> batch se odmah označi gotovim (bez pozadinske
      dretve), a /batch/<id> pokaže isti taj popis, samo bez OCR tablice.
    """
    batch_id = _create_batch(
        upload_jobs, upload_lang, stored_verb, duplicates=duplicate_notices
    )
    if upload_jobs:
        threading.Thread(
            target=_run_batch_in_background,
            args=(batch_id, upload_jobs, upload_lang),
            daemon=True,
        ).start()
    else:
        _finish_batch(batch_id, [], [])
    return redirect(url_for("upload_batch_status", batch_id=batch_id))


# --- Zajedničko mjesto za uvoz ("Učitaj slike računa iz zajedničkog mjesta"): postavke + OneDrive (Microsoft Graph) ---
# Postavke se uređuju na /settings i vrijede za gumb "Učitaj slike računa iz
# zajedničkog mjesta" (/import_onedrive).
#   mode "local":    folder na disku (u WSL-u "C:\..." -> /mnt/c/..., na Windowsu obrnuto)
#   mode "onedrive": mapa u OneDrive oblaku preko Microsoft Graph API-ja
# Bez spremljenih postavki vrijedi ONEDRIVE_IMPORT_DIR iz .env (kao prije).
NETWORK_SETTINGS_PATH = os.path.join(str(DATA_DIR), "network_import.json")
ONEDRIVE_TOKEN_PATH = os.path.join(str(DATA_DIR), "onedrive_token.json")
ONEDRIVE_SOURCE_PREFIX = "onedrive://"  # source_path uvezene datoteke iz oblaka: onedrive://<item id>
ONEDRIVE_SCOPES = "Files.ReadWrite offline_access"
GRAPH_ROOT = "https://graph.microsoft.com/v1.0"
ONEDRIVE_TENANTS = {
    "consumers": "Osobni Microsoft račun",
    "organizations": "Poslovni ili školski račun",
    "common": "Oboje",
}


class OneDriveError(RuntimeError):
    """Greška u radu s OneDrive oblakom; poruka je spremna za prikaz korisniku."""


def _write_private_json(path: str, data: dict) -> None:
    """Atomski zapis JSON-a s pravima 600 (postavke i token ne smiju biti čitljivi drugima)."""
    temp_path = f"{path}.{uuid4().hex}.tmp"
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
    os.replace(temp_path, path)


IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"


def to_local_path(value: str) -> str:
    """Putanja iz forme ili spremljenih postavki: bez razmaka i navodnika oko nje
    (Windows "Kopiraj kao putanju" dodaje navodnike), s ~ proširenim u korisnički
    folder (npr. ~/Documents/Racuni na macOS-u i Linuxu)."""
    text = (value or "").strip().strip('"').strip("'").strip()
    return os.path.expanduser(text) if text else ""


def path_example(folder: str) -> str:
    """Primjer putanje za sustav na kojem aplikacija radi (placeholder u Postavkama)."""
    if IS_WINDOWS:
        return "C:\\Users\\ime\\" + folder.replace("/", "\\")
    return ("/Users/ime/" if IS_MACOS else "/home/ime/") + folder


def lan_address() -> Optional[str]:
    """IP adresa kojom ovo računalo izlazi u mrežu, ili None. Isto kao
    lan_address() u start.py: UDP connect ne šalje pakete, samo izabere sučelje."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            address = sock.getsockname()[0]
        ip = ipaddress.ip_address(address)
    except (OSError, ValueError):
        return None
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified:
        return None
    return address


def load_network_settings() -> dict:
    settings = {
        "mode": "local",
        "local_path": ONEDRIVE_IMPORT_DIR or "",
        "onedrive": {"client_id": "", "tenant": "consumers", "folder_id": "", "folder_path": ""},
    }
    try:
        with open(NETWORK_SETTINGS_PATH, encoding="utf-8") as handle:
            stored = json.load(handle)
    except (OSError, ValueError):
        return settings
    if isinstance(stored, dict):
        if stored.get("mode") in ("local", "onedrive"):
            settings["mode"] = stored["mode"]
        if isinstance(stored.get("local_path"), str):
            settings["local_path"] = stored["local_path"]
        if isinstance(stored.get("onedrive"), dict):
            for key in settings["onedrive"]:
                if isinstance(stored["onedrive"].get(key), str):
                    settings["onedrive"][key] = stored["onedrive"][key]
    return settings


def save_network_settings(settings: dict) -> None:
    _write_private_json(NETWORK_SETTINGS_PATH, settings)


_onedrive_lock = threading.Lock()
_onedrive_access: Dict[str, Any] = {"token": None, "expires": 0.0}
# Prijava u tijeku (device code flow) — samo jedna istovremeno, u memoriji.
_onedrive_device_flow: Dict[str, Any] = {}


def _onedrive_login_url(tenant: str, kind: str) -> str:
    return f"https://login.microsoftonline.com/{tenant or 'consumers'}/oauth2/v2.0/{kind}"


def _load_onedrive_token() -> dict:
    try:
        with open(ONEDRIVE_TOKEN_PATH, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def onedrive_is_connected() -> bool:
    return bool(_load_onedrive_token().get("refresh_token"))


def onedrive_account_name() -> str:
    return _load_onedrive_token().get("account", "")


def onedrive_disconnect() -> None:
    with _onedrive_lock:
        _onedrive_access.update(token=None, expires=0.0)
        try:
            os.remove(ONEDRIVE_TOKEN_PATH)
        except OSError:
            pass


def onedrive_start_device_flow(client_id: str, tenant: str) -> dict:
    """Prvi korak prijave (device code flow): Microsoft vraća kod koji korisnik
    upisuje na microsoft.com/devicelogin. Radi bez redirect adrese, pa i kad je
    aplikacija otvorena s mobitela preko LAN IP-a."""
    if not client_id:
        raise OneDriveError("Upiši Client ID (Application ID) iz Azure registracije aplikacije.")
    try:
        resp = requests.post(
            _onedrive_login_url(tenant, "devicecode"),
            data={"client_id": client_id, "scope": ONEDRIVE_SCOPES},
            timeout=20,
        )
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise OneDriveError(f"Microsoft prijava nije dostupna: {exc}") from exc
    if resp.status_code != 200 or "device_code" not in data:
        raise OneDriveError(f"Prijava nije pokrenuta: {data.get('error_description') or data.get('error') or resp.status_code}")
    return data


def _store_onedrive_tokens(token_data: dict, account: Optional[str] = None) -> None:
    stored = _load_onedrive_token()
    if token_data.get("refresh_token"):
        stored["refresh_token"] = token_data["refresh_token"]
    if account is not None:
        stored["account"] = account
    _write_private_json(ONEDRIVE_TOKEN_PATH, stored)
    _onedrive_access.update(
        token=token_data.get("access_token"),
        expires=time.time() + float(token_data.get("expires_in", 3600)) - 120,
    )


def onedrive_poll_device_flow(client_id: str, tenant: str, device_code: str) -> str:
    """Jedan pokušaj dovršetka prijave. Vraća "pending", "ok" ili poruku greške."""
    try:
        resp = requests.post(
            _onedrive_login_url(tenant, "token"),
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "client_id": client_id,
                "device_code": device_code,
            },
            timeout=20,
        )
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        return f"Microsoft prijava nije dostupna: {exc}"
    if resp.status_code == 200 and data.get("access_token"):
        with _onedrive_lock:
            _store_onedrive_tokens(data)
        try:
            drive = onedrive_api("GET", "/me/drive")
            owner = (drive.get("owner") or {}).get("user") or {}
            with _onedrive_lock:
                _store_onedrive_tokens({}, account=owner.get("displayName") or owner.get("email") or "")
        except OneDriveError as exc:
            log_progress(f"OneDrive: prijava uspjela, ali disk nije dohvaćen: {exc}")
        return "ok"
    error = data.get("error", "")
    if error in ("authorization_pending", "slow_down"):
        return "pending"
    messages = {
        "authorization_declined": "Prijava je odbijena.",
        "expired_token": "Kod je istekao. Pokreni povezivanje ponovno.",
        "bad_verification_code": "Neispravan kod. Pokreni povezivanje ponovno.",
    }
    return messages.get(error) or (data.get("error_description") or error or f"HTTP {resp.status_code}")


def _onedrive_access_token() -> str:
    """Važeći access token; po potrebi ga obnavlja refresh tokenom (Microsoft
    pritom vraća i novi refresh token, koji se odmah sprema)."""
    with _onedrive_lock:
        if _onedrive_access["token"] and time.time() < _onedrive_access["expires"]:
            return _onedrive_access["token"]
        refresh_token = _load_onedrive_token().get("refresh_token")
        if not refresh_token:
            raise OneDriveError("OneDrive nije povezan. Poveži ga u Postavkama.")
        cfg = load_network_settings()["onedrive"]
        try:
            resp = requests.post(
                _onedrive_login_url(cfg["tenant"], "token"),
                data={
                    "grant_type": "refresh_token",
                    "client_id": cfg["client_id"],
                    "refresh_token": refresh_token,
                    "scope": ONEDRIVE_SCOPES,
                },
                timeout=20,
            )
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            raise OneDriveError(f"Microsoft prijava nije dostupna: {exc}") from exc
        if resp.status_code != 200 or not data.get("access_token"):
            raise OneDriveError(
                "OneDrive prijava više ne vrijedi, poveži ga ponovno u Postavkama "
                f"({data.get('error_description') or data.get('error') or resp.status_code})."
            )
        _store_onedrive_tokens(data)
        return data["access_token"]


def onedrive_api(method: str, path_or_url: str, params: Optional[dict] = None) -> dict:
    url = path_or_url if path_or_url.startswith("https://") else GRAPH_ROOT + path_or_url
    token = _onedrive_access_token()
    try:
        resp = requests.request(method, url, params=params, headers={"Authorization": f"Bearer {token}"}, timeout=30)
    except requests.RequestException as exc:
        raise OneDriveError(f"OneDrive nije dostupan: {exc}") from exc
    if resp.status_code == 204:
        return {}
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code >= 400:
        message = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else None
        raise OneDriveError(f"OneDrive greška {resp.status_code}: {message or resp.text[:200]}")
    return data


def _onedrive_children(item_id: Optional[str]) -> List[dict]:
    path = f"/me/drive/items/{item_id}/children" if item_id else "/me/drive/root/children"
    items: List[dict] = []
    data = onedrive_api("GET", path, params={"$top": "200"})
    while True:
        items.extend(data.get("value", []))
        next_link = data.get("@odata.nextLink")
        if not next_link:
            return items
        data = onedrive_api("GET", next_link)


def onedrive_folder_view(item_id: Optional[str]) -> dict:
    """Mapa za preglednik u postavkama: njezin put, roditelj i podmape."""
    if item_id:
        current = onedrive_api("GET", f"/me/drive/items/{item_id}")
    else:
        current = onedrive_api("GET", "/me/drive/root")
    parent_ref = current.get("parentReference") or {}
    parent_path = (parent_ref.get("path") or "").split("root:", 1)[-1]
    is_root = "root" in current
    path = "/" if is_root else f"{parent_path}/{current.get('name', '')}".replace("//", "/")
    folders = [
        {"id": child["id"], "name": child.get("name", ""), "count": (child.get("folder") or {}).get("childCount", 0)}
        for child in _onedrive_children(current.get("id") if not is_root else None)
        if "folder" in child
    ]
    folders.sort(key=lambda f: f["name"].lower())
    return {
        "id": current.get("id", ""),
        "path": path,
        "parent_id": None if is_root else (parent_ref.get("id") or ""),
        "folders": folders,
    }


def onedrive_list_images(folder_id: str) -> List[dict]:
    images = [
        child for child in _onedrive_children(folder_id)
        if "file" in child and os.path.splitext(child.get("name", ""))[1].lower() in _ONEDRIVE_IMPORTABLE_EXTS
    ]
    images.sort(key=lambda child: child.get("name", "").lower())
    return images


def onedrive_download(item: dict, dest_path: str) -> None:
    url = item.get("@microsoft.graph.downloadUrl")
    if not url:  # downloadUrl se ne vraća uvijek u listi; dohvati stavku zasebno
        url = onedrive_api("GET", f"/me/drive/items/{item['id']}").get("@microsoft.graph.downloadUrl")
    if not url:
        raise OneDriveError(f"Nema poveznice za preuzimanje: {item.get('name')}")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(dest_path, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    handle.write(chunk)
    except requests.RequestException as exc:
        raise OneDriveError(f"Preuzimanje nije uspjelo ({item.get('name')}): {exc}") from exc


def _is_inside(path: str, base: str) -> bool:
    """Je li `path` (nakon razrješavanja simboličkih veza) unutar foldera `base`."""
    if not path or not base:
        return False
    try:
        real_path, real_base = (os.path.normcase(os.path.realpath(p)) for p in (path, base))
        return os.path.commonpath([real_path, real_base]) == real_base
    except ValueError:  # npr. različiti diskovi na Windowsu
        return False


def _allowed_source_dirs() -> List[str]:
    """Folderi iz kojih uvoz smije brisati izvornike."""
    return [d for d in (ONEDRIVE_IMPORT_DIR, load_network_settings()["local_path"]) if d]


def _delete_onedrive_source(source_path: str) -> None:
    """Obriši izvornik uvezenog računa: lokalnu datoteku, ili stavku u OneDrive
    oblaku ("onedrive://<id>" -> Graph DELETE; u OneDriveu ide u koš za smeće).

    Koristi se i kad je uvezeni račun uspješno spremljen, i kad je odbačen —
    u oba slučaja ne želimo da se ista datoteka ponovno uveze (i reprocesira)
    kod sljedećeg uvoza. Za obične uploade source_path je prazan.
    """
    if not source_path:
        return
    _release_import_source(source_path)
    _invalidate_import_listing()
    if source_path.startswith(ONEDRIVE_SOURCE_PREFIX):
        item_id = source_path[len(ONEDRIVE_SOURCE_PREFIX):]
        try:
            onedrive_api("DELETE", f"/me/drive/items/{item_id}")
            log_progress(f"Obrisan izvornik u OneDrive oblaku: {item_id}")
        except OneDriveError as exc:
            log_progress(f"Ne mogu obrisati izvornik u OneDrive oblaku '{item_id}': {exc}")
        return
    abs_source = os.path.abspath(source_path)
    # source_path stiže i iz forme: briši samo unutar podešenih foldera za uvoz.
    if not any(_is_inside(abs_source, to_local_path(d)) or _is_inside(abs_source, d) for d in _allowed_source_dirs()):
        log_progress(f"Ne brišem izvornik izvan foldera za uvoz: {abs_source}")
        return
    _safe_remove(
        abs_source,
        f"Obrisan originalni OneDrive fajl: {abs_source}",
        f"Ne mogu obrisati izvorni OneDrive fajl '{abs_source}'",
    )


# --- Broj novih slika na zajedničkom mjestu (značka na gumbu za uvoz) ---
# Izvornik se briše čim je račun spremljen, odbačen ili preskočen kao duplikat, pa
# je svaka slika koja je još na izvoru neuvezena. Slike čiji je uvoz u tijeku
# (obrada ili pregled) još su na izvoru: one su "zauzete" i ne broje se, sve dok
# ih _delete_onedrive_source() ne obriše ili obrada ne padne (tada su opet nove).
# Zauzeće istječe kao i batch (_BATCH_TTL_SECONDS), za napušteni pregled.
_import_claims: Dict[str, float] = {}
_import_claims_lock = threading.Lock()
# Popis izvora kratko se pamti da više kartica/uređaja ne zove Graph za svaki upit.
_IMPORT_LISTING_TTL = {"local": 10, "onedrive": 30}
_IMPORT_POLL_SECONDS = {"local": 15, "onedrive": 60}
_import_listing_cache: Dict[str, Any] = {"key": None, "at": 0.0, "result": None}
_import_listing_lock = threading.Lock()


def _import_source_key(source: str) -> str:
    return source if source.startswith(ONEDRIVE_SOURCE_PREFIX) else os.path.abspath(source)


def _claim_import_sources(sources: List[str]) -> None:
    expires = time.time() + _BATCH_TTL_SECONDS
    with _import_claims_lock:
        for source in sources:
            _import_claims[_import_source_key(source)] = expires


def _release_import_source(source: str) -> None:
    with _import_claims_lock:
        _import_claims.pop(_import_source_key(source), None)


def _claimed_import_sources() -> set:
    now = time.time()
    with _import_claims_lock:
        for key in [key for key, expires in _import_claims.items() if expires <= now]:
            del _import_claims[key]
        return set(_import_claims)


def _invalidate_import_listing() -> None:
    with _import_listing_lock:
        _import_listing_cache["key"] = None


def import_source_setup_message(network: dict) -> Optional[str]:
    """Zašto zajedničko mjesto još nije postavljeno, ili None ako jest.
    Samo lokalne postavke, bez mreže, pa se smije zvati pri svakom prikazu početne."""
    if network["mode"] == "onedrive":
        if not onedrive_is_connected():
            return "OneDrive nije spojen"
        if not network["onedrive"].get("folder_id"):
            return "Odaberi OneDrive mapu"
        return None
    if not to_local_path(network["local_path"] or ONEDRIVE_IMPORT_DIR or ""):
        return "Odaberi folder ili OneDrive mapu"
    return None


def _list_import_source(network: dict) -> dict:
    """Ključevi slika na izvoru (isti oblik kao source_path uvoza), ili razlog nedostupnosti."""
    if network["mode"] == "onedrive":
        try:
            images = onedrive_list_images(network["onedrive"]["folder_id"])
        except OneDriveError as exc:
            return {"state": "unavailable", "message": str(exc)}
        return {"state": "ok", "keys": [ONEDRIVE_SOURCE_PREFIX + item["id"] for item in images]}
    folder = os.path.abspath(to_local_path(network["local_path"] or ONEDRIVE_IMPORT_DIR or ""))
    try:
        with os.scandir(folder) as entries:
            keys = [
                os.path.abspath(entry.path) for entry in entries
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in _ONEDRIVE_IMPORTABLE_EXTS
            ]
    except OSError:
        return {"state": "unavailable", "message": "Folder nije dostupan"}
    return {"state": "ok", "keys": keys}


def import_source_status() -> dict:
    """Stanje za značku na gumbu "Učitaj slike računa iz zajedničkog mjesta":
    {"state": "ok" | "not_configured" | "unavailable", "count", "message", "poll_seconds"}.
    Ne vraća putanju ni imena datoteka."""
    network = load_network_settings()
    mode = network["mode"]
    status: Dict[str, Any] = {"state": "ok", "count": 0, "message": "", "poll_seconds": _IMPORT_POLL_SECONDS[mode]}
    setup_message = import_source_setup_message(network)
    if setup_message:
        status.update(state="not_configured", message=setup_message)
        return status
    cache_key = json.dumps(network, sort_keys=True)
    now = time.time()
    with _import_listing_lock:
        cached = _import_listing_cache
        if cached["key"] == cache_key and now - cached["at"] < _IMPORT_LISTING_TTL[mode]:
            listing = cached["result"]
        else:
            listing = None
    if listing is None:
        listing = _list_import_source(network)
        with _import_listing_lock:
            _import_listing_cache.update(key=cache_key, at=time.time(), result=listing)
    if listing["state"] != "ok":
        status.update(state="unavailable", message=listing["message"])
        return status
    claimed = _claimed_import_sources()
    status["count"] = sum(1 for key in listing["keys"] if key not in claimed)
    return status


def batch_failure_message(batch_errors: List[str], image_count: int, stored_verb: str) -> str:
    """Poruka za korisnika kad nijedna slika iz batcha nije obrađena."""
    if any("dnevna kvota" in error for error in batch_errors):
        where = (
            "Slike nisu spremljene; ponovno ih učitaj"
            if stored_verb == "spremljeno"
            else "Slike su ostale na zajedničkom mjestu; ponovi uvoz"
        )
        return (
            f"Iscrpljena dnevna Gemini kvota — {image_count} slika nije obrađeno. "
            f"{where} nakon resetiranja kvote (~09:00 hrvatskog vremena)."
        )
    if batch_errors:
        return "Nijedna slika nije uspješno obrađena. Greške: " + "; ".join(batch_errors)
    return "Nijedna slika nije uspješno obrađena."


def _render_detail(
    receipt,
    data: dict,
    *,
    is_new: bool,
    image_path: str,
    preview_image_path: Optional[str],
    default_lang: str,
    saved: bool = False,
    progress: Optional[List[str]] = None,
    pending_payloads: Optional[List[dict]] = None,
    form_error: Optional[str] = None,
    source_path: Optional[str] = None,
    mismatch_warning: Optional[str] = None,
) -> str:
    """Stranica računa (DETAIL_TEMPLATE): novi račun u review nizu (is_new) ili
    spremljeni račun. Gumbi za rotaciju samo za pravu sliku, ne za oznaku
    manual:// / excel://; mtime u URL-u slike tjera preglednik da nakon
    rotacije ponovno učita sliku."""
    pending_payloads = pending_payloads or []
    preview_image_mtime = None
    if preview_image_path and os.path.exists(preview_image_path):
        preview_image_mtime = int(os.path.getmtime(preview_image_path))
    has_image = bool(preview_image_path) and not _is_placeholder(preview_image_path)
    return render_template_string(
        DETAIL_TEMPLATE,
        receipt=receipt,
        data=data,
        items=data.get("items", []),
        saved=saved,
        is_new=is_new,
        image_path=image_path,
        preview_image_path=preview_image_path,
        preview_image_mtime=preview_image_mtime,
        base_payload=data,
        progress=progress or [],
        default_lang=default_lang,
        pending_payloads=pending_payloads,
        pending_count=len(pending_payloads),
        rotate_target=preview_image_path if has_image else None,
        current_url=request.url,
        format_date=_format_date_for_display,
        form_error=form_error,
        source_path=source_path,
        mismatch_warning=mismatch_warning,
    )


def _render_pending_entry_page(
    entry: dict,
    pending_payloads: List[dict],
    upload_lang: str,
    extra_progress: Optional[List[str]] = None,
) -> str:
    """Prikaži jedan već-obrađen (ali još nespremljen) račun za review.

    Dijeljeno između: prvog prikaza review stranice nakon batcha, i nastavka
    na sljedeći pending račun nakon što je korisnik spremio ili odbacio prethodni.
    """
    return _render_detail(
        {"id": None, "image_path": entry["image_path"]},
        entry["payload"],
        is_new=True,
        image_path=entry["image_path"],
        preview_image_path=entry["image_path"],
        default_lang=upload_lang,
        progress=extra_progress,
        pending_payloads=pending_payloads,
        source_path=entry.get("source_path"),
    )

def _render_next_pending_entry(
    pending_payloads: List[dict], upload_lang: str
) -> str:
    """Skida sljedeći račun s pending liste (in-place) i prikazuje ga za review."""
    next_entry = pending_payloads.pop(0)
    resize_image(next_entry["image_path"])
    return _render_pending_entry_page(next_entry, pending_payloads, upload_lang)


def render_review_page(
    processed_entries: List[dict],
    batch_errors: List[str],
    upload_lang: str,
) -> str:
    """Prikaži prvi obrađeni račun za pregled; ostali čekaju u pending listi."""
    first_entry = processed_entries[0]
    pending_entries = processed_entries[1:]

    extra_progress = []
    if batch_errors:
        extra_progress.append(f"⚠ Neuspjelo ({len(batch_errors)}): " + "; ".join(batch_errors))

    return _render_pending_entry_page(
        first_entry, pending_entries, upload_lang, extra_progress
    )


_ONEDRIVE_IMPORTABLE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".tif", ".tiff"}


def _is_cross_site_request() -> bool:
    """Je li zahtjev poslala neka druga web stranica (CSRF)? Preglednici uz POST
    šalju Origin; za GET Sec-Fetch-Site (i Referer kao zamjenu). Zahtjev bez tih
    zaglavlja ne dolazi iz web stranice (npr. curl ili skripta), pa nije CSRF."""
    own_host = request.host.lower()
    origin = request.headers.get("Origin")
    if origin is not None:
        # "null" šalju sandboxirani okviri i lokalne datoteke: nikad naša stranica.
        return origin == "null" or urlsplit(origin).netloc.lower() != own_host
    site = request.headers.get("Sec-Fetch-Site")
    if site:
        # "none" = korisnik je sam otvorio adresu (upisana, oznaka, prečac).
        return site not in ("same-origin", "none")
    referer = request.headers.get("Referer")
    if referer:
        return urlsplit(referer).netloc.lower() != own_host
    return False


def create_app(db_path: str, default_lang: str, bind_host: Optional[str] = None) -> Flask:
    app = Flask(__name__)
    app.jinja_env.globals["category_icon"] = category_icon
    app.jinja_env.globals["category_icon_map"] = CATEGORY_ICON_SVG
    app.jinja_env.globals["category_label"] = category_label
    app.jinja_env.globals["client_resize_factor"] = CLIENT_RESIZE_FACTOR
    app.jinja_env.globals["client_resize_min_short_side"] = CLIENT_RESIZE_MIN_SHORT_SIDE
    app.jinja_env.globals["category_names"] = CATEGORY_NAMES
    app.jinja_env.globals["category_descriptions"] = CATEGORY_DESCRIPTIONS
    app.jinja_env.globals["currency_for"] = _currency_for_date
    app.jinja_env.globals["total_tolerance"] = TOTAL_TOLERANCE
    # Uputa i primjeri za polja s putanjom na Postavkama, prema sustavu na kojem
    # aplikacija radi (Windows, macOS ili Linux).
    app.jinja_env.globals["path_example"] = path_example
    if IS_WINDOWS:
        path_help = "Putanja do foldera na ovom računalu, npr. <code>{}</code>.".format(
            escape(path_example("Documents/Racuni")))
    else:
        path_help = ("Putanja do foldera na ovom računalu, npr. <code>{}</code> ili "
                     "<code>~/Documents/Racuni</code> (<code>~</code> je tvoj korisnički folder).").format(
            escape(path_example("Documents/Racuni")))
    app.jinja_env.globals["path_help"] = Markup(path_help)
    # Adresa na kojoj server sluša (main(); None = nepoznato, npr. testovi):
    # 127.0.0.1 znači da drugi uređaji ne mogu pristupiti.
    app.config["BIND_HOST"] = bind_host

    # Zaštita od zahtjeva s drugih web stranica (CSRF): aplikacija nema prijavu, pa
    # bi bilo koja stranica otvorena u pregledniku inače mogla slati obrasce na
    # http://localhost:5000/ (brisanje računa, postavke, kategorije). Svaki zahtjev
    # koji mijenja podatke mora doći s iste adrese kao aplikacija. Rotacija slike
    # mijenja datoteku i preko GET-a, pa se provjerava i ona.
    state_changing_get_endpoints = {"rotate_image_action"}

    @app.before_request
    def reject_cross_site_requests():
        if request.method in ("GET", "HEAD", "OPTIONS") and request.endpoint not in state_changing_get_endpoints:
            return None
        if _is_cross_site_request():
            log_progress(
                f"Odbijen zahtjev s druge stranice: {request.method} {request.path} "
                f"(Origin={request.headers.get('Origin')!r}, Sec-Fetch-Site={request.headers.get('Sec-Fetch-Site')!r})"
            )
            return Response(
                "Zahtjev je odbijen: poslan je s druge web stranice, a ne iz aplikacije.",
                status=403, mimetype="text/plain; charset=utf-8",
            )
        return None

    # Prvo pokretanje: dok kategorije nisu postavljene, svaka stranica vodi u
    # čarobnjak. Zastavica se drži u app.config da se baza ne pita na svaki zahtjev.
    app.config["CATEGORIES_READY"] = categories_configured(db_path)
    setup_open_endpoints = {
        "static", "app_icon", "app_icon_ico", "pwa_icon", "web_manifest",
        "service_worker", "category_wizard", "category_wizard_save",
    }

    @app.before_request
    def require_category_setup():
        if app.config["CATEGORIES_READY"] or request.endpoint in setup_open_endpoints:
            return None
        if categories_configured(db_path):  # npr. spremljeno iz drugog procesa
            app.config["CATEGORIES_READY"] = True
            return None
        return redirect(url_for("category_wizard"))

    @app.route("/setup/categories", methods=["GET"])
    def category_wizard() -> str:
        first_run = not categories_configured(db_path)
        counts = category_item_counts(db_path)

        def as_dicts(rows):
            return [
                {"name": name, "description": description, "icon": icon,
                 "original": "" if first_run else name}
                for name, description, icon in rows
            ]

        current = [
            (name, CATEGORY_DESCRIPTIONS.get(name, ""), CATEGORY_ICON_KEYS.get(name, DEFAULT_CATEGORY_ICON))
            for name in CATEGORY_NAMES
        ]
        wizard = {
            "firstRun": first_run,
            "fallback": FALLBACK_CATEGORY,
            "defaultIcon": DEFAULT_CATEGORY_ICON,
            "nameMax": CATEGORY_NAME_MAX,
            "descriptionMax": CATEGORY_DESCRIPTION_MAX,
            "countMax": CATEGORY_COUNT_MAX,
            "presets": [
                {"key": key, "title": title, "text": text, "categories": as_dicts(rows)}
                for key, (title, text, rows) in CATEGORY_PRESETS.items()
            ],
            "current": as_dicts(current),
            "counts": counts,
            "icons": {
                key: str(Markup(
                    '<svg class="cat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                ) + Markup(inner) + Markup("</svg>"))
                for key, inner in CATEGORY_ICON_LIBRARY.items()
            },
        }
        return render_template_string(
            CATEGORY_WIZARD_TEMPLATE,
            wizard=wizard,
            first_run=first_run,
            error_message=request.args.get("error"),
        )

    @app.route("/setup/categories", methods=["POST"])
    def category_wizard_save():
        first_run = not categories_configured(db_path)
        current_names = [] if first_run else list(CATEGORY_NAMES)
        rows, renames, removed, error = parse_category_wizard(
            request.form.get("categories_json") or "", current_names
        )
        if error:
            return redirect(url_for("category_wizard", error=error))
        changed = save_categories(db_path, rows, renames, removed)
        app.config["CATEGORIES_READY"] = True
        log_progress(
            f"Kategorije spremljene: {len(rows)} kategorija, {len(renames)} preimenovano, "
            f"{len(removed)} obrisano, {changed} stavki prepisano."
        )
        _refresh_mobile_export(db_path)
        if first_run:
            return redirect(url_for(
                "index", notice=f"Kategorije su spremljene ({len(rows)}). Možeš učitati prve račune."
            ))
        notice = f"Kategorije su spremljene ({len(rows)})."
        if changed:
            notice += f" Prepisano stavki na računima: {changed}."
        return _settings_redirect(notice=notice)

    def _icon_response() -> Response:
        return Response(
            _APP_ICON_PNG,
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.route("/favicon.png")
    def app_icon() -> Response:
        return _icon_response()

    # Preglednici sami traže /favicon.ico; isti PNG (moderni preglednici ga prihvaćaju).
    @app.route("/favicon.ico")
    def app_icon_ico() -> Response:
        return _icon_response()

    @app.route("/icon-<int:size>.png")
    def pwa_icon(size: int) -> Response:
        if size not in PWA_ICON_SIZES:
            abort(404)
        return Response(
            _pwa_icon_png(size),
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.route("/manifest.webmanifest")
    def web_manifest() -> Response:
        manifest = {
            "name": "Billing me softly",
            "short_name": "Računi",
            "lang": "hr",
            "start_url": "/",
            "scope": "/",
            "display": "standalone",
            "background_color": "#F2F4EC",
            "theme_color": "#1C2620",
            "icons": [
                {"src": url_for("pwa_icon", size=192), "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                {"src": url_for("pwa_icon", size=512), "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
            ],
            # Android (instalirana PWA): "Dijeli -> Računi" iz galerije šalje slike
            # ravno na /upload, isti put kao forma na početnoj stranici.
            "share_target": {
                "action": url_for("upload_receipt"),
                "method": "POST",
                "enctype": "multipart/form-data",
                "params": {
                    "files": [
                        {"name": "image", "accept": ["image/*", ".jpg", ".jpeg", ".png", ".heic", ".webp"]}
                    ]
                },
            },
        }
        return Response(
            json.dumps(manifest, ensure_ascii=False),
            mimetype="application/manifest+json",
        )

    @app.route("/sw.js")
    def service_worker() -> Response:
        return Response(
            _SERVICE_WORKER_JS,
            mimetype="application/javascript",
            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
        )

    @app.route("/", methods=["GET"])
    def index() -> str:
        # Defaultno: sortiraj po datumu (noviji prvo) i prikaži zadnjih 100 računa
        sort_by = request.args.get("sort", "date")
        direction = request.args.get("dir", "desc")
        limit_param = request.args.get("limit", "100")
        allowed_limits = ["100", "200", "500", "all"]

        if limit_param not in allowed_limits:
            limit_param = "all"
        limit_value = int(limit_param) if limit_param != "all" else None
        total_min_raw = request.args.get("total_min")
        total_max_raw = request.args.get("total_max")
        filters = {
            "date_from": request.args.get("date_from") or None,
            "date_to": request.args.get("date_to") or None,
            "total_min": _to_optional_float(total_min_raw) if total_min_raw else None,
            "total_max": _to_optional_float(total_max_raw) if total_max_raw else None,
            "warranty": request.args.get("warranty_filter") if request.args.get("warranty_filter") in {"0", "1"} else None,
            "item_search": request.args.get("item_search", "").strip() or None,
        }
        receipts = fetch_all_receipts(db_path, sort_by, direction, limit_value, filters)
        available_years = fetch_years(db_path)
        if available_years:
            try:
                selected_year = int(request.args.get("year", available_years[-1]))
            except ValueError:
                selected_year = available_years[-1]
            if selected_year not in available_years:
                selected_year = available_years[-1]
        else:
            selected_year = datetime.now().year
        category_summary, monthly_totals = category_month_summary(db_path, selected_year)
        previous_totals = None
        if selected_year and (selected_year - 1) in available_years:
            previous_totals = category_month_summary(db_path, selected_year - 1)[1]
        dashboard = (
            build_dashboard_stats(selected_year, monthly_totals, category_summary, previous_totals)
            if selected_year else None
        )

        # Oblačić na gumbu za uvoz: odakle će se uvoziti (putanja ili OneDrive mapa).
        network = load_network_settings()
        if network["mode"] == "onedrive":
            folder = network["onedrive"].get("folder_path")
            import_source_hint = f"OneDrive: {folder}" if folder else "OneDrive mapa nije odabrana (Postavke)"
        else:
            local = to_local_path(network["local_path"] or ONEDRIVE_IMPORT_DIR or "")
            import_source_hint = local or "Zajedničko mjesto nije postavljeno (Postavke)"

        return render_template_string(
            INDEX_TEMPLATE,
            import_source_hint=import_source_hint,
            # Nepostavljeno mjesto: gumb vodi u Postavke umjesto u uvoz koji ne može uspjeti.
            import_setup_message=import_source_setup_message(network),
            year_chart=build_year_chart(monthly_totals, category_summary),
            dashboard=dashboard,
            money=format_money,
            month_short=MONTH_SHORT,
            receipts=receipts,
            item_previews=fetch_item_previews(db_path, [row["id"] for row in receipts]),
            error_message=request.args.get("error"),
            notice_message=request.args.get("notice"),
            progress=[],
            sort_by=sort_by,
            direction=direction,
            filters=filters,
            limit_value=limit_param,
            allowed_limits=allowed_limits,
            category_summary=category_summary,
            current_year=selected_year,
            available_years=available_years,
            monthly_totals=monthly_totals,
            month_names=MONTH_NAMES,
            format_date=_format_date_for_display,
        )

    @app.route("/category_items", methods=["GET"])
    def category_items() -> str:
        category = request.args.get("category") or ""
        year = request.args.get("year", type=int)
        month = request.args.get("month", type=int)

        if not category or not year or not month:
            # Ako nešto fali, samo nazad na početnu
            return redirect(url_for("index"))

        items = fetch_category_items_for_month(db_path, year, month, category)

        month_name = MONTH_NAMES[month - 1] if 1 <= month <= 12 else f"Mjesec {month}"

        total_amount = sum((item["total_price"] or 0.0) for item in items)
        back_url = url_for("index", year=year) + "#categories-section"

        return render_template_string(
            CATEGORY_ITEMS_TEMPLATE,
            category=category,
            year=year,
            month_name=month_name,
            items=items,
            total_amount=total_amount,
            back_url=back_url,
            format_date=_format_date_for_display,
        )


    @app.route("/upload", methods=["POST"])
    def upload_receipt() -> str:
        raw_files = request.files.getlist("image")
        # Preglednik šalje sha256 IZVORNIKA uz svaku (smanjenu) sliku, istim redom.
        raw_hashes = request.form.getlist("image_sha256")
        if len(raw_hashes) != len(raw_files):
            raw_hashes = [""] * len(raw_files)
        upload_pairs = [(f, _client_hash_or_none(h)) for f, h in zip(raw_files, raw_hashes) if f and f.filename]
        upload_files = [f for f, _ in upload_pairs]
        manual_entry = request.form.get("manual") == "on"

        # Ograničenje: max MAX_UPLOAD_FILES datoteka odjednom
        if upload_files and len(upload_files) > MAX_UPLOAD_FILES:
            return redirect(
                url_for(
                    "index",
                    error=f"Maksimalno je dopušteno učitati {MAX_UPLOAD_FILES} datoteka odjednom (pokušali ste {len(upload_files)}).",
                )
            )

        if not upload_files and not manual_entry:
            return redirect(url_for("index"))

        upload_lang = default_lang

        # --- Ručni unos bez slike ---
        if manual_entry and not upload_files:
            manual_identifier = f"manual://{int(datetime.now().timestamp() * 1000)}_{uuid4().hex[:6]}"
            empty_payload = {
                "image": manual_identifier,
                "language": upload_lang,
                "items": [],
                "items_sum": 0.0,
                "total": None,
                "date": datetime.now().strftime("%d.%m.%Y"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "warranty": False,
            }
            return _render_detail(
                {"id": None, "image_path": manual_identifier},
                empty_payload,
                is_new=True,
                image_path=manual_identifier,
                preview_image_path="",
                default_lang=upload_lang,
            )

        # --- Obrada uploadanih slika ---
        upload_jobs: List[tuple[str, Optional[str], Optional[str]]] = []
        duplicate_notices: List[dict] = []
        received_bytes = 0
        client_hashed = 0
        for upload_file, client_hash in upload_pairs:
            original_name = secure_filename(upload_file.filename) or "receipt.png"
            temp_path = _unique_upload_path(original_name, ".png")
            upload_file.save(temp_path)
            received_bytes += os.path.getsize(temp_path)

            # Hash IZVORNIH bajtova (prije OCR obrade) — ako je bajt-identična slika
            # već negdje spremljena kao račun, preskoči OCR i ne troši Gemini kvotu.
            # Ako je preglednik sliku smanjio, poslao je hash izvornika (client_hash).
            if client_hash:
                file_hash = client_hash
                client_hashed += 1
            else:
                file_hash = _sha256_of_file(temp_path)
            existing = find_receipt_by_hash(file_hash, db_path)
            if existing:
                os.remove(temp_path)
                duplicate_notices.append(_duplicate_notice(original_name, existing))
                continue

            upload_jobs.append((temp_path, None, file_hash))

        log_progress(
            f"Upload: {len(upload_pairs)} datoteka, {received_bytes / 1024:.0f} KB primljeno"
            f" (hash iz preglednika za {client_hashed})"
        )
        return _start_batch_or_redirect(
            upload_jobs, duplicate_notices, upload_lang, "spremljeno"
        )

    def _import_from_onedrive_cloud(network: dict):
        """"Iz zajedničkog mjesta" u OneDrive načinu: preuzmi slike iz odabrane mape u
        oblaku u uploads/ i pokreni isti batch/review tok kao lokalni uvoz.
        source_path svake slike je "onedrive://<id>", pa spremanje ili odbacivanje
        računa briše izvornik u oblaku (_delete_onedrive_source)."""
        folder_id = network["onedrive"].get("folder_id")
        if not folder_id:
            return redirect(url_for("index", error="OneDrive mapa nije odabrana. Odaberi je u Postavkama."))
        try:
            images = onedrive_list_images(folder_id)
        except OneDriveError as exc:
            return redirect(url_for("index", error=str(exc)))
        if not images:
            folder_path = network["onedrive"].get("folder_path") or ""
            return redirect(url_for("index", error=f"U OneDrive mapi {folder_path} nema slika računa."))

        upload_jobs: List[tuple[str, Optional[str], Optional[str]]] = []
        duplicate_notices: List[dict] = []
        for item in images[:MAX_UPLOAD_FILES]:
            original_name = secure_filename(item.get("name", "")) or "receipt.jpg"
            temp_path = _unique_upload_path(original_name, ".jpg")
            try:
                onedrive_download(item, temp_path)
            except OneDriveError as exc:
                log_progress(str(exc))
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                continue
            source_ref = ONEDRIVE_SOURCE_PREFIX + item["id"]
            file_hash = _sha256_of_file(temp_path)
            existing = find_receipt_by_hash(file_hash, db_path)
            if existing:
                os.remove(temp_path)
                duplicate_notices.append(_duplicate_notice(original_name, existing))
                _delete_onedrive_source(source_ref)
                continue
            upload_jobs.append((temp_path, source_ref, file_hash))
        if not upload_jobs and not duplicate_notices:
            return redirect(url_for("index", error="Nijednu sliku iz OneDrive mape nije bilo moguće preuzeti."))
        return _start_batch_or_redirect(
            upload_jobs, duplicate_notices, default_lang, "preuzeto"
        )

    @app.route("/import_source/status.json", methods=["GET"])
    def import_source_status_json():
        """Broj novih slika na zajedničkom mjestu; početna ga dohvaća nakon učitavanja
        i ponovno svakih poll_seconds dok je kartica vidljiva."""
        response = jsonify(import_source_status())
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/import_onedrive", methods=["POST"])
    def import_onedrive() -> str:
        """
        "Iz zajedničkog mjesta": uvezi slike računa s mjesta podešenog u Postavkama
        (lokalni folder ili OneDrive oblak) i pripremi ih za review, kao da su
        upload-ane kroz formu.
        """
        network = load_network_settings()
        if network["mode"] == "onedrive":
            return _import_from_onedrive_cloud(network)
        source_dir = to_local_path(network["local_path"] or ONEDRIVE_IMPORT_DIR or "")
        upload_lang = default_lang

        if not source_dir:
            return redirect(
                url_for(
                    "index",
                    error="Zajedničko mjesto za uvoz nije postavljeno. Postavi ga u Postavkama.",
                )
            )

        abs_source = os.path.abspath(source_dir)
        if not os.path.isdir(abs_source):
            return redirect(
                url_for(
                    "index",
                    error=f"Zajedničko mjesto nije dostupno ili nije folder: {abs_source}",
                )
            )

        # Skupi sve image fajlove iz tog foldera
        all_files = []
        for entry in sorted(os.listdir(abs_source)):
            full_path = os.path.join(abs_source, entry)
            if not os.path.isfile(full_path):
                continue
            _, ext = os.path.splitext(entry)
            if ext.lower() in _ONEDRIVE_IMPORTABLE_EXTS:
                all_files.append(full_path)

        if not all_files:
            return redirect(
                url_for(
                    "index",
                    error=f"Na zajedničkom mjestu nema slika računa: {abs_source}",
                )
            )

        # Poštuj ograničenje MAX_UPLOAD_FILES
        image_paths = all_files[:MAX_UPLOAD_FILES]

        upload_jobs: List[tuple[str, Optional[str], Optional[str]]] = []
        duplicate_notices: List[dict] = []

        for src_path in image_paths:
            original_name = secure_filename(os.path.basename(src_path)) or "receipt.png"

            # Hash izvornika PRIJE kopiranja/OCR-a — ako je već uvezen, preskoči
            # kopiranje u uploads/ i odmah očisti izvornik (inače bi se svaki
            # sljedeći import ponovno "spotaknuo" o istu datoteku).
            file_hash = _sha256_of_file(src_path)
            existing = find_receipt_by_hash(file_hash, db_path)
            if existing:
                duplicate_notices.append(_duplicate_notice(original_name, existing))
                _delete_onedrive_source(src_path)
                continue

            temp_path = _unique_upload_path(original_name, ".png")
            # Kopiraj iz OneDrive foldera u uploads/
            shutil.copy2(src_path, temp_path)
            upload_jobs.append((temp_path, src_path, file_hash))

        return _start_batch_or_redirect(
            upload_jobs, duplicate_notices, upload_lang, "kopirano"
        )

    # --- Postavke zajedničkog mjesta (/settings) ---
    def _settings_redirect(notice: str = "", error: str = "", **extra):
        args = {key: value for key, value in (("notice", notice), ("error", error)) if value}
        args.update(extra)
        return redirect(url_for("settings_page", **args))

    @app.route("/settings", methods=["GET"])
    def settings_page() -> str:
        network = load_network_settings()
        local_path = to_local_path(network["local_path"])
        connected = onedrive_is_connected()
        browser = None
        browser_error = None
        if connected and request.args.get("browse") is not None:
            try:
                browser = onedrive_folder_view(request.args.get("browse") or None)
            except OneDriveError as exc:
                browser_error = str(exc)
        flow = _onedrive_device_flow if request.args.get("flow") else None
        export = load_export_settings()
        export_dir = to_local_path(export["dir"])
        export_file = os.path.join(export_dir, export["filename"]) if export_dir else ""
        export_last = None
        if export_file and os.path.isfile(export_file):
            stat = os.stat(export_file)
            export_last = {
                "time": datetime.fromtimestamp(stat.st_mtime).strftime("%d.%m.%Y %H:%M"),
                "kb": max(1, round(stat.st_size / 1024)),
            }
        bind_host = app.config.get("BIND_HOST")
        local_only = bind_host in ("127.0.0.1", "localhost", "::1")
        address = None if local_only else lan_address()
        server_port = request.environ.get("SERVER_PORT") or "5000"
        access = {
            "local_only": local_only,
            "url": f"http://{address}:{server_port}/" if address else None,
            "port": server_port,
        }
        return render_template_string(
            SETTINGS_TEMPLATE,
            access=access,
            export=export,
            export_file=export_file,
            export_dir_ok=bool(export_dir) and os.path.isdir(export_dir),
            export_last=export_last,
            network=network,
            local_path=local_path,
            local_ok=bool(local_path) and os.path.isdir(local_path),
            connected=connected,
            account=onedrive_account_name(),
            browser=browser,
            browser_error=browser_error,
            flow=flow,
            tenants=ONEDRIVE_TENANTS,
            notice_message=request.args.get("notice"),
            error_message=request.args.get("error"),
        )

    @app.route("/settings/export", methods=["POST"])
    def settings_save_export():
        """Mjesto za izvoz izvještaja: "Spremi i izvezi sada" ili "Isključi izvoz"."""
        if request.form.get("action") == "disable":
            current = load_export_settings()
            save_export_settings(False, current["dir"], current["filename"])
            return _settings_redirect(notice="Izvoz je isključen. Putanja i naziv izvještaja su sačuvani.")
        export_dir = to_local_path(request.form.get("export_dir") or "")
        filename, name_error = _clean_export_filename(request.form.get("export_filename"))
        if not export_dir:
            return _settings_redirect(error="Upiši putanju do foldera za izvoz.")
        if name_error:
            return _settings_redirect(error=name_error)
        if not os.path.isdir(export_dir):
            return _settings_redirect(error=f"Folder ne postoji ili nije dostupan: {export_dir}")
        save_export_settings(True, export_dir, filename)
        export_error = _refresh_mobile_export(db_path)
        if export_error:
            return _settings_redirect(error=f"Postavke su spremljene, ali izvoz nije uspio: {export_error}")
        return _settings_redirect(notice=f"Izvještaj je zapisan: {os.path.join(export_dir, filename)}")

    @app.route("/settings/local", methods=["POST"])
    def settings_save_local():
        raw = (request.form.get("local_path") or "").strip()
        path = to_local_path(raw)
        if not path:
            return _settings_redirect(error="Upiši putanju do foldera.")
        if not os.path.isdir(path):
            return _settings_redirect(error=f"Folder ne postoji ili nije dostupan: {path}")
        network = load_network_settings()
        network["local_path"] = path
        network["mode"] = "local"
        save_network_settings(network)
        return _settings_redirect(notice=f"Zajedničko mjesto za uvoz: folder {path}")

    @app.route("/settings/onedrive/client", methods=["POST"])
    def settings_save_onedrive_client():
        network = load_network_settings()
        client_id = (request.form.get("client_id") or "").strip()
        tenant = request.form.get("tenant") or "consumers"
        if tenant not in ONEDRIVE_TENANTS:
            tenant = "consumers"
        if not re.fullmatch(r"[0-9a-fA-F-]{36}", client_id):
            return _settings_redirect(error="Client ID mora biti GUID iz Azure registracije (36 znakova).")
        changed = client_id != network["onedrive"]["client_id"] or tenant != network["onedrive"]["tenant"]
        network["onedrive"].update(client_id=client_id, tenant=tenant)
        save_network_settings(network)
        if changed and onedrive_is_connected():
            onedrive_disconnect()  # token pripada staroj registraciji
        return _settings_redirect(notice="OneDrive aplikacija spremljena. Sad je poveži s računom.")

    @app.route("/settings/onedrive/connect", methods=["POST"])
    def settings_onedrive_connect():
        cfg = load_network_settings()["onedrive"]
        try:
            flow = onedrive_start_device_flow(cfg["client_id"], cfg["tenant"])
        except OneDriveError as exc:
            return _settings_redirect(error=str(exc))
        _onedrive_device_flow.clear()
        _onedrive_device_flow.update(
            device_code=flow["device_code"],
            user_code=flow.get("user_code", ""),
            verification_uri=flow.get("verification_uri", "https://microsoft.com/devicelogin"),
            interval=int(flow.get("interval", 5)),
            expires_at=time.time() + int(flow.get("expires_in", 900)),
        )
        return _settings_redirect(flow=1)

    @app.route("/settings/onedrive/poll", methods=["POST"])
    def settings_onedrive_poll() -> Response:
        if not _onedrive_device_flow.get("device_code"):
            return jsonify(status="error", message="Povezivanje nije pokrenuto.")
        if time.time() > _onedrive_device_flow.get("expires_at", 0):
            _onedrive_device_flow.clear()
            return jsonify(status="error", message="Kod je istekao. Pokreni povezivanje ponovno.")
        cfg = load_network_settings()["onedrive"]
        result = onedrive_poll_device_flow(cfg["client_id"], cfg["tenant"], _onedrive_device_flow["device_code"])
        if result == "pending":
            return jsonify(status="pending")
        _onedrive_device_flow.clear()
        if result == "ok":
            return jsonify(status="ok")
        return jsonify(status="error", message=result)

    @app.route("/settings/onedrive/folder", methods=["POST"])
    def settings_onedrive_folder():
        folder_id = request.form.get("folder_id") or ""
        try:
            view = onedrive_folder_view(folder_id or None)
        except OneDriveError as exc:
            return _settings_redirect(error=str(exc))
        network = load_network_settings()
        network["onedrive"].update(folder_id=view["id"], folder_path=view["path"])
        network["mode"] = "onedrive"
        save_network_settings(network)
        return _settings_redirect(notice=f"Zajedničko mjesto za uvoz: OneDrive mapa {view['path']}")

    @app.route("/settings/onedrive/disconnect", methods=["POST"])
    def settings_onedrive_disconnect():
        onedrive_disconnect()
        network = load_network_settings()
        if network["mode"] == "onedrive":
            network["mode"] = "local"
            save_network_settings(network)
        return _settings_redirect(notice="OneDrive je odspojen; uvoz koristi folder na disku.")

    @app.route("/batch/<batch_id>", methods=["GET"])
    def upload_batch_status(batch_id: str) -> str:
        batch = _get_batch(batch_id)
        if not batch:
            return redirect(
                url_for("index", error="Obrada nije pronađena (možda je istekla).")
            )
        return render_template_string(
            BATCH_STATUS_TEMPLATE,
            batch_id=batch_id,
            files=batch["files"],
            duplicates=batch.get("duplicates") or [],
            format_date=_format_date_for_display,
        )

    @app.route("/batch/<batch_id>/status.json", methods=["GET"])
    def upload_batch_status_json(batch_id: str):
        batch = _get_batch(batch_id)
        if not batch:
            return jsonify({"error": "not_found"}), 404
        return jsonify({"done": batch["status"] == "done", "files": batch["files"]})

    @app.route("/batch/<batch_id>/review", methods=["GET"])
    def upload_batch_review(batch_id: str) -> str:
        batch = _get_batch(batch_id)
        if not batch:
            return redirect(
                url_for("index", error="Obrada nije pronađena (možda je istekla).")
            )
        if batch["status"] != "done":
            return redirect(url_for("upload_batch_status", batch_id=batch_id))

        batch = _pop_batch(batch_id) or batch
        processed_entries = batch["processed_entries"] or []
        batch_errors = batch["batch_errors"] or []

        if not processed_entries:
            duplicates = batch.get("duplicates") or []
            if duplicates and not batch_errors:
                # Sve slike u ovom batchu su prepoznate kao već uvezene (isti image_hash) —
                # nema "greške", samo nema ničeg novog za pregled.
                error_msg = (
                    f"Sve {len(duplicates)} slika(e) su prepoznate kao već uvezene (identičan "
                    f"sadržaj datoteke) — ništa novo za pregled."
                )
            else:
                error_msg = batch_failure_message(
                    batch_errors, len(batch["files"]), batch["stored_verb"]
                )
            return redirect(url_for("index", error=error_msg))

        return render_review_page(
            processed_entries, batch_errors, batch["lang"]
        )

    def _index_after_upload() -> Response:
        """Povratak na dashboard kad je pregledan zadnji račun iz učitavanja."""
        export_error = _refresh_mobile_export(db_path)
        if export_error:
            return redirect(url_for("index", error=f"Izvoz izvještaja nije osvježen: {export_error}"))
        return redirect(url_for("index"))

    @app.route("/export_mobile", methods=["POST"])
    def export_mobile() -> Response:
        out_path = _mobile_export_path()
        if not out_path:
            return redirect(url_for("index", error="Izvoz je isključen. Uključi ga u Postavkama (Mjesto za izvoz izvještaja)."))
        export_error = _refresh_mobile_export(db_path)
        if export_error:
            return redirect(url_for("index", error=f"Izvoz nije uspio: {export_error}"))
        return redirect(url_for("index", notice=f"Izvoz je osvježen: {out_path}"))

    @app.route("/receipt/save_new", methods=["POST"])
    def save_new_receipt() -> str:
        image_path = request.form.get("image_path") or ""
        base_payload_raw = request.form.get("base_payload")
        pending_payloads_raw = request.form.get("pending_payloads", "[]")
        if not base_payload_raw:
            abort(400)
        try:
            base_payload = json.loads(base_payload_raw)
        except json.JSONDecodeError:
            abort(400)
        try:
            pending_payloads = json.loads(pending_payloads_raw) if pending_payloads_raw else []
        except json.JSONDecodeError:
            pending_payloads = []

        updated_payload = apply_form_updates(base_payload, request.form)
        # Oznaka nije putanja: abspath bi manual://<id> pretvorio u /…/manual:/<id>.
        updated_payload["image"] = image_path if _is_placeholder(image_path) else os.path.abspath(image_path)

        # --- VALIDACIJA: obavezna polja + datum ne u budućnosti; zatim zbroj
        # stavki ≠ Ukupno, osim ako je korisnik odabrao "Spremi svejedno" ---
        error_msg = _validate_receipt_payload(updated_payload)
        mismatch = None
        if not error_msg and request.form.get("accept_mismatch") != "1":
            mismatch = _sum_mismatch_message(updated_payload)
        if error_msg or mismatch:
            return _render_detail(
                {"id": None, "image_path": image_path},
                updated_payload,
                is_new=True,
                image_path=image_path,
                preview_image_path=request.form.get("preview_image_path") or image_path,
                default_lang=default_lang,
                pending_payloads=pending_payloads,
                form_error=error_msg,
                source_path=request.form.get("source_path") or "",
                mismatch_warning=mismatch,
            )

        # --- Ako je sve u redu, spremi u DB ---
        receipt_obj = receipt_from_payload(updated_payload)
        save_receipt_to_db(receipt_obj, db_path)

        # Ako je ovaj račun uvezen iz OneDrive-a i sad je uspješno spremljen,
        # obriši originalnu datoteku (source_path) iz OneDrive foldera.
        _delete_onedrive_source(request.form.get("source_path") or "")

        # Spremljena slika se smanjuje na DEFAULT_RESIZE_MAX za SVAKI spremljeni
        # račun. Prije se to radilo samo za zadnji račun iz niza (i za sljedeći
        # kad se prikaže), pa je prvi račun batcha ostajao na Gemini veličini
        # (do _GEMINI_IMAGE_MAX_SIZE).
        if image_path and os.path.isfile(image_path):
            resize_image(image_path)

        if pending_payloads:
            return _render_next_pending_entry(pending_payloads, default_lang)

        # Pregledan je zadnji račun iz niza: učitavanje je završeno.
        return _index_after_upload()

    @app.route("/receipt/discard_new", methods=["POST"])
    def discard_new_receipt() -> str:
        """Odbaci trenutni (još nespremljeni) račun iz review niza.

        Račun se NE sprema u bazu, a njegova slika u uploads/ se briše s diska.
        Ako je uvezen iz OneDrive-a, briše se i izvornik u OneDrive folderu
        (isto kao kod uspješnog spremanja) — inače bi se kod sljedećeg importa
        isti (npr. duplicirani ili neispravni) račun samo ponovno uvezao.
        Koristi se kad je slika neispravna ili je isti račun već unesen (duplikat).
        """
        image_path = request.form.get("image_path") or ""
        pending_payloads_raw = request.form.get("pending_payloads", "[]")
        try:
            pending_payloads = json.loads(pending_payloads_raw) if pending_payloads_raw else []
        except json.JSONDecodeError:
            pending_payloads = []

        if image_path and not _is_placeholder(image_path):
            abs_path = os.path.abspath(image_path)
            if not _is_inside(abs_path, UPLOAD_DIR):  # putanja dolazi iz forme
                log_progress(f"Ne brišem sliku izvan uploads/: {abs_path}")
            else:
                _safe_remove(
                    abs_path,
                    f"Odbačen račun, obrisana slika: {abs_path}",
                    f"Ne mogu obrisati odbačenu sliku '{abs_path}'",
                )

        _delete_onedrive_source(request.form.get("source_path") or "")

        if pending_payloads:
            return _render_next_pending_entry(pending_payloads, default_lang)

        # Zadnji račun iz niza je odbačen, a raniji iz istog niza su možda spremljeni.
        return _index_after_upload()

    @app.route("/receipt/<int:receipt_id>/attach_image", methods=["POST"])
    def attach_image(receipt_id: int):
        """Pridružuje uploadanu sliku postojećem računu (npr. ručnom unosu)."""
        row = fetch_receipt_record(receipt_id, db_path)
        if row is None:
            abort(404)

        upload_file = request.files.get("image")
        if not upload_file or not upload_file.filename:
            return redirect(url_for("receipt_detail", receipt_id=receipt_id))

        original_name = secure_filename(upload_file.filename) or "receipt.png"
        saved_path = _unique_upload_path(original_name, ".png", stem=f"receipt_{receipt_id}")
        upload_file.save(saved_path)

        # Hash izvornih bajtova, prije nego što ih normalize/resize promijeni na disku
        # (ili hash izvornika iz preglednika, ako je on sliku već smanjio).
        file_hash = _client_hash_or_none(request.form.get("image_sha256")) or _sha256_of_file(saved_path)

        normalize_image_orientation(saved_path)
        saved_path = ensure_gemini_compatible_image(saved_path)
        resize_image(saved_path)

        abs_path = os.path.abspath(saved_path)

        conn = get_db_connection(db_path)
        try:
            conn.execute(
                "UPDATE receipts SET image_path = ?, image_hash = ?, updated_at = ? WHERE id = ?",
                (abs_path, file_hash, datetime.now().isoformat(timespec="seconds"), receipt_id),
            )
            conn.commit()
        finally:
            conn.close()

        return redirect(url_for("receipt_detail", receipt_id=receipt_id, saved=1))

    @app.route("/receipt/<int:receipt_id>/image")
    def receipt_image(receipt_id: int):
        row = fetch_receipt_record(receipt_id, db_path)
        if row is None:
            abort(404)
        image_path = row["image_path"]
        if not os.path.exists(image_path):
            abort(404)
        return send_file(image_path)

    @app.route("/preview_image")
    def preview_image():
        path = request.args.get("path")
        if not path:
            abort(404)
        abs_path = os.path.abspath(path)
        upload_dir = os.path.abspath(UPLOAD_DIR)
        if not abs_path.startswith(upload_dir):
            abort(403)
        if not os.path.exists(abs_path):
            abort(404)
        return send_file(abs_path)

    @app.route("/rotate_image_action", methods=["GET", "POST"])
    def rotate_image_action():
        # POST branch: new/unsaved receipt (coming from upload preview)
        if request.method == "POST":
            path = request.form.get("path")
            if not path or _is_placeholder(path):
                return redirect(url_for("index"))

            abs_path = os.path.abspath(path)
            uploads_dir = os.path.abspath(UPLOAD_DIR)
            if not os.path.exists(abs_path) or not abs_path.startswith(uploads_dir):
                return redirect(url_for("index"))

            direction = request.form.get("direction", "right")
            # Rotate the image file on disk
            rotate_image_file(abs_path, direction=direction)

            # Rebuild context for DETAIL_TEMPLATE
            image_path = request.form.get("image_path") or path
            preview_image_path = request.form.get("preview_image_path") or image_path

            base_payload_raw = request.form.get("base_payload") or "{}"
            pending_payloads_raw = request.form.get("pending_payloads") or "[]"
            source_path = request.form.get("source_path") or ""

            try:
                base_payload = json.loads(base_payload_raw)
            except json.JSONDecodeError:
                base_payload = {}

            try:
                pending_payloads = json.loads(pending_payloads_raw)
            except json.JSONDecodeError:
                pending_payloads = []

            return _render_detail(
                {"id": None, "image_path": image_path},
                base_payload,
                is_new=True,
                image_path=image_path,
                preview_image_path=preview_image_path,
                default_lang=request.form.get("default_lang") or default_lang,
                pending_payloads=pending_payloads,
                source_path=source_path,
            )

        # GET branch: existing saved receipts
        path = request.args.get("path")
        next_url = request.args.get("next")
        direction = request.args.get("direction", "right")
        fallback = url_for("index")

        if not path or _is_placeholder(path):
            return redirect(next_url or fallback)

        abs_path = os.path.abspath(path)
        uploads_dir = os.path.abspath(UPLOAD_DIR)
        if not os.path.exists(abs_path) or not abs_path.startswith(uploads_dir):
            return redirect(next_url or fallback)

        rotate_image_file(abs_path, direction=direction)

        if next_url and not next_url.endswith("/upload"):
            return redirect(next_url)

        return redirect(fallback)



    @app.route("/receipt/<int:receipt_id>", methods=["GET", "POST"])
    def receipt_detail(receipt_id: int):
        row = fetch_receipt_record(receipt_id, db_path)
        if row is None:
            abort(404)
        data = fetch_receipt_payload(row, db_path)
        saved = request.args.get("saved") == "1"
        form_error = None
        mismatch = None

        if request.method == "POST":
            updated_payload = apply_form_updates(data, request.form)

            # --- VALIDACIJA: ista obavezna polja kao pri spremanju novog računa ---
            form_error = _validate_receipt_payload(updated_payload)
            if not form_error and request.form.get("accept_mismatch") != "1":
                mismatch = _sum_mismatch_message(updated_payload)
            if not form_error and not mismatch:
                update_receipt_record(receipt_id, updated_payload, db_path)
                return redirect(url_for("receipt_detail", receipt_id=receipt_id, saved=1))
            data, saved = updated_payload, False

        return _render_detail(
            row,
            data,
            is_new=False,
            image_path=row["image_path"],
            preview_image_path=row["image_path"],
            default_lang=default_lang,
            saved=saved,
            form_error=form_error,
            mismatch_warning=mismatch,
        )

    @app.route("/receipt/<int:receipt_id>/delete", methods=["POST"])
    def delete_receipt(receipt_id: int):
        """Trajno briše spremljeni račun (i njegove stavke) te njegovu sliku s diska."""
        row = fetch_receipt_record(receipt_id, db_path)
        if row is None:
            abort(404)

        image_path = row["image_path"]
        delete_receipt_record(receipt_id, db_path)

        if image_path and not _is_placeholder(image_path):
            if not _is_inside(image_path, UPLOAD_DIR):
                log_progress(f"Ne brišem sliku izvan uploads/: {image_path}")
            else:
                _safe_remove(
                    image_path,
                    f"Obrisan račun #{receipt_id}, obrisana slika: {image_path}",
                    f"Ne mogu obrisati sliku obrisanog računa '{image_path}'",
                )

        return redirect(url_for("index"))

    return app


# Ikona aplikacije (TornReceipt): 128px PNG s prozirnim kutovima, ugrađena kao base64 da
# aplikacija ostane samostalna (radi i kad se kopira samo receipt_ocr.py + config.py).
# Služi se na /favicon.png i /favicon.ico; koristi se kao favicon i u zaglavlju stranica.
_APP_ICON_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAYAAADDPmHLAAAa7UlEQVR4nO2deXxc1ZXnf+e+pfbS6k374n23ZYxtNglvSQirI6Uh"
    "hISQltMdwjBkeoBOd8pKz3QYQndCk55gOstkZtKdyNAdekg6hBCZLJCA2YwNwcZLwAbbsmxttb337j3zxysJYWspyS7bkt73Y/vz"
    "cW33VZ3fPffec869D/Dw8PDw8PCYjFC2L2xtbNQac3klE5xtAJq2bZPn+zo8PD5A1h7gmU0r1viE8KcdJ5fXMyHRdR22cuwrHn3p"
    "N0Tg8309A9GzfSEDT4RMrUAXBMpaNh4MwBCEkylhvbi5Lgy8aJ/vaxpI1gIA+GSv7UQshxWIRe4uaWLBIDYECOAT5/taBmMUAiAN"
    "IB1gBZAngOxhuD5Tw4Xl/QEAniEnOZ4AJjmeACY5ngAmOZ4AJjmeACY5ngAmOZ4AJjmeACY5ngAmOZ4AJjmjyAWcAUQgEqNIPl+A"
    "MMCsAL7w4vlnQs4FQEJAOTZkKgWWDsanChjQNGg+P4RuukKYIORWAERwkgn4i6chctFCmPmFOW0uNzAAgt3ThZ633kDyyDvQfIEJ"
    "4wlyJwASUOkkiuouQe1t/xn+qSXuDzfuPIBraGmlYJ3swP7v/wPaf/MUNH8ArMa/J8iNAIjAjg1f8XTU/ukXEZheBifeA5lK5KS5"
    "3ELo8wK+gmLUfuZOJN7Zj/jbByBMc9x7gpwIgEjASScRmb0A/inT4cR7QEJg/PX+D+Ik4zDzChGunYeet/4AzecH8/gu9M3dMpAI"
    "UOpCLII5c1iNdy33kxMPwKyg+QLo2bsLyXf/iFDlTNg93blo6hzC0EMRpNqPoGfv69BMvyuEcU5u5gDMELqOdEc73vr236P2s19E"
    "sLQKwjQyw+l46j7u+M+2hdSx97Dve99A4p0D0AJBbxI4HKxcL9C5cwdei92OcPVsCJ+v7/ccdyjbRvztfUgde2/CrACAHMcBmBW0"
    "QAB2bzc6dvwarPj9SfU4g4ggfD7oE6Tn95HzSCArBdI06KEIxmXXHwCzmlDGB85VLoAZPM7XyxMVLxs4yfEEMMnxBDDJ8QQwyTl3"
    "BSHjPhfA7jJ2AkT/BpJ7ARBBWWkoKw2WchxqgABmkNAgTBPC5x/3GcCB5FwAMp1CpGYOCpashFk0dXz+eESwO0+gc/dL6P7DTgjD"
    "PN9XdNbIeUHIjHXXoObTd0APRkD6uRlxcgFLByqdwsF/2YrD//4vEKZvQsQ2clcQYqcRLK1C1Sc+B80XgBPvxjj0/x9AmD5UNN2G"
    "rjd2omfP7sxwML7nBLkrCLHSCNXMhhHJh0wlQNr47f19KNuCHggiVFGDrt0vuUmhce4EcrQMZBAJyGRiQAXtOP+lgP75i7LSbpn7"
    "BCAn34KVguYPoOfNnejduxtmtNC1P/O4/ctKwYjmI/72PnS/8QqE3z8hEkM588ukaXB6e7H34ftR/akvIDpnEbRxWw/gLmW7dr2I"
    "ff/7m0i1H50wNQE5LQgRpg/xd/bj9f9xN/xTS0CGMW6XgSwdpNuPQCYTEL6JYXzgXBSEmH4wKyQOH3SLRInG4XTAPelNGOaE6fl9"
    "5L4ghBUAgjB9oPHn+/vhzL8TyfjAucoFgDN/xl3Xn/BMjLWMx5jxBDDJ8QQwyfEEMMk5J5NAtxgEuHAiQJkq5fEYkzjLnBMBOMkE"
    "IOUFsQogEEAAGaab15/kIsixABjKkSi++AoU1q2Br3g6zm8UiKBsC4l3DqD91z9H/O19E67CZ7TksCCEoCwLlU23ofLjn+1/7LwP"
    "A8yg1Q2YVv9hvPHAX6J7725oxsQo7hgLOSsIUVYa4eo5KL36T9yaQNu6YG40wkrCN2U6ym/4FF7/2r0XxNB0vshZQYiyLQTLqqD5"
    "gxdcQQgRQaVT/ecWSSs1YfL7oyVHVnGraO2uE+8fDccXSCKIXA8gND9kMg7l2KBxdV7B2SU3J4RkCkK639yJky8/hylrNsJJdONC"
    "KQYQph8kBI784nEoK5XJWJ5vZZ4fcjsJtB3sfeQBpE92oGDJSmj+IM6/CBjWieN476nHcfSZn0EYvvPulM4nuRMAM0jXYXedwFtb"
    "74cejg4ICJ1flGXBScah+fzuA5O09wO5jgMwg3QDpBuQqSTO/wTAhUhMuJM+xkrup+aZ3kVCuxCGfxeeeIUdY+Ucrs34QnEAHgO4"
    "MAZlj/OGJ4BJjieASY4ngEmOJ4BcQwOToC8O+1KOQXBbm87M58wungBywYCst3IAaTGUA9StO/WYcQIgANIBzQ9qgaKGBoeIFLc2"
    "aswxwcw5XTxn/eHbN6046NNEpeUoBfKEMyiZY3CVBKAAzQf4ogK+KMFfaMqiJTWHVOok2EkA0gbpfpAZhghOk4GSBVqqs+MHhXNX"
    "v2Tlr9vv89HLfR/L3KoRNeXkxgSeAM4GA3o7AQgUCUTKNISnaTBCBN3nKkNnHlATkVELM9wdRw58/iCCxZU43o3eSPXqV33T676L"
    "ouU/IqL4jq3NRl3zVoeIzmo0xRPAmUIASzfbHSgSKJ6rI1KigXT3MZbvpxqIoIayHhGBlWLlpFjXdT3gM+ErKAUV1+2UJRu+FZi+"
    "+GHAnSdQC85aGNMTwJlAgLQBf5RQONtAfpUGYRCUzeDMweijDn8TgRlMYCXtFMIhnybCFTALa//RnN/8IOWV7+XYFTq2bJdnwxtc"
    "OGU644m+sd4GCqp1TFuiwwgISJuhLH5/5j8WmDN1y9A0M4CExYrb96HIOvr5dPrkrfEDTz9E1Wvv4fp6nQF5piU2o+nJo26Ix1Bl"
    "we7bzmFbo/xeBLBksAKmLTFQerEJzSA4Fvc/f9ZwxSCE7hMnulNO54HfB4P7v3f3yecf+io1/MpBW0w70xZHIQASit0rGvmlBFZK"
    "GbpGUNmn3ZgZAkyaEKSyNWh/WzqxUlnfzYndxTZpgkbRljuuaz4TJStNTJmvQzkZd5/LxRozSAid9SAfefsPTt7JtntO/uI//S01"
    "tDjsimDMZCMAIsNE6Yc2OQaY1Ai/FRFB2jaCkYiovu2LJ6MV1UKmUzxi3R0JRjqJ4ss2qJKrb0xrdpoYw49xRARppTlUUCiqP/vF"
    "k9EZpcKxRm6LiZjSKZq29hpn2sYbHGGliEcaTwlg24ERiaLmI+XIryRIa/ivdHYh9xbMRlg/evQ9O5rec+/JX9zlimBHszHWusYR"
    "BRCLxUhZaSq+vGFTZPaiE7pyeLgfS0klo8EAQotW/mbGhqaK4Lxl3ymeMoWk48ghuwkJwEqp4rmL5PTV6xqmXvrhi6YuXN4rbEth"
    "2LakzI9GKbjoop/NWN9YHpy3bFtRYQEpJZ2h2yImy1LFC5akC1etXVNQd/maKfOXpMkapi2C2wuNAEpW5cM0j0Da5/Bm2CQAlmAn"
    "AXaSIGEa7R2ddp5z8N6eHf/4VVrxiK1+9LExeYIRBdDS0qK2NTWJgjkXvxJpuPr/FpSUazKVlIOWd5FgTsZlwcLldsWNm7cQUe/s"
    "T9/xQN7yS04KO6UwWI8mgrItGc7L00Kr1z5dePHaX0Vq573mv3TjY3nTp2synZaD7icQgjmVkPmLVyarGzf/DRHFq29u/mr+stU9"
    "SCWGbEvalowWFWnhSzY+MWX5JS9MWX7JC6FLNj4RLSrSpG0NKVJpMaYsjiBc2AEnrc7hFgcC23GQEYJRvBh6fg2gHDBgHDty2A53"
    "PXdPz94n76Omx+RYQshZvaFpW6vaFYuZpWuvv9O/6KJniwsLdZaO84HLJIKTTsrqRYtNmrPoS5GymU/v+emDPvJH/yDmLL25sm6V"
    "IVOJ0345VqwCpqFFlq85XLXpQ9e1xa7QeWuzUfmRm24LLr741fxoRGfpyNPaSiVl9ZLlJmYtvjNYVvXsnp8+6PMVlL0sahc3Vy1f"
    "acp0Qp5W66+UjAQCemjZ6r0V19xy047mZmNHc7NRcc0tN4WWrd4bCQR0KHVKW4CyGdHKEIpm2pCWBIlz1PWJwE4Svqr1yLvyG4he"
    "9t+RV/8AImti0IJTwST09kN7pNr/b3cnT+6vxpYt4FhsVCLI8sXEry9YIIkI0z686a9FeU0PrDQgRH8vY8UqoGukZi78XfWmzf+r"
    "LRbTZ334Dpvb2vSy9ZvaaO7yfw2Hw8TO+8YkEgwrJUOllan81etjRBXJ+i31CgUnFRHJqRtu+CujvCYOO800oC2llAqZJmHW4u3V"
    "132qldv62orp5R+96Sc0e8l/BP0BIaXTPwElIZitFAfKqhL5l2/8MhFZ+9etU/vXrVNEZOVfvvHLgbKqBFupD7TFiiEMHVMXBQDY"
    "QG5D8+9DGtjqRWDOxxBZ9SVokTJAuDkDs7wekYvvhTACJMlQgdRbqveFb36JWloUFoxuaZ+1WpqamuSu1pgRqVr4y+jqdd+oWrBI"
    "dxJxh4gyB0MnZNml67RQ/Uc/R0Tt9QsWMBEp1NdLIkpW3Hj7pyOrGoRQjsZETERwrJScXlZuRNas/+nUVeu+w1u3GkQtipq2yV2t"
    "MTNv9tInImvWfbti9lzdTibccT2zq2f6pWu1/I/e+Fki6kT9FkVECtuhiKin8JN33Vp8yVpBjkUgYhDBTqVkaXWtHlmz4UdTl17+"
    "w12xmNnU1CSbmprkrljMnLr08h9G1mz4UWl1rW6nUtKdcbm9v3jRVPjzLajMHpecIzSw1QVf1UaEFm8GOymwk4K7Elfg1AnoxYtg"
    "lF4GSMvo6OzlgDxyW++hl2+lpharrS2WtQhG5S4WNLXY3BbTK676xP2Jkpqn86JRg5mltNOqqLzKQM3cv5g6e9nuHVu3GtTkJi+I"
    "iLm1VQMQz1u6alN+9UwJK61AkEHDEE75zD2VjR+7c8fWZgPNzf3DyoLGLfaOrc1G5dW3tCRn1PwuEgwZYJbKSsviymqhz17wZ3lT"
    "Kw5yW5tORAoAqKVFtcViehg4Hpy//JaCylpSmbZCfp9mldburLj+1nt3bG02FmzZYve3tcVtq+L6W++1Smt3hvw+jQGlHAeB6cUo"
    "nCXAlnVuto8JDZzugVl2OcIr7gJDwT2mru+GG9Q/KdSj5X3rUsiug0yHnvyvzBypb3+ds80ijuobEcCoX8BE1Dvto59oKVx6keMk"
    "eqVPN8hfd9nh8utue4iIZN0AQwJARgxcUn/tv0bWrH82kpevpbu7naJ5i8T0jzTeR1T0Tt3sG3lgaJOIuMd97GTpplu2FC1erux4"
    "jwz4/SKwsmFPxfWbHwaRElde+YG2rmxpcUCkSj504/8Jr177UigU0qzublm8YAmVX3vzV4jo6GBtZR47Wn7tzV8pXrCEVLzbgR7E"
    "tIurodEJKNaQ86pWIcDpXhjT6xC++B5A0zGo22EGhAYVb3fvxkJC601Yyux6dW7i7d/ciMZWhW1NWdl21JImapLMrBXWLvi1mHvR"
    "XVUzZ5nR2QvlrJs/fSkRWa2NjWKoGDXHrtDzVmy4Oryw7p3aygofZi97uHjZ5d/bsWOrQQ0Nzqmvb2hocLitTc+vWfSkmL/iyzW1"
    "tWZ47pLEzE/ddZm0UrQlFqNTYzgMYEssRq2bpFZ00xfWRxbWHa+trjJpztL7o/PqHuO2Nn2wtijTVnRe3WM0d/kDpaVlZuGyi2Re"
    "pelubs31phYSYCsBvWgeIqv+CmQE3UTDqV6HFaAHILvfQfrdZ0GaCSgJofuQ6n6XrfdevG00OYKx5gJUW1ubXllf/8/vJbs/A4Xn"
    "KFJ+kFtbtT7Xf9r3I2JubOTC2tquw9t//HfajLI7p33yjq/xvhMCdc0S2Dx4S/XbFbe2ari+8dtH04mbSPc9QUI7xsyiJeP6T6Wl"
    "pUW1trZq+UQnDj316INaRc0t0//k8w+1as9oqK8fOjJZX69aGxu1mo//2UOH0tbG6XPLZqff/icB4aec3heABNhJQYuUI7LmryH8"
    "BWAnOch2erfnAxLxV74F1fsuyAz3bbwVqVSKw727K6zOzpXIy3uBGYKG+I36mz7ji9d0QDqZw1RH9pHMTETErcxaE9Goihz63hsD"
    "RAtGTokyu1nW2DBiGY7O3/7Nj/3Hnrm2syfpgMQwnYX6E0SjHiZIgKUFYUYQvexvoRfOBTtxgE6N62T2VGo+xHd8Hal9j4OMjPEB"
    "N8ZhJZySmYv1RNH660ILbnycd2w1aMVm+9QmB3JGfo2ZaTTGd6+TOBaLiSaiUQUu+ozPzJSN8d22wLFYTLQQKebs1sfMTMwxnXt4"
    "GnXtq0ylUzzswr8/Spd2k//9k7VsLlAAytVWeOXd0IvmD218Bkj3I/nqI6cb371wCN1PifaDbB3fuxKkAXXvjtjBLpTNWhcMfeVX"
    "yY69H/Lv+dZ/vLu7zdH8UX2oIYCdFIS/AOTLA1vdUMkTIN0Ht28N0yfIzSwxK0RW3g1f1Qaw1T2I8QGwAhlhJHZ/H4nXvuPODwbL"
    "yRApkywhapqO51/6l1MgUyN+X68eYAhSB36ZRtcRFvowJ4mxDf/sjyFQexXICIKdJNIHnkRyz6Pu80IM8V73VnRQNsLL78wYv2dY"
    "4yf3PIrEa98F6YEhr5mZQZoOp/Otbnf1MDKeAE5l2zYAgNPxMpHdQ+6k6xQjkgA7CQTn3YTg0s8DThLMEsJfhNCyP4eWX4veF/7O"
    "rQ4VOgbzHuykEFryOfhnXZcx/iAjFEuQGUH64FOIv/I/M56Fht/OTgIycVQDZze98gQwFL0dYM0aZIwkQFrQwmXwz7oBbPe6pUEk"
    "wMoByxR8VRsAEHpf+Jq7jh8oAhJguxeB+Z9EYP6NIxrfOrIDvS9+A0QaAA1ZTX/seNZf06vtGwInfbzfsB+ACKwcaKEZrjtm9f7E"
    "j0Qmht8DX9V6hC/6i/6J3sDn/DVXIbjwM2A7PnglCUuQEYZzYg96f38f4KRcEWU19yWwnf1ZDJ4AhkIPu2Pyae6WM724Z1DXDiAT"
    "1OmBr2odwiszImAFtrphll6C0LIvAOxkbHRqlE+B9CBk99voebYFKtkBaObQbZ0GA5qR9df0BDAEeqgIpJmnnyHIDNJ9cDr3wz72"
    "CsgIubfCORUSYKsXvsp1iKy8G5A2jClLEL74HjekoJzTez8rkOaDTBxDz3Nfgew99L6XGQWkB5HtAs+bAwyBnlfN3NXL4A6AdJzq"
    "Upkl4q9+C1peFbRwqbvb59RZfEYEZkUDIsKAFi2HMKODR/mYQZoJZfWg97n/BufE3kyUb5QbgpghAgXK7dsjv9fzAKfS2AgAMMrX"
    "Gv7oNGJpD9JT2e2pve+h+7dfhuw97Pa6wYxFAmzHYZZeAhGeMaTxITSwstH7/H2w218dk/EJBFYSel5N0F29jIwngNNoZGaQMX1p"
    "e9rCcUMTNGjJOSuQHoDsPICe38ZGFoGTeH8y+MEPcjN6Qkf8pYdgHX4WZEZH3/Pdz2JNIwgz+pr7v5HHAU8Ap+AWlsQ0ny/8cndK"
    "PhfJy9eI5eDWYAUyQnA693/QEwwxJzh9XM6EeI0Q4ju/i9S+n4DMyBiNT1DS4nBhCWTy6INQFrB95JJxTwBDwMwUqLzCkorVsCXX"
    "LEFGCLLrALr7PIERyM6IzCAzhOTrP0DyjR+4E8qxnllIALEDNgut4MLNmbld/Yhv8wQwGPVQRMRmXtVXRKRSOHZaG7YMmCVID0F2"
    "7h95OBj4HjOC1N5/Q3znP4F0f98TY7pkVixDoZDWy4Vv+Iqr/h+3NmqD1T2ciieAQdnCHIsJs2zVMTtUfchvCgy4DfrgsAQZwdOH"
    "g8FE0B/ifRLxl74J0gwMyCePHnJXJb5AhLQZq35Ho0izewIYBCJiXF2iEdERKlz69+GicrC0Rv5RM3MC2ZkZDnoOZdy6467lWbnp"
    "XzMP1rvPufkCEpn5wdjLzRiCDbKUjM7t0udccx8zExrnZ/WBngCGoq7ZicViIjznqq2J6Mpun0EGkEVRSd+coHM/ep7dAqdzP4Qv"
    "H6QH3L/+fNhHfo/e5+8fkCcYu/GJCMpOyeIZNYac2vDPAaKDL774iE7UklX0yAsEDYFbfBIjAEkzf/ZGFSl9xuk6rEsYTCNtDugb"
    "DroOonv7f0Fg7sfdSh9WcI69jNSex8DSGmWId3AUs8wL+fTjduHzxXOvuqctFtNX1DU7Q5bYnYIngGEgalEcgwi1tPy+45df+vew"
    "fbyxK+5kysNG6LWsQLofbPci/srD/UUc7CTcCZ9mnLHxQQTItNKCZSJQdlkLEXVzW0wfbj/laR9xZlcw8WFu1bBtG6yPPLJY7P76"
    "8yfe+ImQIkSCst0ilDktom8y2J9gOrMScyKC49jOlMKonijZ9FL+RbfXsUqPWAR6Kt4cYATc07ka4QsXvJwsbGgMly6FgbRSnG0v"
    "40xPz2zq4MxGjzO6JoKU0imMBHSnePUreXV/uoHVtWPauOAJIAuoqUm2tcX06KyGH6cjy27w55dpOlmcvQjO4rUQQSrp5Id13YnO"
    "fqWz+MoNRNQBtKqxnBnkCSBLGhpaHN7abBSuuv3xuFF2rT+vjAxKM2ezMjhLEBGk4zj5YVO3A5WvduvT1pfMvrzdLWQdmxi9OcAo"
    "6dtZdOS3X78umtj1aM/hV0iJgCISWi63DjMEs520C/JDppW/YlfXzC9cUVFRcWK4zTjZ4AlgDOzY0WysWPGI3f3W9ut97U8/6hz+"
    "teiOp8FksBCgs3oPIhJgJZUORxSXlCNVXP+qf8mfX0FEXa2tjVpT07YzOkHUE8AY4baYTg0tTqLj0Bp68zt3yI7XrrW6D/tTtnJI"
    "+DQSdGbbyVzDS5ZpLRwKgaLVh8O1a7/eM/MT348SHT/Tnt/fzJl+wGSGWxs1yvRA6+2frUTHmz9W7/5qRvzEIaRsxUI3FQHMpGlE"
    "RIMv/zImIAKzUpmbGQllJ5AXjQpROA9O4UVPRZZ+ZhMR9QBALBYTLS3ZRfpGwhPAGcLMAlsI1ALVzhwJ7f/57dz+4mbq2VfJ3X+E"
    "EIyurm4opRwIg0gIpv7YAINZgZUiKIuDwZDu9/thsQFRNB/+KbN+qlVf/Q/wl/yciJjbYjrqt5yVE0L78ARwlmCOib74OzMXofeN"
    "Gb0HXt0ijz3nd9LJtUVR05/uPgrIpBsGZgkIw93ebUTgy5uO9mPHd+VXLf9jyih7ITJv0w9JD74JmQTOKFU4PJ4AziLMIGxvOy0P"
    "z8wL0bl7aufux9np2EtOugNweqH7igF/EfwlS1R46c0CCL/Q5+b733uWxnqPc0hmh7Foa4vp3HbFqPIt3BbT3ZtFcM5vFgF4HuCc"
    "4G6D30Z9+w5Po7ERQCMAjCma5+Hh4eHh4eExWv4//4h8iTBJTNIAAAAASUVORK5CYII="
)
_APP_ICON_PNG = base64.b64decode(_APP_ICON_PNG_B64)

# Ikone kategorija (unutarnji SVG elementi, viewBox 24x24, linijski stil).
# Izvor: Lucide v0.460.0 (ISC licenca, https://lucide.dev), osim "sneaker"
# (tenisica) koja je nacrtana ručno u istom stilu jer je Lucide nema.
# Ključevi su stabilne oznake ikona: kategorija u bazi sprema oznaku, a
# čarobnjak nudi ovu biblioteku za izbor. Oznake se ne smiju preimenovati.
CATEGORY_ICON_LIBRARY = {
    "apple": '<path d="M12 20.94c1.5 0 2.75 1.06 4 1.06 3 0 6-8 6-12.22A4.91 4.91 0 0 0 17 5c-2.22 0-4 1.44-5 2-1-.56-2.78-2-5-2a4.9 4.9 0 0 0-5 4.78C2 14 5 22 8 22c1.25 0 2.5-1.06 4-1.06Z"/><path d="M10 2c1 .5 2 2 2 5"/>',
    "coffee": '<path d="M10 2v2"/><path d="M14 2v2"/><path d="M16 8a1 1 0 0 1 1 1v8a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V9a1 1 0 0 1 1-1h14a4 4 0 1 1 0 8h-1"/><path d="M6 2v2"/>',
    "house": '<path d="M15 21v-8a1 1 0 0 0-1-1h-4a1 1 0 0 0-1 1v8"/><path d="M3 10a2 2 0 0 1 .709-1.528l7-5.999a2 2 0 0 1 2.582 0l7 5.999A2 2 0 0 1 21 10v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "paw": '<circle cx="11" cy="4" r="2"/><circle cx="18" cy="8" r="2"/><circle cx="20" cy="16" r="2"/><path d="M9 10a5 5 0 0 1 5 5v3.5a3.5 3.5 0 0 1-6.84 1.045Q6.52 17.48 4.46 16.84A3.5 3.5 0 0 1 5.5 10Z"/>',
    "pill": '<path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/>',
    "shirt": '<path d="M20.38 3.46 16 2a4 4 0 0 1-8 0L3.62 3.46a2 2 0 0 0-1.34 2.23l.58 3.47a1 1 0 0 0 .99.84H6v10c0 1.1.9 2 2 2h8a2 2 0 0 0 2-2V10h2.15a1 1 0 0 0 .99-.84l.58-3.47a2 2 0 0 0-1.34-2.23z"/>',
    "backpack": '<path d="M4 10a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4v10a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/><path d="M8 10h8"/><path d="M8 18h8"/><path d="M8 22v-6a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v6"/><path d="M9 6V4a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"/>',
    "sneaker": '<path d="M3 7h3l2 3 3-1 2.5 2.5 5.5 1.5a3 3 0 0 1 2 2.8V18a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z"/><path d="M3 16h18"/><path d="m9.5 12.5 1.5-1.5"/><path d="m12.5 14 1.5-1.5"/>',
    "car": '<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/>',
    "umbrella": '<path d="M22 12a10.06 10.06 1 0 0-20 0Z"/><path d="M12 12v8a2 2 0 0 0 4 0"/><path d="M12 2v1"/>',
    "phone": '<rect width="14" height="20" x="5" y="2" rx="2" ry="2"/><path d="M12 18h.01"/>',
    "bolt": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "flame": '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "trash": '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>',
    "landmark": '<line x1="3" x2="21" y1="22" y2="22"/><line x1="6" x2="6" y1="18" y2="11"/><line x1="10" x2="10" y1="18" y2="11"/><line x1="14" x2="14" y1="18" y2="11"/><line x1="18" x2="18" y1="18" y2="11"/><polygon points="12 2 20 7 4 7"/>',
    "waves": '<path d="M2 6c.6.5 1.2 1 2.5 1C7 7 7 5 9.5 5c2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 12c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 18c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/>',
    "ticket": '<path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/><path d="M13 5v2"/><path d="M13 17v2"/><path d="M13 11v2"/>',
    "package": '<path d="M11 21.73a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73z"/><path d="M12 22V12"/><path d="m3.3 7 7.703 4.734a2 2 0 0 0 1.994 0L20.7 7"/><path d="m7.5 4.27 9 5.15"/>',
    # Dodano 2026-12: još 25 ikona za izbor u čarobnjaku (Lucide v0.460.0; oznaka -> Lucide naziv:
    # cart = shopping-cart, utensils = utensils, wine = wine, gift = gift, plane = plane
    # palm = tree-palm, bus = bus, bike = bike, fuel = fuel, baby = baby
    # graduation = graduation-cap, book = book-open, gamepad = gamepad-2, music = music
    # film = clapperboard, dumbbell = dumbbell, scissors = scissors, sparkles = sparkles
    # glasses = glasses, laptop = laptop, wrench = wrench, piggy = piggy-bank
    # donation = heart-handshake, sprout = sprout, party = party-popper)
    "cart": '<circle cx="8" cy="21" r="1" /> <circle cx="19" cy="21" r="1" /> <path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12" />',
    "utensils": '<path d="M3 2v7c0 1.1.9 2 2 2h4a2 2 0 0 0 2-2V2" /> <path d="M7 2v20" /> <path d="M21 15V2a5 5 0 0 0-5 5v6c0 1.1.9 2 2 2h3Zm0 0v7" />',
    "wine": '<path d="M8 22h8" /> <path d="M7 10h10" /> <path d="M12 15v7" /> <path d="M12 15a5 5 0 0 0 5-5c0-2-.5-4-2-8H9c-1.5 4-2 6-2 8a5 5 0 0 0 5 5Z" />',
    "gift": '<rect x="3" y="8" width="18" height="4" rx="1" /> <path d="M12 8v13" /> <path d="M19 12v7a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2v-7" /> <path d="M7.5 8a2.5 2.5 0 0 1 0-5A4.8 8 0 0 1 12 8a4.8 8 0 0 1 4.5-5 2.5 2.5 0 0 1 0 5" />',
    "plane": '<path d="M17.8 19.2 16 11l3.5-3.5C21 6 21.5 4 21 3c-1-.5-3 0-4.5 1.5L13 8 4.8 6.2c-.5-.1-.9.1-1.1.5l-.3.5c-.2.5-.1 1 .3 1.3L9 12l-2 3H4l-1 1 3 2 2 3 1-1v-3l3-2 3.5 5.3c.3.4.8.5 1.3.3l.5-.2c.4-.3.6-.7.5-1.2z" />',
    "palm": '<path d="M13 8c0-2.76-2.46-5-5.5-5S2 5.24 2 8h2l1-1 1 1h4" /> <path d="M13 7.14A5.82 5.82 0 0 1 16.5 6c3.04 0 5.5 2.24 5.5 5h-3l-1-1-1 1h-3" /> <path d="M5.89 9.71c-2.15 2.15-2.3 5.47-.35 7.43l4.24-4.25.7-.7.71-.71 2.12-2.12c-1.95-1.96-5.27-1.8-7.42.35" /> <path d="M11 15.5c.5 2.5-.17 4.5-1 6.5h4c2-5.5-.5-12-1-14" />',
    "bus": '<path d="M8 6v6" /> <path d="M15 6v6" /> <path d="M2 12h19.6" /> <path d="M18 18h3s.5-1.7.8-2.8c.1-.4.2-.8.2-1.2 0-.4-.1-.8-.2-1.2l-1.4-5C20.1 6.8 19.1 6 18 6H4a2 2 0 0 0-2 2v10h3" /> <circle cx="7" cy="18" r="2" /> <path d="M9 18h5" /> <circle cx="16" cy="18" r="2" />',
    "bike": '<circle cx="18.5" cy="17.5" r="3.5" /> <circle cx="5.5" cy="17.5" r="3.5" /> <circle cx="15" cy="5" r="1" /> <path d="M12 17.5V14l-3-3 4-3 2 3h2" />',
    "fuel": '<line x1="3" x2="15" y1="22" y2="22" /> <line x1="4" x2="14" y1="9" y2="9" /> <path d="M14 22V4a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v18" /> <path d="M14 13h2a2 2 0 0 1 2 2v2a2 2 0 0 0 2 2a2 2 0 0 0 2-2V9.83a2 2 0 0 0-.59-1.42L18 5" />',
    "baby": '<path d="M9 12h.01" /> <path d="M15 12h.01" /> <path d="M10 16c.5.3 1.2.5 2 .5s1.5-.2 2-.5" /> <path d="M19 6.3a9 9 0 0 1 1.8 3.9 2 2 0 0 1 0 3.6 9 9 0 0 1-17.6 0 2 2 0 0 1 0-3.6A9 9 0 0 1 12 3c2 0 3.5 1.1 3.5 2.5s-.9 2.5-2 2.5c-.8 0-1.5-.4-1.5-1" />',
    "graduation": '<path d="M21.42 10.922a1 1 0 0 0-.019-1.838L12.83 5.18a2 2 0 0 0-1.66 0L2.6 9.08a1 1 0 0 0 0 1.832l8.57 3.908a2 2 0 0 0 1.66 0z" /> <path d="M22 10v6" /> <path d="M6 12.5V16a6 3 0 0 0 12 0v-3.5" />',
    "book": '<path d="M12 7v14" /> <path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z" />',
    "gamepad": '<line x1="6" x2="10" y1="11" y2="11" /> <line x1="8" x2="8" y1="9" y2="13" /> <line x1="15" x2="15.01" y1="12" y2="12" /> <line x1="18" x2="18.01" y1="10" y2="10" /> <path d="M17.32 5H6.68a4 4 0 0 0-3.978 3.59c-.006.052-.01.101-.017.152C2.604 9.416 2 14.456 2 16a3 3 0 0 0 3 3c1 0 1.5-.5 2-1l1.414-1.414A2 2 0 0 1 9.828 16h4.344a2 2 0 0 1 1.414.586L17 18c.5.5 1 1 2 1a3 3 0 0 0 3-3c0-1.545-.604-6.584-.685-7.258-.007-.05-.011-.1-.017-.151A4 4 0 0 0 17.32 5z" />',
    "music": '<path d="M9 18V5l12-2v13" /> <circle cx="6" cy="18" r="3" /> <circle cx="18" cy="16" r="3" />',
    "film": '<path d="M20.2 6 3 11l-.9-2.4c-.3-1.1.3-2.2 1.3-2.5l13.5-4c1.1-.3 2.2.3 2.5 1.3Z" /> <path d="m6.2 5.3 3.1 3.9" /> <path d="m12.4 3.4 3.1 4" /> <path d="M3 11h18v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />',
    "dumbbell": '<path d="M14.4 14.4 9.6 9.6" /> <path d="M18.657 21.485a2 2 0 1 1-2.829-2.828l-1.767 1.768a2 2 0 1 1-2.829-2.829l6.364-6.364a2 2 0 1 1 2.829 2.829l-1.768 1.767a2 2 0 1 1 2.828 2.829z" /> <path d="m21.5 21.5-1.4-1.4" /> <path d="M3.9 3.9 2.5 2.5" /> <path d="M6.404 12.768a2 2 0 1 1-2.829-2.829l1.768-1.767a2 2 0 1 1-2.828-2.829l2.828-2.828a2 2 0 1 1 2.829 2.828l1.767-1.768a2 2 0 1 1 2.829 2.829z" />',
    "scissors": '<circle cx="6" cy="6" r="3" /> <path d="M8.12 8.12 12 12" /> <path d="M20 4 8.12 15.88" /> <circle cx="6" cy="18" r="3" /> <path d="M14.8 14.8 20 20" />',
    "sparkles": '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z" /> <path d="M20 3v4" /> <path d="M22 5h-4" /> <path d="M4 17v2" /> <path d="M5 18H3" />',
    "glasses": '<circle cx="6" cy="15" r="4" /> <circle cx="18" cy="15" r="4" /> <path d="M14 15a2 2 0 0 0-2-2 2 2 0 0 0-2 2" /> <path d="M2.5 13 5 7c.7-1.3 1.4-2 3-2" /> <path d="M21.5 13 19 7c-.7-1.3-1.5-2-3-2" />',
    "laptop": '<path d="M20 16V7a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v9m16 0H4m16 0 1.28 2.55a1 1 0 0 1-.9 1.45H3.62a1 1 0 0 1-.9-1.45L4 16" />',
    "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z" />',
    "piggy": '<path d="M19 5c-1.5 0-2.8 1.4-3 2-3.5-1.5-11-.3-11 5 0 1.8 0 3 2 4.5V20h4v-2h3v2h4v-4c1-.5 1.7-1 2-2h2v-4h-2c0-1-.5-1.5-1-2V5z" /> <path d="M2 9v1c0 1.1.9 2 2 2h1" /> <path d="M16 11h.01" />',
    "donation": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z" /> <path d="M12 5 9.04 7.96a2.17 2.17 0 0 0 0 3.08c.82.82 2.13.85 3 .07l2.07-1.9a2.82 2.82 0 0 1 3.79 0l2.96 2.66" /> <path d="m18 15-2-2" /> <path d="m15 18-2-2" />',
    "sprout": '<path d="M7 20h10" /> <path d="M10 20c5.5-2.5.8-6.4 3-10" /> <path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z" /> <path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z" />',
    "party": '<path d="M5.8 11.3 2 22l10.7-3.79" /> <path d="M4 3h.01" /> <path d="M22 8h.01" /> <path d="M15 2h.01" /> <path d="M22 20h.01" /> <path d="m22 2-2.24.75a2.9 2.9 0 0 0-1.96 3.12c.1.86-.57 1.63-1.45 1.63h-.38c-.86 0-1.6.6-1.76 1.44L14 10" /> <path d="m22 13-.82-.33c-.86-.34-1.82.2-1.98 1.11c-.11.7-.72 1.22-1.43 1.22H17" /> <path d="m11 2 .33.82c.34.86-.2 1.82-1.11 1.98C9.52 4.9 9 5.52 9 6.23V7" /> <path d="M11 13c1.93 1.93 2.83 4.17 2 5-.83.83-3.07-.07-5-2-1.93-1.93-2.83-4.17-2-5 .83-.83 3.07.07 5 2Z" />',
    "tag": '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r=".5" fill="currentColor"/>',
}
DEFAULT_CATEGORY_ICON = "tag"


def category_icon(category: Optional[str]) -> Markup:
    """Inline <svg> ikona za kategoriju (Jinja global); prazno za nepoznatu."""
    inner = CATEGORY_ICONS.get(category or "")
    if not inner:
        return Markup("")
    return Markup(
        '<svg class="cat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        + inner
        + "</svg>"
    )


def set_active_categories(rows: List[tuple]) -> None:
    """Postavi aktivne kategorije iz (naziv, opis, ikona) redova. Mijenja
    postojeće liste i rječnike na mjestu (Jinja globali drže iste objekte)."""
    CATEGORIES[:] = [(name, description) for name, description, _ in rows]
    CATEGORY_NAMES[:] = [name for name, _, _ in rows]
    CATEGORY_DESCRIPTIONS.clear()
    CATEGORY_DESCRIPTIONS.update(CATEGORIES)
    CATEGORY_ICON_KEYS.clear()
    CATEGORY_ICON_KEYS.update(
        (name, icon if icon in CATEGORY_ICON_LIBRARY else DEFAULT_CATEGORY_ICON)
        for name, _, icon in rows
    )
    CATEGORY_ICONS.clear()
    CATEGORY_ICONS.update((name, CATEGORY_ICON_LIBRARY[key]) for name, key in CATEGORY_ICON_KEYS.items())
    CATEGORY_ICON_SVG.clear()
    CATEGORY_ICON_SVG.update((name, str(category_icon(name))) for name in CATEGORY_NAMES)


# Dok init_db() ne učita kategorije iz baze, vrijedi preporučeni skup.
set_active_categories(DEFAULT_CATEGORIES)


def category_label(category: Optional[str]) -> Markup:
    """Ikona + naziv kategorije s tooltipom opisa (hover, ili dodir/fokus na
    mobitelu) — Jinja global za dashboard tablicu kategorija."""
    name = category or ""
    description = CATEGORY_DESCRIPTIONS.get(name)
    if not description:
        return category_icon(name) + escape(name)
    return Markup('<span class="cat-tip" tabindex="0" data-tip="{}">{}{}</span>').format(
        description, category_icon(name), name
    )

ICON_LINKS = """
    <link rel="icon" type="image/png" href="{{ url_for('app_icon') }}" />"""

# Mobitel / PWA: ide u <head> svakog templatea odmah nakon ICON_LINKS.
# - viewport: bez njega mobilni preglednik crta stranicu na ~980 px i smanjuje je,
#   pa @media pravila za uske ekrane nikad ne prorade.
# - manifest + apple-* meta: "Dodaj na početni zaslon" otvara aplikaciju bez trake
#   preglednika (iOS i Android). Android uz HTTPS može je i instalirati kao PWA i
#   tada se pojavljuje u izborniku "Dijeli" za slike (share_target u manifestu).
# - service worker se registrira samo u sigurnom kontekstu (HTTPS ili localhost).
MOBILE_HEAD = """
    <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
    <meta name="theme-color" content="#1C2620" />
    <link rel="manifest" href="{{ url_for('web_manifest') }}" />
    <link rel="apple-touch-icon" href="{{ url_for('pwa_icon', size=180) }}" />
    <meta name="apple-mobile-web-app-capable" content="yes" />
    <meta name="mobile-web-app-capable" content="yes" />
    <meta name="apple-mobile-web-app-status-bar-style" content="black" />
    <meta name="apple-mobile-web-app-title" content="Računi" />
    <script>
      if ('serviceWorker' in navigator && window.isSecureContext) {
        navigator.serviceWorker.register('{{ url_for('service_worker') }}').catch(function () {});
      }
      window.BMS_RESIZE = { factor: {{ client_resize_factor }}, minShortSide: {{ client_resize_min_short_side }} };
      // Zaglavlje na vrhu (vidi BASE_STYLE): nakon listanja postaje niže (html.is-scrolled).
      // Prag s histerezom, i samo kad je stranica dovoljno duga: niža traka skraćuje
      // stranicu, pa bi se na jedva duljoj stranici klasa palila i gasila u krug.
      (function () {
        var root = document.documentElement;
        function update() {
          var bar = document.querySelector('.topbar');
          var y = window.scrollY || 0;
          var room = root.scrollHeight - window.innerHeight;
          var on = root.classList.contains('is-scrolled');
          if (!on && y > 60 && room > 160) root.classList.add('is-scrolled');
          else if (on && y < 8) root.classList.remove('is-scrolled');
          if (bar) root.style.setProperty('--topbar-h', Math.round(bar.getBoundingClientRect().height) + 'px');
        }
        window.addEventListener('scroll', update, { passive: true });
        window.addEventListener('resize', update);
        window.addEventListener('pageshow', update);
        document.addEventListener('DOMContentLoaded', update);
      })();
      // Oblačić s opisom kategorije (.cat-tip[data-tip]): jedan element s position: fixed,
      // pa ga ne odsijeca tablica ili kartica s overflow: hidden/auto. Ispod ikone, a iznad
      // kad ispod nema mjesta; vodoravno unutar prozora. Hover na računalu, dodir/fokus na
      // mobitelu; tekst ide kroz textContent. Delegirano, pa radi i za nove retke stavki.
      (function () {
        var root = document.documentElement;
        root.classList.add('has-tips');
        var tip = null, owner = null;
        function hide() { if (tip) tip.hidden = true; owner = null; }
        function show(el) {
          var text = el.getAttribute('data-tip');
          if (!text) { hide(); return; }
          if (!tip) {
            tip = document.createElement('div');
            tip.className = 'bms-tip';
            tip.setAttribute('role', 'tooltip');
            document.body.appendChild(tip);
          }
          owner = el;
          tip.textContent = text;
          tip.hidden = false;
          var r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
          var gap = 6, margin = 8, vw = root.clientWidth, vh = window.innerHeight;
          var bar = document.querySelector('.topbar');
          var topLimit = bar && getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom + 9 : 0;
          var top = r.bottom + gap;
          if (top + t.height > vh - margin && r.top - gap - t.height >= topLimit + margin) top = r.top - gap - t.height;
          var left = Math.min(Math.max(margin, r.left), vw - t.width - margin);
          tip.style.left = Math.max(margin, left) + 'px';
          tip.style.top = Math.max(margin, top) + 'px';
        }
        function target(event) { return event.target.closest ? event.target.closest('.cat-tip') : null; }
        document.addEventListener('mouseover', function (event) { var el = target(event); if (el && el !== owner) show(el); });
        document.addEventListener('mouseout', function (event) {
          var el = target(event);
          if (el && el === owner && !(event.relatedTarget && el.contains(event.relatedTarget)) && document.activeElement !== el) hide();
        });
        document.addEventListener('focusin', function (event) { var el = target(event); if (el) show(el); });
        document.addEventListener('focusout', function (event) { if (target(event) === owner) hide(); });
        document.addEventListener('keydown', function (event) { if (event.key === 'Escape') hide(); });
        // Listanje (i ono koje izazove sam fokus ili dodir) pomiče oblačić s ikonom;
        // skriva ga tek kad ikona izađe iz prozora.
        var pending = false;
        function follow() {
          if (!owner || pending) return;
          pending = true;
          requestAnimationFrame(function () {
            pending = false;
            if (!owner) return;
            var r = owner.getBoundingClientRect();
            if (r.bottom < 0 || r.top > window.innerHeight || !owner.isConnected) hide(); else show(owner);
          });
        }
        window.addEventListener('scroll', follow, { passive: true, capture: true });
        window.addEventListener('resize', follow);
      })();
    </script>"""


# Smanjivanje slike u pregledniku prije slanja (forme s klasom js-autosubmit na
# dashboardu i js-resize-submit na računu). Preglednik prvo izračuna sha256
# IZVORNE datoteke (duplikati ostaju bajt-točni kao i bez ovoga), zatim je na
# canvasu proporcionalno smanji na CLIENT_RESIZE_FACTOR (0.50 = pola širine
# i visine), ali kraća stranica ne ide ispod CLIENT_RESIZE_MIN_SHORT_SIDE px (uske,
# duge trake računa inače postanu nečitljive za OCR); JPEG 85. Pošalje smanjenu sliku + hash u polju image_sha256. Ako išta ne uspije
# (stari preglednik, HEIC na Androidu, premalo memorije), šalje se izvornik i
# server sve radi kao prije. crypto.subtle postoji samo na HTTPS-u/localhostu,
# pa za http:// na LAN-u postoji i JS implementacija SHA-256.
# Napomena: ide u Jinja predložak, pa JS ne smije sadržavati dvostruke vitičaste
# zagrade ni otvarati Jinja komentar (vitičasta zagrada + ljestve).
CLIENT_RESIZE_JS = r"""
    <script>
      (function () {
        var RS = window.BMS_RESIZE || { factor: 0.5, minShortSide: 750 };
        var K = [0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
          0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
          0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
          0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
          0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
          0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
          0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
          0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
        function sha256Js(bytes) {
          var H = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
          var len = bytes.length;
          var padded = new Uint8Array(((len + 9 + 63) >> 6) << 6);
          padded.set(bytes); padded[len] = 0x80;
          var dv = new DataView(padded.buffer);
          dv.setUint32(padded.length - 8, Math.floor(len / 0x20000000));
          dv.setUint32(padded.length - 4, (len << 3) >>> 0);
          var W = new Int32Array(64), t, a, b, c, d, e, f, g, h, x, y, t1, t2;
          for (var off = 0; off < padded.length; off += 64) {
            for (t = 0; t < 16; t++) W[t] = dv.getUint32(off + t * 4);
            for (t = 16; t < 64; t++) {
              x = W[t - 15]; y = W[t - 2];
              W[t] = (W[t - 16] + (((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3)) + W[t - 7]
                      + (((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10))) | 0;
            }
            a = H[0]; b = H[1]; c = H[2]; d = H[3]; e = H[4]; f = H[5]; g = H[6]; h = H[7];
            for (t = 0; t < 64; t++) {
              t1 = (h + (((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7)))
                    + ((e & f) ^ (~e & g)) + K[t] + W[t]) | 0;
              t2 = ((((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10)))
                    + ((a & b) ^ (a & c) ^ (b & c))) | 0;
              h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
            }
            H[0] = (H[0] + a) | 0; H[1] = (H[1] + b) | 0; H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
            H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0; H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
          }
          return H.map(function (v) { return ('00000000' + (v >>> 0).toString(16)).slice(-8); }).join('');
        }
        window.bmsSha256Js = sha256Js;
        function sha256Hex(buffer) {
          if (window.crypto && crypto.subtle && window.isSecureContext) {
            return crypto.subtle.digest('SHA-256', buffer).then(function (digest) {
              return Array.from(new Uint8Array(digest)).map(function (v) {
                return ('0' + v.toString(16)).slice(-2);
              }).join('');
            });
          }
          return Promise.resolve(sha256Js(new Uint8Array(buffer)));
        }
        function loadImage(file) {
          return new Promise(function (resolve, reject) {
            var url = URL.createObjectURL(file);
            var img = new Image();
            img.onload = function () { resolve({ img: img, url: url }); };
            img.onerror = function () { URL.revokeObjectURL(url); reject(new Error('decode')); };
            img.src = url;
          });
        }
        // Vraća smanjeni JPEG Blob, ili null kad smanjivanje nema smisla
        // (slika je već unutar granica ili rezultat ne bi bio manji).
        function shrink(file) {
          return loadImage(file).then(function (loaded) {
            var img = loaded.img;
            // naturalWidth/Height već uzimaju u obzir EXIF orijentaciju (moderni preglednici).
            var w = img.naturalWidth, h = img.naturalHeight;
            // Proporcionalno na RS.factor širine i visine, ali kraća stranica >= RS.minShortSide.
            var scale = Math.max(RS.factor, RS.minShortSide / Math.min(w, h));
            if (!w || !h || scale >= 1) { URL.revokeObjectURL(loaded.url); return null; }
            var tw = Math.max(1, Math.floor(w * scale)), th = Math.max(1, Math.floor(h * scale));
            // Postupno prepolovljavanje: jedan korak s 4000 na 800 px daje nazubljena slova.
            var src = img, cw = w, ch = h;
            while (cw / 2 >= tw && ch / 2 >= th) {
              var half = document.createElement('canvas');
              half.width = Math.floor(cw / 2); half.height = Math.floor(ch / 2);
              var hctx = half.getContext('2d');
              hctx.imageSmoothingQuality = 'high';
              hctx.drawImage(src, 0, 0, half.width, half.height);
              src = half; cw = half.width; ch = half.height;
            }
            var canvas = document.createElement('canvas');
            canvas.width = tw; canvas.height = th;
            var ctx = canvas.getContext('2d');
            ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, tw, th);
            ctx.imageSmoothingQuality = 'high';
            ctx.drawImage(src, 0, 0, tw, th);
            URL.revokeObjectURL(loaded.url);
            return new Promise(function (resolve) { canvas.toBlob(resolve, 'image/jpeg', 0.85); })
              .then(function (blob) { return blob && blob.size < file.size ? blob : null; });
          }).catch(function () { return null; });
        }
        function prepareFile(file) {
          return file.arrayBuffer().then(function (buffer) {
            return sha256Hex(buffer);
          }).then(function (hash) {
            return shrink(file).then(function (small) {
              if (!small) return { blob: file, name: file.name, hash: hash };
              return { blob: small, name: file.name.replace(/\.[^.]*$/, '') + '.jpg', hash: hash };
            });
          }).catch(function () {
            return { blob: file, name: file.name, hash: '' };  // server sam računa hash
          });
        }
        var supported = !!(window.fetch && window.FormData && window.Promise && window.Blob &&
          Blob.prototype.arrayBuffer && window.HTMLCanvasElement && HTMLCanvasElement.prototype.toBlob);
        window.bmsSubmitUpload = function (form) {
          var input = form.querySelector('input[type="file"]');
          var files = input && input.files ? Array.prototype.slice.call(input.files) : [];
          if (!supported || !files.length) { form.submit(); return; }
          var fieldName = input.name || 'image';
          var chain = Promise.resolve([]);
          files.forEach(function (file) {  // jedna po jedna: manje memorije na mobitelu
            chain = chain.then(function (done) {
              return prepareFile(file).then(function (prepared) { done.push(prepared); return done; });
            });
          });
          chain.then(function (prepared) {
            var data = new FormData();
            Array.prototype.forEach.call(form.elements, function (el) {
              if (!el.name || el.disabled || el.type === 'file') return;
              if ((el.type === 'checkbox' || el.type === 'radio') && !el.checked) return;
              data.append(el.name, el.value);
            });
            prepared.forEach(function (p) {
              data.append(fieldName, p.blob, p.name);
              data.append('image_sha256', p.hash);
            });
            return fetch(form.action, { method: 'POST', body: data, credentials: 'same-origin' })
              .then(function (resp) {
                if (resp.redirected) { window.location.href = resp.url; return; }
                return resp.text().then(function (html) {
                  document.open(); document.write(html); document.close();
                });
              }, function () { form.submit(); });  // mreža pala prije odgovora: pošalji izvornike
          }).catch(function () { form.submit(); });
        };
        document.addEventListener('submit', function (event) {
          var form = event.target;
          if (!form.classList || !form.classList.contains('js-resize-submit')) return;
          event.preventDefault();
          var button = form.querySelector('button[type="submit"]');
          if (button) { button.disabled = true; button.textContent = 'Šaljem…'; }
          window.bmsSubmitUpload(form);
        });
      })();
    </script>"""

MOBILE_HEAD += CLIENT_RESIZE_JS

# Veličine ikona koje traže iOS (180) i Android/manifest (192, 512).
PWA_ICON_SIZES = (180, 192, 512)
_pwa_icon_cache: Dict[int, bytes] = {}


def _pwa_icon_png(size: int) -> bytes:
    """Ikona aplikacije zadane veličine, na neprozirnoj pozadini boje papira
    (iOS prozirne kutove inače puni crnom). Izvor je TornReceipt.png iz repozitorija
    (480 px) ako postoji, inače ugrađena 128 px ikona; rezultat se kešira."""
    if size in _pwa_icon_cache:
        return _pwa_icon_cache[size]
    source_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TornReceipt.png")
    try:
        source = Image.open(source_path)
    except OSError:
        source = Image.open(BytesIO(_APP_ICON_PNG))
    source = source.convert("RGBA")
    canvas = Image.new("RGBA", (size, size), (0xF2, 0xF4, 0xEC, 255))
    inner = int(size * 0.86)  # malo ruba da Android "maskable" krug ne odreže logo
    icon = source.resize((inner, inner), Image.LANCZOS)
    offset = (size - inner) // 2
    canvas.alpha_composite(icon, (offset, offset))
    out = BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=True)
    _pwa_icon_cache[size] = out.getvalue()
    return _pwa_icon_cache[size]


# Minimalni service worker: ništa ne kešira (podaci moraju biti svježi), postoji
# samo zato da je aplikacija na Androidu instalabilna kao PWA (share target).
_SERVICE_WORKER_JS = """
self.addEventListener('install', function () { self.skipWaiting(); });
self.addEventListener('activate', function (event) { event.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', function () { /* mreža, bez keša */ });
"""

FONT_LINKS = """
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link
      href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap"
      rel="stylesheet"
    />"""

# Zajednički dizajn-tokeni i bazni stilovi za sva tri Jinja2 templatea.
# Tema "Ledger & Ink": papir/knjigovodstvena traka (greenbar zebra tablice) +
# crveni "pečat" akcenti na primarnim akcijama + poderani rub na masthead traci,
# kao referenca na fizičku traku papirnatog računa koju aplikacija digitalizira.
BASE_STYLE = """
  :root {
    --paper: #F2F4EC;
    --paper-card: #FFFFFF;
    --ink: #1C2620;
    --ink-soft: #4B564A;
    --stamp: #B23A2E;
    --stamp-dark: #8C2C22;
    --ledger-stripe: #E6EFDF;
    --ledger-stripe-hover: #D8E6D2;
    --border: #C9D2C2;
    --success: #2F6B3A;

    --font-display: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
    --font-body: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  }

  * { box-sizing: border-box; }

  body {
    margin: 0;
    font-family: var(--font-body);
    background: var(--paper);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }

  .page {
    max-width: 2000px;
    margin: 0 auto;
    padding: 2.25rem 1.75rem 3.5rem;
  }

  /* --- Masthead: stilizirano kao vrh papirnatog računa, s poderanim rubom --- */
  .topbar {
    position: relative;
    background: var(--ink);
    color: var(--paper);
    padding: 1.1rem 1.75rem 1.6rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
  }

  .topbar::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: -9px;
    height: 9px;
    background-image:
      linear-gradient(135deg, var(--ink) 50%, transparent 50%),
      linear-gradient(45deg, var(--ink) 50%, transparent 50%);
    background-size: 18px 18px, 18px 18px;
    background-position: 0 0, 9px 0;
    background-repeat: repeat-x;
  }

  .topbar-brand {
    display: flex;
    align-items: center;
    gap: 0.9rem;
  }

  .topbar-logo {
    display: block;
    flex: none;
    width: 46px;
    height: 46px;
    border-radius: 11px;
  }

  /* Ikona kategorije lijevo od naziva (vidi CATEGORY_ICONS / category_icon) */
  .cat-icon {
    display: inline-block;
    width: 1.05em;
    height: 1.05em;
    margin-right: 0.5em;
    vertical-align: -0.17em;
    flex: none;
    color: var(--ink);
  }
  .cat-cell { white-space: nowrap; }
  .cat-select { display: inline-flex; align-items: center; }
  .cat-select-icon { display: inline-flex; width: 1.55em; flex: none; }

  /* Tooltip s opisom kategorije (data-tip): hover na desktopu, dodir/fokus na mobitelu */
  .cat-tip { position: relative; cursor: help; outline: none; }
  .cat-tip:focus-visible { outline: 1px dashed var(--ink-soft); outline-offset: 2px; }
  .cat-tip::after {
    content: attr(data-tip);
    position: absolute;
    left: 0;
    top: calc(100% + 6px);
    z-index: 50;
    width: max-content;
    max-width: min(22rem, 80vw);
    padding: 0.55rem 0.7rem;
    background: var(--ink);
    color: var(--paper);
    font: 400 0.8rem/1.45 var(--font-body);
    letter-spacing: 0;
    text-transform: none;
    text-align: left;
    white-space: normal;
    border-radius: 4px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
    pointer-events: none;
    opacity: 0;
    visibility: hidden;
    transition: opacity 0.12s ease;
  }
  .cat-tip:hover::after,
  .cat-tip:focus::after { opacity: 1; visibility: visible; }
  .cat-tip[data-tip=""]::after { display: none; }
  /* S JS-om (html.has-tips, skripta u MOBILE_HEAD) oblačić ne crta ::after nego jedan
     zajednički .bms-tip s position: fixed. ::after je unutar tablica i kartica s
     overflow: hidden/auto pa se kod zadnjih redaka odsijecao; .bms-tip se otvara iznad
     kad ispod nema mjesta i ostaje unutar prozora. */
  html.has-tips .cat-tip::after { display: none; }
  .bms-tip {
    position: fixed;
    z-index: 60;
    left: 0;
    top: 0;
    width: max-content;
    max-width: min(22rem, calc(100vw - 16px));
    padding: 0.55rem 0.7rem;
    background: var(--ink);
    color: var(--paper);
    font: 400 0.8rem/1.45 var(--font-body);
    text-align: left;
    white-space: normal;
    border-radius: 4px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
    pointer-events: none;
  }
  .bms-tip[hidden] { display: none; }

  .topbar-title {
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 1.05rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }

  a.topbar-home {
    display: block;
    color: inherit;
    text-decoration: none;
  }
  a.topbar-home:hover,
  a.topbar-home:focus-visible { text-decoration: underline; text-underline-offset: 0.2em; }

  .topbar-subtitle {
    font-family: var(--font-display);
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    color: var(--ledger-stripe);
    opacity: 0.8;
    margin-top: 0.2rem;
  }

  .topbar-barcode {
    display: flex;
    align-items: flex-end;
    gap: 2px;
    height: 20px;
    margin-top: 0.4rem;
    opacity: 0.55;
  }

  .topbar-barcode span {
    display: block;
    width: 2px;
    height: 100%;
    background: var(--paper);
  }

  .topbar-barcode span:nth-child(3n) { width: 3px; }
  .topbar-barcode span:nth-child(5n) { height: 65%; }
  .topbar-barcode span:nth-child(7n) { height: 45%; }

  .topbar-actions {
    display: flex;
    gap: 0.6rem;
    align-items: center;
  }

  /* --- Gumbi: potpisni "pečat" element na primarnim akcijama --- */
  a.button,
  button.button,
  label.button {
    display: inline-flex;
    flex-direction: row;
    align-items: center;
    justify-content: center;
    gap: 0.35rem;
    padding: 0.5rem 1rem;
    font-family: var(--font-display);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    border-radius: 3px;
    border: 1.5px solid transparent;
    cursor: pointer;
    text-decoration: none;
    transition: transform 0.1s ease, background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
  }

  .button-onbar {
    color: var(--paper);
    border-color: rgba(255, 255, 255, 0.55);
    background: transparent;
  }
  .button-onbar:hover {
    background: rgba(255, 255, 255, 0.14);
    border-color: var(--paper);
  }

  .button-primary {
    color: var(--stamp);
    border-color: var(--stamp);
    background: var(--paper-card);
  }
  .button-primary:hover {
    background: var(--stamp);
    color: var(--paper-card);
  }
  .button-primary:active {
    transform: translateY(1px);
  }

  .button-secondary {
    color: var(--ink-soft);
    border-color: var(--border);
    background: var(--paper-card);
  }
  .button-secondary:hover {
    border-color: var(--ink-soft);
    color: var(--ink);
    background: var(--paper);
  }

  a.button:focus-visible,
  button.button:focus-visible,
  label.button:focus-within,
  input:focus-visible,
  select:focus-visible {
    outline: 2px solid var(--stamp);
    outline-offset: 1px;
  }

  h1, h2, h3 {
    font-family: var(--font-display);
    color: var(--ink);
    margin: 1.6rem 0 0.8rem;
    font-weight: 600;
  }

  h1 {
    font-size: 1.25rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  .card {
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.1rem 1.3rem;
    margin-top: 1.25rem;
  }

  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.8rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px dashed var(--border);
  }

  .card-header h2,
  .card-header h3 {
    margin: 0;
  }

  .card-header small {
    font-family: var(--font-display);
    font-size: 0.72rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ink-soft);
  }

  .alert {
    margin-top: 1.1rem;
    border-radius: 3px;
    padding: 0.8rem 1rem;
    border: 1px solid var(--border);
    border-left: 4px solid var(--ink-soft);
    background: var(--paper-card);
    font-size: 0.88rem;
    color: var(--ink);
  }

  .alert-error {
    border-left-color: var(--stamp);
    color: var(--stamp-dark);
  }

  .alert-success {
    border-left-color: var(--success);
    color: var(--success);
  }

  .alert-warning {
    border-left-color: #C98A00;
    color: var(--ink);
  }

  .alert-info {
    border-left-color: var(--ink-soft);
    color: var(--ink-soft);
  }

  .panel-form {
    margin-top: 1.1rem;
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1rem 1.2rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem 1.1rem;
  }

  form { margin: 0; }

  label {
    font-family: var(--font-display);
    font-size: 0.72rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ink-soft);
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
  }

  input[type="text"],
  input[type="number"],
  input[type="file"],
  select {
    border-radius: 2px;
    border: 1px solid var(--border);
    padding: 0.42rem 0.55rem;
    font-size: 0.88rem;
    font-family: var(--font-body);
    background: var(--paper-card);
    color: var(--ink);
  }

  input[type="checkbox"] {
    margin-right: 0.3rem;
  }

  .label-checkbox {
    flex-direction: row;
    align-items: center;
  }

  .cell-link {
    color: inherit;
    text-decoration: none;
  }

  pre {
    font-family: var(--font-display);
    font-size: 0.78rem;
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 0.6rem 0.75rem;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 0.6rem;
    background: var(--paper-card);
  }

  th, td {
    padding: 0.5rem 0.6rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
    font-size: 0.84rem;
  }

  th {
    background: var(--ink);
    color: var(--paper);
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 0.72rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }

  th a {
    color: inherit;
    text-decoration: none;
  }

  tbody tr:nth-child(even) td {
    background: var(--ledger-stripe);
  }

  tbody tr:hover td {
    background: var(--ledger-stripe-hover);
  }

  .warranty-pill {
    display: inline-block;
    padding: 0.05rem 0.4rem;
    border: 1px solid currentColor;
    border-radius: 2px;
    font-family: var(--font-display);
    font-size: 0.68rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }

  .warranty-yes { color: var(--success); }
  .warranty-no { color: var(--ink-soft); opacity: 0.7; }

  .amount-cell {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: var(--font-display);
  }

  .amount-header { text-align: right; }

  .empty {
    margin-top: 2rem;
    font-family: var(--font-display);
    font-size: 0.85rem;
    color: var(--ink-soft);
  }

  .small-text {
    font-size: 0.8rem;
    color: var(--ink-soft);
  }

  /* Oznaka obaveznog polja (*) i fusnota ispod obrasca */
  .req { color: var(--stamp); font-weight: 700; }
  /* label je globalno flex stupac; ovdje * mora ostati u istom retku */
  .req-label { flex-direction: row; align-items: baseline; gap: 0.3rem; }
  .form-footnote { margin: 0.6rem 0 0; }

  /* Datum u filterima na početnoj: natpis iznad, polje + gumb kalendara u retku */
  .date-filter { display: flex; flex-direction: column; gap: 0.3rem; }
  .date-filter .date-field-row { display: flex; }
  .date-filter .date-field-row input { flex: 1 1 auto; min-width: 0; width: 10.5rem; }

  /* --- Date picker: "Ledger Stamp Grid" kalendar helper za polja datuma --- */
  .date-field {
    position: relative;
  }

  .date-field-row {
    display: inline-flex;
    gap: 0.4rem;
  }

  .date-picker-toggle {
    padding: 0.42rem 0.55rem;
    line-height: 1;
  }

  .date-picker-popup.opens-up { top: auto; bottom: calc(100% + 6px); }
  .date-picker-popup {
    position: absolute;
    top: calc(100% + 6px);
    left: 0;
    z-index: 30;
    width: 272px;
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    box-shadow: 0 8px 20px rgba(28, 38, 32, 0.18);
    overflow: hidden;
  }

  .date-picker-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--ink);
    color: var(--paper);
    padding: 0.5rem 0.6rem;
    font-family: var(--font-display);
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.08em;
  }

  .date-picker-nav {
    width: 22px;
    height: 22px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: transparent;
    color: var(--paper);
    border: 1px solid rgba(255, 255, 255, 0.55);
    border-radius: 2px;
    font-family: var(--font-display);
    cursor: pointer;
  }

  .date-picker-nav:hover {
    background: rgba(255, 255, 255, 0.14);
    border-color: var(--paper);
  }

  .date-picker-weekdays {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    background: var(--ledger-stripe);
    padding: 0.35rem 0;
    font-family: var(--font-display);
    font-size: 0.6rem;
    letter-spacing: 0.03em;
    text-align: center;
    color: var(--ink-soft);
  }

  .date-picker-week {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
  }

  .date-picker-week:nth-child(even) {
    background: var(--ledger-stripe);
  }

  .date-picker-day {
    border: none;
    background: transparent;
    padding: 0.42rem 0;
    font-family: var(--font-display);
    font-size: 0.78rem;
    color: var(--ink);
    cursor: pointer;
    position: relative;
  }

  .date-picker-day:hover:not(:disabled) {
    background: var(--ledger-stripe-hover);
  }

  .date-picker-day-outside {
    color: var(--border);
  }

  .date-picker-day:disabled {
    color: var(--border);
    cursor: not-allowed;
  }

  .date-picker-day-today {
    font-weight: 600;
  }

  .date-picker-day-selected {
    color: var(--stamp-dark);
    font-weight: 700;
  }

  .date-picker-day-selected::after {
    content: "";
    position: absolute;
    inset: 2px 8px;
    border: 1.5px solid var(--stamp);
    border-radius: 50%;
    transform: rotate(-6deg);
    pointer-events: none;
  }

  @media (max-width: 768px) {
    .page { padding: 1.25rem; }
    .topbar { flex-direction: column; align-items: flex-start; gap: 0.5rem; }
    table { font-size: 0.8rem; display: block; overflow-x: auto; white-space: nowrap; }
    .date-picker-popup { width: calc(100vw - 2.5rem); }
  }

  /* --- Mobitel (<= 600 px) -------------------------------------------------
     .only-mobile / .only-desktop: isti template nosi oba prikaza tamo gdje se
     raspored bitno razlikuje (npr. tablica računa -> kartice). */
  .only-mobile { display: none !important; }

  /* Tablica koja se na mobitelu pretvara u kartice: svaki <tr> je kartica,
     svaki <td> red "oznaka: vrijednost" (oznaka iz data-label). */
  .mobile-list { list-style: none; margin: 0.8rem 0 0; padding: 0; }
  .mobile-card {
    display: block;
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--ink);
    border-radius: 4px;
    padding: 0.75rem 0.85rem;
    margin-bottom: 0.6rem;
    color: inherit;
    text-decoration: none;
  }
  .mobile-card:active { background: var(--ledger-stripe-hover); }
  .mobile-card-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
  }
  .mobile-card-title { font-family: var(--font-display); font-weight: 600; font-size: 0.95rem; }
  .mobile-card-amount { font-family: var(--font-display); font-weight: 700; font-size: 1.05rem; white-space: nowrap; }
  .mobile-card-meta { font-size: 0.8rem; color: var(--ink-soft); margin-top: 0.25rem; }

  /* Prekrivni "Učitavam..." dok se fotografije šalju s mobitela */
  .upload-overlay {
    position: fixed;
    inset: 0;
    z-index: 100;
    display: none;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 0.8rem;
    background: rgba(28, 38, 32, 0.82);
    color: var(--paper);
    font-family: var(--font-display);
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  .upload-overlay.is-visible { display: flex; }
  .upload-overlay-spinner {
    width: 38px;
    height: 38px;
    border: 3px solid rgba(255, 255, 255, 0.3);
    border-top-color: var(--paper);
    border-radius: 50%;
    animation: upload-spin 0.9s linear infinite;
  }
  @keyframes upload-spin { to { transform: rotate(360deg); } }

  @media (max-width: 600px) {
    .only-mobile { display: block !important; }
    .only-desktop { display: none !important; }

    .page { padding: 1rem 0.9rem 5rem; }

    /* Kompaktna traka: bez barkoda/podnaslova, manji logo, gumbi u istom redu */
    .topbar {
      flex-direction: row;
      align-items: center;
      padding: 0.6rem 0.9rem 0.9rem;
      padding-top: max(0.6rem, env(safe-area-inset-top));
    }
    .topbar-logo { width: 34px; height: 34px; border-radius: 8px; }
    .topbar-brand { gap: 0.6rem; }
    .topbar-title { font-size: 0.9rem; letter-spacing: 0.1em; }
    .topbar-subtitle, .topbar-barcode { display: none; }
    .topbar-actions { gap: 0.4rem; }

    h1 { font-size: 1.05rem; margin-top: 0.8rem; }
    h2 { font-size: 1rem; }

    /* Dodirne mete >= 44 px; 16 px font sprječava da iOS zumira na svako polje */
    a.button, button.button { min-height: 44px; padding: 0.55rem 0.9rem; }
    .topbar a.button, .topbar button.button { min-height: 38px; padding: 0.4rem 0.7rem; font-size: 0.72rem; }
    input[type="text"], input[type="number"], input[type="file"], select {
      font-size: 16px;
      min-height: 44px;
      width: 100%;
    }
    .panel-form { padding: 0.85rem; gap: 0.7rem; }
    .panel-form label, .panel-form .date-filter { width: 100%; }
    .date-filter .date-picker-toggle { min-width: 44px; }
    .card { padding: 0.85rem; }

    /* Generička tablica -> kartice (dodaj class="table-cards" i data-label na <td>) */
    table.table-cards, table.table-cards tbody { display: block; white-space: normal; background: transparent; }
    table.table-cards thead { display: none; }
    table.table-cards tr {
      display: block;
      background: var(--paper-card);
      border: 1px solid var(--border);
      border-left: 3px solid var(--ink);
      border-radius: 4px;
      padding: 0.55rem 0.75rem;
      margin-bottom: 0.6rem;
    }
    table.table-cards td,
    table.table-cards tbody tr:nth-child(even) td,
    table.table-cards tbody tr:hover td {
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
      padding: 0.25rem 0;
      border: none;
      background: transparent;
      text-align: right;
      white-space: normal;
    }
    table.table-cards td[data-label]::before {
      content: attr(data-label);
      font-family: var(--font-display);
      font-size: 0.68rem;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--ink-soft);
      text-align: left;
      flex: none;
    }
    table.table-cards td:empty { display: none; }
    table.table-cards td .button { width: 100%; margin-top: 0.3rem; }
  }

  /* ===================================================================
     Moderni sloj (prijedlog redizajna): iste boje (papir, tinta, pečat,
     zelena knjiga), mekši oblici. Mono font ostaje samo za brojeve.
     =================================================================== */
  :root {
    --radius: 12px;
    --radius-sm: 8px;
    --shadow: 0 1px 2px rgba(28, 38, 32, 0.05), 0 8px 24px rgba(28, 38, 32, 0.06);
    --heat-rgb: 47, 107, 58;
  }
  body { font-size: 15px; line-height: 1.5; }
  .page { max-width: 1480px; padding: 1.75rem clamp(1rem, 3vw, 2.5rem) 3.5rem; }

  /* Zaglavlje: tamna traka i poderani rub ostaju; naslov i gumbi bez velikih slova */
  .topbar { padding: 0.9rem clamp(1rem, 3vw, 2.5rem) 1.3rem; }
  .topbar-barcode { display: none; }
  .topbar-title { font-family: var(--font-body); font-weight: 600; font-size: 1.15rem; letter-spacing: 0; text-transform: none; }
  .topbar-subtitle { font-family: var(--font-body); letter-spacing: 0; text-transform: none; opacity: 0.75; }

  h1, h2, h3 { font-family: var(--font-body); letter-spacing: -0.01em; }
  h1 { font-size: 1.6rem; text-transform: none; letter-spacing: -0.015em; }
  h2 { font-size: 1.35rem; }
  h3 { font-size: 1.05rem; }

  a.button, button.button, label.button {
    font-family: var(--font-body);
    font-size: 0.9rem;
    font-weight: 500;
    letter-spacing: 0;
    text-transform: none;
    border-radius: var(--radius-sm);
    border-width: 1px;
    padding: 0.55rem 1rem;
    gap: 0.45rem;
  }
  .btn-icon { width: 17px; height: 17px; flex: none; }
  a.button.button-sm, button.button.button-sm { padding: 0.3rem 0.75rem; font-size: 0.82rem; min-height: 0; }
  td a.button.button-secondary.button-sm { border: 1px solid var(--border); background: var(--paper-card); color: var(--ink); }
  /* .button.x (0,2,0) jer osnovno pravilo "a.button, button.button" (0,1,1) inače
     pregazi boju obruba pa sekundarni gumbi nisu imali vidljiv rub. */
  .button.button-primary { background: var(--stamp); border-color: var(--stamp); color: #fff; box-shadow: 0 1px 2px rgba(140, 44, 34, 0.25); }
  .button.button-primary:hover { background: var(--stamp-dark); border-color: var(--stamp-dark); color: #fff; }
  .button.button-secondary { background: var(--paper-card); color: var(--ink); border-color: var(--border); }
  .button.button-secondary:hover { background: var(--ledger-stripe); border-color: var(--ink-soft); }
  .button.button-onbar { border-radius: var(--radius-sm); border-color: rgba(242, 244, 236, 0.28); color: var(--paper); background: transparent; }
  .button.button-onbar:hover { background: rgba(242, 244, 236, 0.12); border-color: rgba(242, 244, 236, 0.6); }

  /* Stavke računa: fiksne širine stupaca i polja preko cijele ćelije, da tablica
     ne izlazi iz kartice na širini laptopa (mobitel ima vlastiti raspored). */
  @media (min-width: 601px) {
    #items-table { table-layout: fixed; }
    #items-table th:nth-child(1) { width: 26%; }
    #items-table th:nth-child(2) { width: 24%; }
    #items-table th:nth-child(3) { width: 12%; }
    #items-table th:nth-child(4) { width: 12%; }
    #items-table th:nth-child(5) { width: 13%; }
    #items-table th:nth-child(6) { width: 13%; }
    #items-table input, #items-table select { width: 100%; min-width: 0; box-sizing: border-box; }
    #items-table .cat-select { display: flex; align-items: center; gap: 0.3rem; }
    #items-table .cat-select select { flex: 1 1 auto; }
    #items-table td { padding: 0.45rem 0.4rem; }
    #items-table td.c-del .button { width: 100%; padding-inline: 0.4rem; }
  }
  body #items-table td[data-label]::before { font-family: var(--font-body); font-size: 0.72rem; font-weight: 600; letter-spacing: 0; text-transform: none; }
  /* Račun: slika malo uža, da tablica stavki ima mjesta */
  @media (min-width: 901px) {
    .detail-layout .detail-image-card { flex: 0 0 42%; max-width: 560px; }
  }

  label { font-family: var(--font-body); font-size: 0.82rem; font-weight: 500; letter-spacing: 0; text-transform: none; color: var(--ink-soft); }
  input[type="text"], input[type="number"], input[type="file"], select, textarea {
    border-radius: var(--radius-sm);
    border-color: var(--border);
    min-height: 40px;
    padding: 0.45rem 0.7rem;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  input:focus-visible, select:focus-visible, textarea:focus-visible {
    outline: none;
    border-color: var(--stamp);
    box-shadow: 0 0 0 3px rgba(178, 58, 46, 0.18);
  }

  .card, .panel-form { border: 1px solid rgba(201, 210, 194, 0.7); border-radius: var(--radius); box-shadow: var(--shadow); }
  .card-header small { font-family: var(--font-body); letter-spacing: 0; text-transform: none; font-size: 0.82rem; }
  .alert { border-radius: var(--radius-sm); text-transform: none; }

  /* Tablice: svijetlo zaglavlje, zebra samo nagovještena, zaobljena kartica */
  table { border-collapse: separate; border-spacing: 0; border: 1px solid rgba(201, 210, 194, 0.7); border-radius: var(--radius); overflow: hidden; box-shadow: var(--shadow); }
  th {
    background: var(--paper-card);
    color: var(--ink-soft);
    font-family: var(--font-body);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0;
    text-transform: none;
    border-bottom: 1px solid var(--border);
  }
  th, td { padding: 0.6rem 0.75rem; }
  tbody tr:nth-child(even) td { background: rgba(230, 239, 223, 0.45); }
  tbody tr:hover td { background: var(--ledger-stripe); }
  tbody tr:last-child td, tbody tr:last-child th { border-bottom: 0; }
  .warranty-pill { border-radius: 999px; padding: 0.1rem 0.55rem; font-family: var(--font-body); font-weight: 600; letter-spacing: 0; text-transform: none; font-size: 0.72rem; }
  .warranty-no { opacity: 0.55; }

  /* --- Zaglavlje ostaje na vrhu pri listanju (sve stranice) ---
     Nakon malo listanja (html.is-scrolled, skripta u MOBILE_HEAD) traka postaje niža,
     bez podnaslova i s manjim logom, i baca sjenu (drop-shadow prati i poderani rub).
     --topbar-h mjeri skripta: sidra (#uvoz, #categories-section) i fokus ne završe ispod trake.
     z-index 40: iznad kalendara (30), ispod oblačića kategorija (50) i prekrivnog sloja (100). */
  html { scroll-padding-top: calc(var(--topbar-h, 80px) + 0.75rem); }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    transition: padding 0.2s ease, filter 0.2s ease;
  }
  .topbar-logo { transition: width 0.2s ease, height 0.2s ease; }
  html.is-scrolled .topbar {
    padding-top: max(0.45rem, env(safe-area-inset-top));
    padding-bottom: 0.75rem;
    filter: drop-shadow(0 4px 10px rgba(28, 38, 32, 0.22));
  }
  html.is-scrolled .topbar-subtitle { display: none; }
  html.is-scrolled .topbar-logo { width: 34px; height: 34px; }
  /* Tablet / usko okno: traka ostaje u jednom redu, inače bi stalno zauzimala ~130 px */
  @media (max-width: 768px) {
    .topbar { flex-direction: row; align-items: center; }
  }
  /* Mobitel položen: premalo visine za stalnu traku */
  @media (max-height: 500px) {
    .topbar { position: relative; }
  }
  @media print {
    .topbar { position: static; filter: none; }
  }

"""


# Polje datuma s kalendarom. Predložak koji ga koristi počinje s
# DATE_FIELD_MACRO (Jinja makro date_field) i prije </body> uključuje
# DATE_PICKER_JS, koji oživi svaki .date-field na stranici. Kalendar upisuje
# DD.MM.YYYY; budući dani su onemogućeni. CSS je u BASE_STYLE.
DATE_FIELD_MACRO = """
{%- macro date_field(name, value='', placeholder='', input_id='', required=false) -%}
<div class="date-field">
  <div class="date-field-row">
    <input type="text"{% if input_id %} id="{{ input_id }}"{% endif %} name="{{ name }}" value="{{ value }}"
           placeholder="{{ placeholder }}" autocomplete="off"{% if required %} required{% endif %} />
    <button type="button" class="button button-secondary date-picker-toggle" aria-label="Otvori kalendar">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <rect x="3" y="4" width="18" height="18" rx="2" />
        <line x1="16" y1="2" x2="16" y2="6" />
        <line x1="8" y1="2" x2="8" y2="6" />
        <line x1="3" y1="10" x2="21" y2="10" />
      </svg>
    </button>
  </div>
  <div class="date-picker-popup" hidden>
    <div class="date-picker-header">
      <button type="button" class="date-picker-nav date-picker-prev" aria-label="Prethodni mjesec">‹</button>
      <span class="date-picker-title"></span>
      <button type="button" class="date-picker-nav date-picker-next" aria-label="Sljedeći mjesec">›</button>
    </div>
    <div class="date-picker-weekdays">
      <span>PON</span><span>UTO</span><span>SRI</span><span>ČET</span><span>PET</span><span>SUB</span><span>NED</span>
    </div>
    <div class="date-picker-grid"></div>
  </div>
</div>
{%- endmacro %}
"""

DATE_PICKER_JS = r"""
    <script>
      (function () {
        const MONTHS = ['Siječanj', 'Veljača', 'Ožujak', 'Travanj', 'Svibanj', 'Lipanj',
          'Srpanj', 'Kolovoz', 'Rujan', 'Listopad', 'Studeni', 'Prosinac'];
        function pad2(n) { return n < 10 ? '0' + n : '' + n; }
        function toDateStr(y, m, d) { return y + '-' + pad2(m + 1) + '-' + pad2(d); }
        function toDisplay(y, m, d) { return pad2(d) + '.' + pad2(m + 1) + '.' + y; }
        // Prihvaća DD.MM.YYYY i YYYY-MM-DD (filteri na početnoj primaju oba oblika).
        function parseValue(value) {
          const text = (value || '').trim();
          let match = /^(\d{1,2})\.(\d{1,2})\.(\d{4})$/.exec(text);
          let y, m, d;
          if (match) {
            d = parseInt(match[1], 10); m = parseInt(match[2], 10) - 1; y = parseInt(match[3], 10);
          } else {
            match = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(text);
            if (!match) return null;
            y = parseInt(match[1], 10); m = parseInt(match[2], 10) - 1; d = parseInt(match[3], 10);
          }
          const dt = new Date(y, m, d);
          if (dt.getFullYear() !== y || dt.getMonth() !== m || dt.getDate() !== d) return null;
          return { y: y, m: m, d: d };
        }

        const pickers = [];

        function setup(wrapper) {
          const input = wrapper.querySelector('input');
          const toggleBtn = wrapper.querySelector('.date-picker-toggle');
          const popup = wrapper.querySelector('.date-picker-popup');
          const titleEl = wrapper.querySelector('.date-picker-title');
          const gridEl = wrapper.querySelector('.date-picker-grid');
          const now = new Date();
          const todayStr = toDateStr(now.getFullYear(), now.getMonth(), now.getDate());
          let selected = null;
          let viewYear = now.getFullYear();
          let viewMonth = now.getMonth();

          function render() {
            titleEl.textContent = MONTHS[viewMonth].toUpperCase() + ' ' + viewYear;
            gridEl.innerHTML = '';
            const startOffset = (new Date(viewYear, viewMonth, 1).getDay() + 6) % 7; // ponedjeljak = 0
            const daysInMonth = new Date(viewYear, viewMonth + 1, 0).getDate();
            const totalCells = Math.ceil((startOffset + daysInMonth) / 7) * 7;
            const selectedStr = selected ? toDateStr(selected.y, selected.m, selected.d) : null;
            let week = null;
            for (let i = 0; i < totalCells; i++) {
              if (i % 7 === 0) {
                week = document.createElement('div');
                week.className = 'date-picker-week';
                gridEl.appendChild(week);
              }
              const cellDate = new Date(viewYear, viewMonth, i - startOffset + 1);
              const cellStr = toDateStr(cellDate.getFullYear(), cellDate.getMonth(), cellDate.getDate());
              const btn = document.createElement('button');
              btn.type = 'button';
              btn.className = 'date-picker-day';
              btn.textContent = String(cellDate.getDate());
              if (cellDate.getMonth() !== viewMonth) btn.classList.add('date-picker-day-outside');
              if (cellStr === todayStr) btn.classList.add('date-picker-day-today');
              if (cellStr === selectedStr) btn.classList.add('date-picker-day-selected');
              if (cellStr > todayStr) {
                btn.disabled = true;
              } else {
                btn.addEventListener('click', function () {
                  selected = { y: cellDate.getFullYear(), m: cellDate.getMonth(), d: cellDate.getDate() };
                  input.value = toDisplay(selected.y, selected.m, selected.d);
                  input.dispatchEvent(new Event('input', { bubbles: true }));
                  input.dispatchEvent(new Event('change', { bubbles: true }));
                  close();
                });
              }
              week.appendChild(btn);
            }
          }

          function open() {
            pickers.forEach(function (other) { if (other.wrapper !== wrapper) other.close(); });
            selected = parseValue(input.value);
            viewYear = selected ? selected.y : now.getFullYear();
            viewMonth = selected ? selected.m : now.getMonth();
            render();
            popup.classList.remove('opens-up');
            popup.hidden = false;
            // Kad ispod polja nema mjesta, a iznad ima (ispod zaglavlja), kalendar se otvara prema gore.
            const box = popup.getBoundingClientRect();
            const field = wrapper.getBoundingClientRect();
            const bar = document.querySelector('.topbar');
            const topLimit = bar && getComputedStyle(bar).position === 'sticky' ? bar.getBoundingClientRect().bottom + 9 : 0;
            if (box.bottom > window.innerHeight - 8 && field.top - box.height - 6 >= topLimit + 8) popup.classList.add('opens-up');
          }

          function close() { popup.hidden = true; }

          toggleBtn.addEventListener('click', function (event) {
            event.stopPropagation();
            if (popup.hidden) open(); else close();
          });
          wrapper.querySelector('.date-picker-prev').addEventListener('click', function () {
            viewMonth -= 1;
            if (viewMonth < 0) { viewMonth = 11; viewYear -= 1; }
            render();
          });
          wrapper.querySelector('.date-picker-next').addEventListener('click', function () {
            viewMonth += 1;
            if (viewMonth > 11) { viewMonth = 0; viewYear += 1; }
            render();
          });
          pickers.push({ wrapper: wrapper, popup: popup, toggleBtn: toggleBtn, close: close });
        }

        document.querySelectorAll('.date-field').forEach(setup);

        document.addEventListener('click', function (event) {
          pickers.forEach(function (p) {
            if (!p.popup.hidden && !p.wrapper.contains(event.target)) p.close();
          });
        });
        document.addEventListener('keydown', function (event) {
          if (event.key !== 'Escape') return;
          pickers.forEach(function (p) {
            if (!p.popup.hidden) { p.close(); p.toggleBtn.focus(); }
          });
        });
      })();
    </script>
"""


INDEX_TEMPLATE = (
    DATE_FIELD_MACRO
    + """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Billing me softly</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
<style>"""
    + BASE_STYLE
    + """
  /* --- Dashboard: mobilni prikaz --- */
  /* Skriveno, ali i dalje "klikabilno" preko <label> (iOS ne otvara picker za display:none).
     !important jer mobilno pravilo za input[type=file] postavlja width:100%. */
  .visually-hidden {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    min-height: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    overflow: hidden !important;
    clip: rect(0 0 0 0) !important;
    white-space: nowrap !important;
  }
  .mobile-capture { margin-top: 0.4rem; }
  .capture-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
  .capture-button {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.45rem;
    min-height: 96px;
    border: 1.5px solid var(--stamp);
    border-radius: 4px;
    background: var(--paper-card);
    color: var(--stamp);
    font-family: var(--font-display);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    cursor: pointer;
  }
  .capture-button svg { width: 30px; height: 30px; }
  button.capture-button { width: 100%; }
  .capture-grid form { display: flex; }
  .capture-grid form > * { flex: 1 1 auto; }
  .capture-button:focus-within { outline: 2px solid var(--stamp); outline-offset: 1px; }
  .import-actions { align-items: center; }
  .capture-grid .capture-wide { grid-column: 1 / -1; }
  .capture-button:active { background: var(--stamp); color: var(--paper-card); }
  .capture-secondary { border-color: var(--border); color: var(--ink-soft); }
  .capture-manual { margin-top: 0.6rem; }
  .capture-manual .button { width: 100%; }

  /* --- Grafikon "Ukupno po mjesecima" (iznad pregleda kategorija) --- */
  .year-chart {
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1.1rem 1.25rem 0.9rem;
    margin: 0.75rem 0 1.25rem;
  }
  .year-chart-head {
    display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 0.75rem 1.5rem; margin-bottom: 1rem;
  }
  .year-chart-stats { display: flex; flex-wrap: wrap; gap: 0.4rem 1.75rem; margin: 0; }
  .year-chart-stats dt {
    font-family: var(--font-display); font-size: 0.68rem; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--ink-soft);
  }
  .year-chart-stats dd {
    margin: 0.1rem 0 0; font-family: var(--font-display); font-weight: 600;
    font-size: 1.05rem; color: var(--ink); font-variant-numeric: tabular-nums;
  }
  .year-chart-body {
    display: grid; grid-template-columns: auto 1fr; grid-template-rows: 200px auto;
    column-gap: 0.6rem;
  }
  .year-chart-yaxis { position: relative; min-width: 2.6rem; }
  .year-chart-yaxis span {
    position: absolute; right: 0; transform: translateY(50%);
    font-family: var(--font-display); font-size: 0.7rem; color: var(--ink-soft);
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  .year-chart-plot { position: relative; border-bottom: 1px solid var(--ink); }
  .year-chart-grid { position: absolute; left: 0; right: 0; border-top: 1px solid var(--ledger-stripe-hover); }
  .year-chart-avg { position: absolute; left: 0; right: 0; border-top: 1px dashed var(--stamp); z-index: 1; pointer-events: none; }
  .year-chart-avg span {
    position: absolute; right: 0; bottom: 2px; font-family: var(--font-display);
    font-size: 0.66rem; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--stamp); background: var(--paper-card); padding: 0 0.25rem;
  }
  .year-chart-cols { position: absolute; inset: 0; display: flex; gap: 6px; padding: 0 4px; }
  .year-chart-col {
    position: relative; flex: 1 1 0; min-width: 0; height: 100%;
    display: flex; align-items: flex-end; justify-content: center;
    background: none; border: 0; padding: 0; margin: 0; cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  .year-chart-col.is-empty .year-chart-bar { min-height: 0; }
  .year-chart-bar {
    position: relative; display: flex; flex-direction: column-reverse; gap: 2px;
    width: 100%; max-width: 24px; min-height: 2px;
  }
  .year-chart-seg {
    display: block; flex: 1 1 0; min-height: 1px; background: var(--ink); transition: background 0.12s, opacity 0.12s;
  }
  .year-chart-seg.is-top { border-radius: 4px 4px 0 0; }
  /* Ukupno / jedna kategorija: odabrani stupac postaje crven. Složeno: ostali stupci se priguše. */
  .year-chart-cols:not(.is-stacked) .year-chart-col:hover .year-chart-seg,
  .year-chart-cols:not(.is-stacked) .year-chart-col:focus-visible .year-chart-seg,
  .year-chart-cols:not(.is-stacked) .year-chart-col.is-active .year-chart-seg { background: var(--stamp); }
  .year-chart-cols.is-stacked:hover .year-chart-col:not(:hover) .year-chart-seg,
  .year-chart-cols.is-stacked.has-active .year-chart-col:not(.is-active) .year-chart-seg { opacity: 0.45; }
  .year-chart-col:focus-visible { outline: 2px solid var(--stamp); outline-offset: 2px; }
  .year-chart-tip {
    display: none; position: absolute; bottom: calc(100% + 6px); left: 50%;
    transform: translateX(-50%); z-index: 3; white-space: nowrap;
    background: var(--ink); color: var(--paper); border-radius: 4px;
    padding: 0.35rem 0.55rem; text-align: left; pointer-events: none;
    box-shadow: 0 2px 6px rgba(28, 38, 32, 0.25);
  }
  .year-chart-col.tip-left .year-chart-tip { left: 0; transform: none; }
  .year-chart-col.tip-right .year-chart-tip { left: auto; right: 0; transform: none; }
  .year-chart-col:hover .year-chart-tip,
  .year-chart-col:focus-visible .year-chart-tip,
  .year-chart-col.is-active .year-chart-tip { display: block; }
  .tip-month { display: block; font-family: var(--font-display); font-size: 0.66rem; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.8; }
  .tip-list { display: block; margin-top: 0.25rem; }
  .tip-row { display: flex; align-items: center; gap: 0.4rem; font-size: 0.78rem; line-height: 1.45; }
  .tip-name { flex: 1 1 auto; }
  .tip-amount { font-family: var(--font-display); font-variant-numeric: tabular-nums; padding-left: 0.75rem; }
  .tip-other .tip-name { font-style: italic; }
  .tip-sum { border-top: 1px solid rgba(242, 244, 236, 0.35); margin-top: 0.2rem; padding-top: 0.2rem; font-weight: 600; }
  .tip-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; flex: 0 0 auto; }
  .tip-value { display: block; font-family: var(--font-display); font-weight: 600; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
  .year-chart-xaxis { grid-column: 2; display: flex; gap: 6px; padding: 0.35rem 4px 0; }
  .year-chart-xaxis span {
    flex: 1 1 0; min-width: 0; text-align: center; font-family: var(--font-display);
    font-size: 0.7rem; color: var(--ink-soft); text-transform: uppercase; letter-spacing: 0.04em;
  }
  .year-chart-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem 1.25rem; }
  .yc-segmented { display: inline-flex; height: 2.1rem; border: 1px solid var(--ink); border-radius: 4px; overflow: hidden; }
  .yc-segmented button {
    font-family: var(--font-display); font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
    background: var(--paper-card); color: var(--ink); border: 0; padding: 0.45rem 0.85rem; cursor: pointer;
  }
  .yc-segmented button + button { border-left: 1px solid var(--ink); }
  .yc-segmented button[aria-pressed="true"] { background: var(--ink); color: var(--paper); }
  /* globalno label ima flex-direction: column — ovdje oznaka stoji lijevo od izbornika, u ravnini s gumbima */
  .yc-select { display: inline-flex; flex-direction: row; align-items: center; gap: 0.6rem; margin: 0; }
  .yc-select select { margin: 0; height: 2.1rem; padding: 0 0.6rem; font-size: 0.85rem; }
  .yc-select span {
    font-family: var(--font-display); font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-soft);
  }
  @media (max-width: 600px) {
    .year-chart { padding: 0.9rem 0.8rem 0.75rem; margin-top: 1rem; }
    .year-chart-controls { gap: 0.5rem; width: 100%; }
    .yc-select span { flex: 0 0 auto; }
    .yc-segmented { width: 100%; }
    .yc-segmented button { flex: 1 1 0; }
    .yc-select { width: 100%; }
    .yc-select select { flex: 1 1 auto; }
    .year-chart-bar { gap: 1px; }
    .year-chart-stats { gap: 0.3rem 1.1rem; }
    .year-chart-stats dd { font-size: 0.95rem; }
    .year-chart-body { grid-template-rows: 150px auto; column-gap: 0.4rem; }
    .year-chart-yaxis { min-width: 2.1rem; }
    .year-chart-yaxis span, .year-chart-xaxis span { font-size: 0.6rem; letter-spacing: 0; }
    .year-chart-cols, .year-chart-xaxis { gap: 3px; padding-left: 2px; padding-right: 2px; }
  }
  .month-card {
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    margin-bottom: 0.6rem;
  }
  .month-card > summary {
    list-style: none;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0.8rem 0.9rem;
    font-family: var(--font-display);
    font-weight: 600;
    cursor: pointer;
  }
  .month-card > summary::-webkit-details-marker { display: none; }
  .month-card > summary::before { content: "▸"; margin-right: 0.5rem; color: var(--ink-soft); }
  .month-card[open] > summary::before { content: "▾"; }
  .month-card > summary .month-name { flex: 1; }
  .month-cat {
    display: block;
    padding: 0.55rem 0.9rem;
    border-top: 1px dashed var(--border);
    color: inherit;
    text-decoration: none;
  }
  .month-cat:active { background: var(--ledger-stripe-hover); }
  .month-cat-bar { height: 4px; margin-top: 0.35rem; background: var(--ledger-stripe); border-radius: 2px; }
  .month-cat-bar span { display: block; height: 100%; background: var(--ink); border-radius: 2px; }

  .filters-details > summary {
    list-style: none;
    margin-top: 1rem;
    padding: 0.75rem 0.9rem;
    background: var(--paper-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    font-family: var(--font-display);
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    cursor: pointer;
  }
  .filters-details > summary::-webkit-details-marker { display: none; }
  .filters-details > summary::before { content: "▸ "; color: var(--ink-soft); }
  .filters-details[open] > summary::before { content: "▾ "; }
  .filters-active { color: var(--stamp); }

  .sort-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.9rem; }
  .sort-chips a {
    padding: 0.45rem 0.7rem;
    border: 1px solid var(--border);
    border-radius: 999px;
    background: var(--paper-card);
    color: var(--ink-soft);
    font-family: var(--font-display);
    font-size: 0.72rem;
    text-decoration: none;
  }
  .sort-chips a.is-active { border-color: var(--ink); color: var(--ink); font-weight: 600; }
  .mobile-card-items { font-size: 0.82rem; color: var(--ink); margin-top: 0.3rem; }

  /* --- Početna: zaglavlje godine, kartice s brojkama --- */
  .import-actions { gap: 0.6rem; }
  .dash-head { display: flex; align-items: center; gap: 0.9rem; margin: 2rem 0 0.9rem; flex-wrap: wrap; }
  .dash-head h2 { margin: 0; font-size: 1.6rem; letter-spacing: -0.02em; }
  .year-switch { margin: 0; }
  .year-single { font-family: var(--font-display); font-weight: 600; font-size: 1.1rem; color: var(--ink-soft); }
  .year-switch select { min-height: 36px; font-weight: 600; background: var(--paper-card); }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; }
  .kpi { background: var(--paper-card); border: 1px solid rgba(201, 210, 194, 0.7); border-radius: var(--radius); box-shadow: var(--shadow); padding: 1rem 1.15rem 0.95rem; display: flex; flex-direction: column; gap: 0.25rem; }
  .kpi-label { font-size: 0.85rem; color: var(--ink-soft); font-weight: 500; display: flex; align-items: center; gap: 0.4rem; }
  .kpi-tag { font-size: 0.7rem; font-weight: 600; color: var(--stamp); background: rgba(178, 58, 46, 0.09); border-radius: 999px; padding: 0.05rem 0.45rem; }
  .kpi-value { font-family: var(--font-display); font-size: clamp(1.35rem, 2.1vw, 1.75rem); font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .kpi-value-text { font-family: var(--font-body); font-size: clamp(1.1rem, 1.7vw, 1.35rem); display: flex; align-items: center; white-space: normal; }
  .kpi-value-text .cat-icon { width: 1.1em; height: 1.1em; color: var(--stamp); }
  .kpi-note { font-size: 0.82rem; color: var(--ink-soft); }
  .delta { font-weight: 600; font-family: var(--font-display); font-size: 0.8rem; white-space: nowrap; }
  .delta.is-up { color: var(--stamp); }
  .delta.is-down { color: var(--success); }

  /* --- Grafikon godine + udjeli kategorija --- */
  .dash-charts { display: grid; grid-template-columns: minmax(0, 2.1fr) minmax(0, 1fr); gap: 0.9rem; margin-top: 0.9rem; align-items: stretch; }
  .year-chart { margin: 0; border: 1px solid rgba(201, 210, 194, 0.7); border-radius: var(--radius); box-shadow: var(--shadow); background: var(--paper-card); }
  .year-chart-stats dt { font-family: var(--font-body); letter-spacing: 0; text-transform: none; font-size: 0.78rem; }
  .yc-segmented { border-radius: var(--radius-sm); overflow: hidden; border-color: var(--border); }
  .yc-segmented button { font-family: var(--font-body); letter-spacing: 0; text-transform: none; font-size: 0.85rem; font-weight: 500; }
  .yc-select span { font-family: var(--font-body); letter-spacing: 0; text-transform: none; }
  .year-chart-plot { border-bottom-color: var(--border); }
  .year-chart-grid { border-top: 1px dashed rgba(201, 210, 194, 0.8); }
  .year-chart-seg { background: #33413a; }
  .year-chart-seg.is-top { border-radius: 6px 6px 0 0; }
  .year-chart-xaxis span { font-family: var(--font-body); letter-spacing: 0; text-transform: none; }
  .year-chart-xaxis span.is-now { color: var(--stamp); font-weight: 700; }
  .year-chart-avg span { font-family: var(--font-body); letter-spacing: 0; text-transform: none; background: var(--paper-card); padding: 0 0.3rem; border-radius: 4px; }
  .year-chart-tip { border-radius: var(--radius-sm); box-shadow: 0 10px 30px rgba(28, 38, 32, 0.18); }

  .share-card { background: var(--paper-card); border: 1px solid rgba(201, 210, 194, 0.7); border-radius: var(--radius); box-shadow: var(--shadow); padding: 1rem 1.15rem; }
  .share-card h3 { margin: 0 0 0.8rem; }
  .share-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 0.7rem; }
  .share-row { display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.88rem; }
  .share-name { display: flex; align-items: center; min-width: 0; }
  .share-name .cat-icon { color: var(--ink-soft); }
  .share-value { font-family: var(--font-display); font-size: 0.85rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .share-bar { position: relative; display: flex; align-items: center; gap: 0.5rem; margin-top: 0.25rem; }
  .share-bar span { display: block; height: 8px; border-radius: 999px; background: linear-gradient(90deg, #2F6B3A, #4f8a58); min-width: 4px; }
  .share-list li:first-child .share-bar span { background: linear-gradient(90deg, var(--stamp-dark), var(--stamp)); }
  .share-bar em { font-style: normal; font-size: 0.75rem; color: var(--ink-soft); font-variant-numeric: tabular-nums; white-space: nowrap; }

  /* --- Tablica kategorija: toplinska karta, trend --- */
  .table-card { margin-top: 0.9rem; overflow-x: auto; border-radius: var(--radius); }
  .table-card table { margin: 0; }
  .cat-table td, .cat-table th { padding: 0.5rem 0.6rem; }
  .cat-table tbody tr:nth-child(even) td { background: transparent; }
  .cat-table .heat-cell { background: rgba(var(--heat-rgb), calc(var(--heat, 0) * 0.42)) !important; }
  .cat-table tbody tr:hover td { box-shadow: inset 0 1px 0 var(--border), inset 0 -1px 0 var(--border); }
  .cat-table .heat-cell.is-now { box-shadow: inset 2px 0 0 rgba(178, 58, 46, 0.35), inset -2px 0 0 rgba(178, 58, 46, 0.35); }
  .cat-table .zero { color: var(--border); }
  .cat-table tr.is-empty .cat-cell { opacity: 0.5; }
  .cat-table .row-total { font-weight: 600; }
  .cat-table tbody tr:last-child th { background: var(--ink); color: var(--paper); font-family: var(--font-display); font-size: 0.8rem; }
  .trend-header { width: 96px; }
  .trend-cell { padding-top: 0.2rem !important; padding-bottom: 0.2rem !important; }
  .spark { width: 84px; height: 22px; display: block; }
  .spark polyline { fill: none; stroke: var(--success); stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }

  @media (max-width: 1100px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .dash-charts { grid-template-columns: minmax(0, 1fr); }
  }
  @media (max-width: 600px) {
    .kpi-grid { gap: 0.6rem; }
    .kpi { padding: 0.8rem 0.85rem; }
    .kpi-value { font-size: 1.2rem; }
    .dash-head h2 { font-size: 1.35rem; }
    table { border-radius: var(--radius-sm); }
  }
  /* Year chart: kartica koja raste do visine susjedne kartice, stupci zaobljeni,
     tekući mjesec crven, vlastiti zbrojevi samo kad je odabrana jedna kategorija */
  .year-chart { display: flex; flex-direction: column; padding: 1rem 1.15rem 0.9rem; }
  .year-chart-body { flex: 1; grid-template-rows: minmax(230px, 1fr) auto; }
  .year-chart:not(.mode-cat) .year-chart-stats { display: none; }
  .year-chart-stats dd { font-size: 1rem; }
  .yc-segmented { border: 1px solid var(--border); background: var(--paper); padding: 3px; gap: 3px; display: inline-flex; }
  .yc-segmented button { border: 0 !important; border-radius: 6px; padding: 0.35rem 0.8rem; background: transparent; color: var(--ink-soft); }
  .yc-segmented button[aria-pressed="true"] { background: var(--paper-card); color: var(--ink); box-shadow: 0 1px 3px rgba(28, 38, 32, 0.15); }
  .yc-select { gap: 0.5rem; }
  .year-chart-yaxis span { font-size: 0.72rem; }
  .year-chart-cols { gap: clamp(4px, 1vw, 12px); padding: 0 6px; }
  .year-chart-cols:not(.is-stacked) .year-chart-col.is-now .year-chart-seg { background: var(--stamp); }
  .year-chart-avg { border-top-color: rgba(178, 58, 46, 0.55); }
  .year-chart-avg span { font-size: 0.72rem; }

  /* Mobitel: gumbi za snimanje, mjesečne kartice, filteri i kartice računa */
  .capture-button { font-family: var(--font-body); font-size: 0.92rem; font-weight: 600; letter-spacing: 0; text-transform: none; border-radius: var(--radius); border-width: 1px; box-shadow: var(--shadow); }
  .capture-grid form:first-child .capture-button { background: var(--stamp); color: #fff; border-color: var(--stamp); }
  .capture-secondary { border-color: rgba(201, 210, 194, 0.9); color: var(--ink); }
  .capture-manual .button { width: 100%; }
  .month-card { border-color: rgba(201, 210, 194, 0.7); border-radius: var(--radius); box-shadow: var(--shadow); overflow: hidden; }
  .month-card > summary { font-family: var(--font-body); }
  .month-card > summary span:last-child { font-family: var(--font-display); font-variant-numeric: tabular-nums; }
  .month-cat-bar { border-radius: 999px; }
  .month-cat-bar span { background: linear-gradient(90deg, #2F6B3A, #4f8a58); border-radius: 999px; }
  .filters-details > summary { font-family: var(--font-body); letter-spacing: 0; text-transform: none; border-radius: var(--radius); }
  .sort-chips a { font-family: var(--font-body); font-size: 0.82rem; }
  .mobile-card { border-color: rgba(201, 210, 194, 0.7); border-left: 3px solid var(--success); border-radius: var(--radius); box-shadow: var(--shadow); }
  td a.button.button-secondary.button-sm { border: 1px solid var(--border); background: var(--paper-card); color: var(--ink); }
  td a.button.button-secondary.button-sm:hover { border-color: var(--ink-soft); background: var(--ledger-stripe); }

  /* Zajedničko mjesto: značka s brojem novih slika, napomena ispod gumba */
  .import-actions { align-items: flex-start; }  /* napomena ispod gumba ne smije pomaknuti ostale gumbe */
  .import-source-form { display: flex; flex-direction: column; align-items: flex-start; gap: 0.25rem; margin: 0; }
  a.capture-button { text-decoration: none; }
  .import-badge { display: inline-flex; align-items: center; justify-content: center; min-width: 1.4rem; height: 1.4rem; padding: 0 0.4rem; margin-left: 0.5rem; border-radius: 999px; background: var(--stamp); color: #fff; font-family: var(--font-display); font-size: 0.75rem; font-weight: 700; line-height: 1; vertical-align: middle; }
  .import-badge[hidden], .import-note[hidden] { display: none; }
  .button.button-secondary.has-new, .capture-button.capture-secondary.has-new { border-color: var(--stamp); }
  .import-note { font-size: 0.78rem; font-weight: 500; color: var(--ink-soft); }
</style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
        <div class="topbar-subtitle">Evidencija troškova</div>
        <div class="topbar-barcode">{% for _ in range(28) %}<span></span>{% endfor %}</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="button button-onbar only-desktop" href="/">Osvježi</a>
        <form method="post" action="{{ url_for('export_mobile') }}" style="margin:0;">
          <button class="button button-onbar" type="submit" title="Osvježi HTML izvoz svih računa za čitanje">Izvoz</button>
        </form>
        <a class="button button-onbar" href="{{ url_for('settings_page') }}" title="Postavke uvoza i izvoza">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>
          Postavke
        </a>
      </div>
    </div>
    <div class="page">
    {% if error_message %}
      <div class="alert alert-error">
        Dogodila se greška: {{ error_message }}
      </div>
    {% endif %}
    {% if notice_message %}
      <div class="alert alert-success">{{ notice_message }}</div>
    {% endif %}
    {% if progress %}
      <div class="card" style="margin-top:1rem;">
        <h3>Koraci obrade</h3>
        <pre style="max-height:200px; overflow:auto;">{% for line in progress %}{{ line }}&#10;{% endfor %}</pre>
      </div>
    {% endif %}
    {# Načini učitavanja. Mobitel: kamera, galerija, zajedničko mjesto + ručni unos.
       PC: slike računa, ručni unos, zajedničko mjesto. Odabir datoteka odmah šalje formu
       (js-autosubmit); zajedničko mjesto je ono iz Postavki (import_source_hint = putanja). #}
    {% set image_accept = "image/*,.heic,.heif,.tif,.tiff" %}
        <div class="only-mobile mobile-capture">
      <div class="capture-grid">
        <form action="{{ url_for('upload_receipt') }}" method="post" enctype="multipart/form-data" class="js-autosubmit">
          <label class="capture-button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg>
            Slikaj račun
            <input class="visually-hidden" type="file" name="image" accept="image/*" capture="environment" />
          </label>
        </form>
        <form action="{{ url_for('upload_receipt') }}" method="post" enctype="multipart/form-data" class="js-autosubmit">
          <label class="capture-button capture-secondary">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/></svg>
            Iz galerije
            <input class="visually-hidden" type="file" name="image" accept="{{ image_accept }}" multiple />
          </label>
        </form>
        {% if import_setup_message %}
        <a class="capture-button capture-secondary capture-wide" href="{{ url_for('settings_page') }}#uvoz">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 7h-9"/><path d="M14 17H5"/><circle cx="17" cy="17" r="3"/><circle cx="7" cy="7" r="3"/></svg>
          Postavi zajedničko mjesto za uvoz
          <span class="import-note">{{ import_setup_message }}</span>
        </a>
        {% else %}
        <form action="{{ url_for('import_onedrive') }}" method="post" class="js-show-overlay capture-wide">
          <button class="capture-button capture-secondary js-import-button" type="submit" title="{{ import_source_hint }}" data-hint="{{ import_source_hint }}" data-status-url="{{ url_for('import_source_status_json') }}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/></svg>
            <span>Učitaj slike računa iz zajedničkog mjesta<span class="import-badge" hidden></span></span>
            <span class="import-note" hidden></span>
          </button>
        </form>
        {% endif %}
      </div>
      <form action="{{ url_for('upload_receipt') }}" method="post" class="capture-manual">
        <input type="hidden" name="manual" value="on" />
        <button class="button button-secondary" type="submit">Ručni unos računa</button>
      </form>
    </div>
    <div class="panel-form only-desktop import-actions">
      <form action="{{ url_for('upload_receipt') }}" method="post" enctype="multipart/form-data" class="js-autosubmit">
        <label class="button button-primary">
          <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>
          Učitaj slike računa
          <input class="visually-hidden" type="file" name="image" accept="{{ image_accept }}" multiple />
        </label>
      </form>
      <form action="{{ url_for('upload_receipt') }}" method="post">
        <input type="hidden" name="manual" value="on" />
        <button class="button button-secondary" type="submit"><svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.38 3.62a1 1 0 0 1 3 3L7.37 18.64a2 2 0 0 1-.86.5l-2.87.84a.5.5 0 0 1-.62-.62l.84-2.87a2 2 0 0 1 .5-.86z"/></svg>Ručni unos računa</button>
      </form>
      {% if import_setup_message %}
      <div class="import-source-form">
        <a class="button button-secondary" href="{{ url_for('settings_page') }}#uvoz"><svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 7h-9"/><path d="M14 17H5"/><circle cx="17" cy="17" r="3"/><circle cx="7" cy="7" r="3"/></svg>Postavi zajedničko mjesto za uvoz</a>
        <span class="import-note">{{ import_setup_message }}</span>
      </div>
      {% else %}
      <form action="{{ url_for('import_onedrive') }}" method="post" class="js-show-overlay import-source-form">
        <button class="button button-secondary js-import-button" type="submit" title="{{ import_source_hint }}" data-hint="{{ import_source_hint }}" data-status-url="{{ url_for('import_source_status_json') }}"><svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/></svg>Učitaj slike računa iz zajedničkog mjesta<span class="import-badge" hidden></span></button>
        <span class="import-note" hidden></span>
      </form>
      {% endif %}
    </div>
    <div class="upload-overlay" id="upload-overlay" role="status" aria-live="polite">
      <div class="upload-overlay-spinner"></div>
      <div>Šaljem fotografije&hellip;</div>
    </div>
    <script>
      // Odabir datoteka (kamera, galerija, datoteke) odmah šalje formu, bez
      // dodatnog "Start" gumba; prekrivni sloj pokazuje da upload traje.
      function showUploadOverlay() {
        var overlay = document.getElementById('upload-overlay');
        if (overlay) overlay.classList.add('is-visible');
      }
      document.querySelectorAll('form.js-autosubmit input[type="file"]').forEach(function (input) {
        input.addEventListener('change', function () {
          if (!input.files || !input.files.length) return;
          showUploadOverlay();
          window.bmsSubmitUpload ? window.bmsSubmitUpload(input.form) : input.form.submit();
        });
      });
      document.querySelectorAll('form.js-show-overlay').forEach(function (form) {
        form.addEventListener('submit', showUploadOverlay);
      });
      // Povratak tipkom "natrag" (bfcache) ne smije ostaviti prekrivni sloj.
      window.addEventListener('pageshow', function () {
        var overlay = document.getElementById('upload-overlay');
        if (overlay) overlay.classList.remove('is-visible');
      });
    </script>
    {# Značka s brojem novih slika na zajedničkom mjestu (import_source_status()).
       Dohvaća se nakon učitavanja, kad kartica ponovno postane vidljiva i svakih
       poll_seconds (15 s folder, 60 s OneDrive) dok je vidljiva. Poruke idu kroz textContent. #}
    {% raw %}
    <script>
      (function () {
        var buttons = Array.prototype.slice.call(document.querySelectorAll('.js-import-button'));
        if (!buttons.length || !window.fetch) return;
        var statusUrl = buttons[0].dataset.statusUrl;
        var baseTitle = document.title;
        var pollMs = 15000;
        var timer = null;

        function newImages(n) {
          var m10 = n % 10, m100 = n % 100;
          if (m10 === 1 && m100 !== 11) return n + ' nova slika';
          if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return n + ' nove slike';
          return n + ' novih slika';
        }

        function render(status) {
          var ok = status.state === 'ok';
          var count = ok ? status.count : 0;
          buttons.forEach(function (button) {
            var badge = button.querySelector('.import-badge');
            var note = button.closest('form').querySelector('.import-note');
            badge.hidden = !count;
            badge.textContent = count > 99 ? '99+' : String(count);
            badge.setAttribute('aria-label', newImages(count));
            button.classList.toggle('has-new', count > 0);
            note.hidden = ok;
            note.textContent = ok ? '' : (status.message || '');
            var summary = ok ? (count ? newImages(count) : 'Nema novih slika') : (status.message || '');
            button.title = summary + ' · ' + button.dataset.hint;
          });
          document.title = count ? '(' + count + ') ' + baseTitle : baseTitle;
        }

        function schedule() {
          clearTimeout(timer);
          if (document.visibilityState === 'visible') timer = setTimeout(refresh, pollMs);
        }

        function refresh() {
          clearTimeout(timer);
          fetch(statusUrl, { cache: 'no-store', credentials: 'same-origin' })
            .then(function (response) { return response.ok ? response.json() : Promise.reject(response.status); })
            .then(function (status) {
              pollMs = Math.max(5, status.poll_seconds || 60) * 1000;
              render(status);
            })
            .catch(function () { /* bez mreže: zadrži zadnje stanje */ })
            .then(schedule);
        }

        document.addEventListener('visibilitychange', function () {
          if (document.visibilityState === 'visible') refresh(); else clearTimeout(timer);
        });
        window.addEventListener('pageshow', function (event) { if (event.persisted) refresh(); });
        refresh();
      })();
    </script>
    {% endraw %}

    {# Grafikon po mjesecima odabrane godine (isti ?year= kao pregled kategorija).
       Načini: Ukupno | Kategorije (složeno: top 5 svakog mjeseca + "Ostale
       kategorije", boje po rangu u mjesecu, bez legende — oblačić) | jedna kategorija. Crta ga JS iz JSON-a
       (year-chart-data); odabir se pamti u localStorage. #}
    {# Naslov "Pregled kategorija po godini" s izborom godine stoji iznad grafikona;
       tablica (desktop) i mjesečne kartice (mobitel) su ispod grafikona. #}
    {% if category_summary %}
      <div class="dash-head" id="categories-section">
        <h2>Pregled godine</h2>
        {% if available_years and available_years|length > 1 %}
          <form method="get" action="{{ url_for('index') }}#categories-section" class="year-switch">
            <label class="visually-hidden" for="year-select">Godina</label>
            <select name="year" id="year-select" onchange="this.form.submit()">
              {% for year in available_years|reverse %}
                <option value="{{ year }}" {% if year == current_year %}selected{% endif %}>{{ year }}</option>
              {% endfor %}
            </select>
            <input type="hidden" name="sort" value="{{ sort_by }}" />
            <input type="hidden" name="dir" value="{{ direction }}" />
          </form>
        {% else %}
          <span class="year-single">{{ current_year }}</span>
        {% endif %}
      </div>
    {% endif %}
    {% if dashboard %}
      {# Kartice s ključnim brojkama (build_dashboard_stats) #}
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Ukupno {{ current_year }}</div>
          <div class="kpi-value">{{ money(dashboard.total, current_year) }}</div>
          {% if dashboard.comparison %}
            {% set ch = dashboard.comparison.change %}
            <div class="kpi-note"><span class="delta {{ 'is-up' if ch > 0 else 'is-down' }}">{{ '▲' if ch > 0 else '▼' }} {{ ('%.1f'|format(ch|abs)).replace('.', ',') }} %</span> {{ dashboard.comparison.label }}</div>
          {% else %}
            <div class="kpi-note">{{ dashboard.months_with_data }} {{ 'mjesec' if dashboard.months_with_data == 1 else 'mjeseca' if dashboard.months_with_data in (2, 3, 4) else 'mjeseci' }} s računima</div>
          {% endif %}
        </div>
        <div class="kpi">
          <div class="kpi-label">Prosjek po mjesecu</div>
          <div class="kpi-value">{{ money(dashboard.average, current_year) }}</div>
          <div class="kpi-note">od mjeseci s računima ({{ dashboard.months_with_data }})</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">{{ dashboard.month_card.title }}{% if dashboard.month_card.partial %} <span class="kpi-tag">do danas</span>{% endif %}</div>
          <div class="kpi-value">{{ money(dashboard.month_card.value, current_year) }}</div>
          <div class="kpi-note">{{ dashboard.month_card.note }}</div>
        </div>
        {% if dashboard.top_category %}
        <div class="kpi">
          <div class="kpi-label">Najveća kategorija</div>
          <div class="kpi-value kpi-value-text">{{ category_icon(dashboard.top_category.name) }}{{ dashboard.top_category.name }}</div>
          <div class="kpi-note">{{ money(dashboard.top_category.value, current_year) }} · {{ ('%.0f'|format(dashboard.top_category.share)) }} % godine</div>
        </div>
        {% endif %}
      </div>
    {% endif %}
    <div class="dash-charts">
    {% if year_chart %}
      <section class="year-chart" id="year-chart" aria-label="Potrošnja po mjesecima {{ current_year }}">
        <div class="year-chart-head">
          <div class="year-chart-controls">
          <div class="yc-segmented" role="group" aria-label="Prikaz grafikona">
            <button type="button" data-mode="total">Ukupno</button>
            <button type="button" data-mode="stack">Kategorije</button>
          </div>
          <label class="yc-select">
            <span>Kategorija</span>
            <select id="yc-category">
              <option value="">— sve —</option>
              {% for cat in year_chart.categories %}<option value="{{ cat.name }}">{{ cat.name }}</option>{% endfor %}
            </select>
          </label>
          </div>
          <dl class="year-chart-stats">
            <div><dt>Ukupno</dt><dd id="yc-stat-total"></dd></div>
            <div><dt>Prosjek / mj.</dt><dd id="yc-stat-avg"></dd></div>
            <div><dt>Najviše</dt><dd id="yc-stat-peak"></dd></div>
          </dl>
        </div>
        <div class="year-chart-body">
          <div class="year-chart-yaxis" id="yc-yaxis" aria-hidden="true"></div>
          <div class="year-chart-plot">
            <div id="yc-grid"></div>
            <div class="year-chart-avg" id="yc-avg"><span>prosjek</span></div>
            <div class="year-chart-cols" id="yc-cols"></div>
          </div>
          <div class="year-chart-xaxis" aria-hidden="true">
            {% for label in month_short %}<span{% if dashboard and dashboard.current_month == loop.index0 %} class="is-now"{% endif %}>{{ label }}</span>{% endfor %}
          </div>
        </div>
      </section>
      {% if dashboard %}
      <section class="share-card" aria-label="Udio kategorija u {{ current_year }}">
        <h3>Kategorije u {{ current_year }}.</h3>
        <ol class="share-list">
          {% for row in dashboard.shares %}
            <li>
              <div class="share-row">
                <span class="share-name">{% if row.name %}{{ category_icon(row.name) }}{{ row.name }}{% else %}Ostale ({{ row.count }}){% endif %}</span>
                <span class="share-value">{{ money(row.value, current_year) }}</span>
              </div>
              <div class="share-bar"><span style="width: {{ (100 * row.value / dashboard.share_peak)|round(1) }}%"></span><em>{{ ('%.0f'|format(row.share)) if row.share >= 1 else '<1' }} %</em></div>
            </li>
          {% endfor %}
        </ol>
      </section>
      {% endif %}
      <script type="application/json" id="year-chart-data">{{ dict(year_chart, year=current_year, currency=(' kn' if current_year < 2023 else ' €'), months=month_names, now=(dashboard.current_month if dashboard else none))|tojson }}</script>
      <script>
      {% raw %}
      (function () {
        var data = JSON.parse(document.getElementById('year-chart-data').textContent);
        var STORE = 'bms.yearChart';
        var state = { mode: 'total', cat: '' };
        try { var saved = JSON.parse(localStorage.getItem(STORE) || 'null'); if (saved) state = saved; } catch (e) {}
        var byName = {};
        data.categories.forEach(function (c) { byName[c.name] = c; });
        if (state.mode === 'cat' && !byName[state.cat]) state = { mode: 'total', cat: '' };

        var $ = function (id) { return document.getElementById(id); };
        var cols = $('yc-cols'), grid = $('yc-grid'), yaxis = $('yc-yaxis'), avgLine = $('yc-avg');
        var select = $('yc-category');
        var buttons = document.querySelectorAll('.yc-segmented button');

        function money(v) { return v.toFixed(2).replace('.', ',') + data.currency; }
        function thousands(v) { return Math.round(v).toString().replace(/\\B(?=(\\d{3})+(?!\\d))/g, '.'); }
        function niceMax(peak) {
          var exp = Math.pow(10, Math.floor(Math.log10(peak)));
          var steps = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
          for (var i = 0; i < steps.length; i++) { if (steps[i] * exp >= peak) return steps[i] * exp; }
          return 10 * exp;
        }
        function el(tag, cls, text) {
          var node = document.createElement(tag);
          if (cls) node.className = cls;
          if (text !== undefined) node.textContent = text;
          return node;
        }

        var OTHER_LABEL = 'Ostale kategorije';

        // Složeni prikaz: za SVAKI mjesec top N kategorija tog mjeseca (bez "Ostalo"),
        // ostatak u sivu "Ostale kategorije". Segmenti odozdo: najveći prvi, siva na vrhu.
        // Boja po rangu u mjesecu, ne po kategoriji (koja je koja: oblačić).
        function stackMonths() {
          var months = [];
          for (var mi = 0; mi < 12; mi++) {
            var cand = data.categories
              .filter(function (c) { return c.values[mi] > 0 && c.name !== data.other_name; })
              .sort(function (a, b) { return b.values[mi] - a.values[mi]; });
            var top = cand.slice(0, data.top_n);
            var parts = top.map(function (c, rank) {
              return { name: c.name, fill: data.colors[rank], value: c.values[mi] };
            });
            var topSum = parts.reduce(function (a, p) { return a + p.value; }, 0);
            var rest = Math.max(0, data.totals[mi] - topSum);
            if (rest > 0.004) parts.push({ name: OTHER_LABEL, fill: data.other_color, value: rest, other: true });
            months.push(parts);
          }
          return months;
        }

        function render() {
          var values, monthParts;
          if (state.mode === 'stack') {
            monthParts = stackMonths();
            values = data.totals.slice();
          } else {
            values = state.mode === 'cat' ? byName[state.cat].values.slice() : data.totals.slice();
            monthParts = values.map(function (v) { return v > 0 ? [{ name: '', fill: null, value: v }] : []; });
          }

          // zaglavlje
          var total = values.reduce(function (a, b) { return a + b; }, 0);
          var withData = values.filter(function (v) { return v > 0; });
          var peak = Math.max.apply(null, values);
          var avg = withData.length ? total / withData.length : 0;
          $('yc-stat-total').textContent = money(total);
          $('yc-stat-avg').textContent = money(avg);
          $('yc-stat-peak').textContent = peak > 0 ? data.months[values.indexOf(peak)] : '—';

          // skala, mreža, prosjek
          var scale = peak > 0 ? niceMax(peak) : 1;
          grid.innerHTML = ''; yaxis.innerHTML = '';
          [scale / 2, scale].forEach(function (t) {
            var line = el('div', 'year-chart-grid'); line.style.bottom = (100 * t / scale) + '%'; grid.appendChild(line);
            var lab = el('span', null, thousands(t)); lab.style.bottom = (100 * t / scale) + '%'; yaxis.appendChild(lab);
          });
          var zero = el('span', null, '0'); zero.style.bottom = '0'; yaxis.appendChild(zero);
          avgLine.hidden = withData.length < 2;
          avgLine.style.bottom = (100 * avg / scale) + '%';

          // stupci
          cols.innerHTML = '';
          cols.classList.toggle('is-stacked', state.mode === 'stack');
          values.forEach(function (monthTotal, mi) {
            var col = el('button', 'year-chart-col' + (mi < 2 ? ' tip-left' : mi > 9 ? ' tip-right' : '') + (monthTotal > 0 ? '' : ' is-empty') + (mi === data.now ? ' is-now' : ''));
            col.type = 'button';
            col.setAttribute('aria-label', data.months[mi] + ' ' + data.year + ': ' + money(monthTotal));
            var bar = el('span', 'year-chart-bar');
            bar.style.height = (100 * monthTotal / scale) + '%';
            var parts = monthParts[mi];
            parts.forEach(function (part, pi) {
              var seg = el('span', 'year-chart-seg' + (pi === parts.length - 1 ? ' is-top' : ''));
              seg.style.flexGrow = part.value;
              if (part.fill) seg.style.background = part.fill;
              bar.appendChild(seg);
            });
            // oblačić
            var tip = el('span', 'year-chart-tip');
            tip.setAttribute('role', 'tooltip');
            tip.appendChild(el('span', 'tip-month', data.months[mi] + ' ' + data.year));
            if (state.mode === 'stack' && parts.length) {
              var list = el('span', 'tip-list');
              parts.forEach(function (part) {
                var row = el('span', 'tip-row' + (part.other ? ' tip-other' : ''));
                var sw = el('span', 'tip-swatch'); sw.style.background = part.fill;
                row.appendChild(sw);
                row.appendChild(el('span', 'tip-name', part.name));
                row.appendChild(el('span', 'tip-amount', money(part.value)));
                list.appendChild(row);
              });
              tip.appendChild(list);
              var sum = el('span', 'tip-row tip-sum');
              sum.appendChild(el('span', 'tip-name', 'Ukupno'));
              sum.appendChild(el('span', 'tip-amount', money(monthTotal)));
              tip.appendChild(sum);
            } else {
              tip.appendChild(el('span', 'tip-value', money(monthTotal)));
            }
            bar.appendChild(tip);
            col.appendChild(bar);
            col.addEventListener('click', function () {
              var wasActive = col.classList.contains('is-active');
              Array.prototype.forEach.call(cols.children, function (c) { c.classList.remove('is-active'); });
              cols.classList.remove('has-active');
              if (!wasActive) { col.classList.add('is-active'); cols.classList.add('has-active'); }
            });
            cols.appendChild(col);
          });

          document.getElementById('year-chart').className = 'year-chart mode-' + state.mode;

          // kontrole
          Array.prototype.forEach.call(buttons, function (b) {
            b.setAttribute('aria-pressed', b.getAttribute('data-mode') === state.mode ? 'true' : 'false');
          });
          select.value = state.mode === 'cat' ? state.cat : '';
        }

        function setState(next) {
          state = next;
          try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) {}
          render();
        }
        Array.prototype.forEach.call(buttons, function (b) {
          b.addEventListener('click', function () { setState({ mode: b.getAttribute('data-mode'), cat: '' }); });
        });
        select.addEventListener('change', function () {
          setState(select.value ? { mode: 'cat', cat: select.value } : { mode: 'total', cat: '' });
        });
        document.addEventListener('click', function (event) {
          if (!event.target.closest || event.target.closest('.year-chart-col')) return;
          Array.prototype.forEach.call(cols.children, function (c) { c.classList.remove('is-active'); });
          cols.classList.remove('has-active');
        });
        render();
      })();
      {% endraw %}
      </script>
    {% endif %}
    </div>

    {% if category_summary %}
      <div class="table-card only-desktop">
      <table class="cat-table">
        <thead>
          <tr>
            <th>Kategorija</th>
            {% for month in month_names %}
              <th class="amount-header">{{ month }}</th>
            {% endfor %}
            <th class="amount-header">Ukupno</th>
            <th class="amount-header">Prosjek</th>
            <th class="trend-header">Trend</th>
          </tr>
        </thead>
        <tbody>
          {% for category, values in category_summary.items() %}
            {% set heat = dashboard.heat[category] if dashboard and category in dashboard.heat else none %}
            <tr class="{{ 'is-empty' if (values|sum) == 0 else '' }}">
              <td class="cat-cell">{{ category_label(category) }}</td>
                {% for value in values %}
              <td class="amount-cell heat-cell{% if dashboard and dashboard.current_month == loop.index0 %} is-now{% endif %}"{% if heat and value > 0 %} style="--heat: {{ heat[loop.index0] }}"{% endif %}>
                <a href="{{ url_for('category_items',
                            category=category,
                            year=current_year,
                            month=loop.index) }}"
                class="cell-link">{% if value > 0 %}{{ ("%.2f"|format(value)).replace(".", ",") }}{% else %}<span class="zero">–</span>{% endif %}</a>
              </td>
                {% endfor %}
              <td class="amount-cell row-total">{% if (values|sum) > 0 %}{{ ("%.2f"|format(values|sum)).replace(".", ",") }}{% else %}<span class="zero">–</span>{% endif %}</td>
              <td class="amount-cell">{% if (values|sum) > 0 %}{{ ("%.2f"|format((values|sum)/12)).replace(".", ",") }}{% else %}<span class="zero">–</span>{% endif %}</td>
              <td class="trend-cell">{% if dashboard and category in dashboard.sparks %}<svg class="spark" viewBox="0 0 84 22" aria-hidden="true"><polyline points="{{ dashboard.sparks[category] }}"/></svg>{% endif %}</td>
            </tr>
          {% endfor %}

      {# ZADNJI RED – ZBROJEVI PO MJESECIMA #}
      <tr>
        <th>Zbroj</th>
        {% for total in monthly_totals %}
          <th class="amount-header">
            {{ ("%.2f"|format(total)).replace(".", ",") }}
          </th>
        {% endfor %}
        <th class="amount-header">{{ ("%.2f"|format(monthly_totals|sum)).replace(".", ",") }}</th>
        <th class="amount-header"></th>
        <th></th>
      </tr>
        </tbody>
      </table>
      </div>

      {# Mobitel: mjeseci kao kartice (najnoviji prvi), kategorije s iznosom i trakom #}
      <div class="only-mobile">
        {% set month_ns = namespace(opened=false) %}
        {% for mi in range(11, -1, -1) %}
          {% set month_total = monthly_totals[mi] %}
          {% if month_total > 0 %}
            {% set month_rows = [] %}
            {% for category, values in category_summary.items() %}
              {% if values[mi] > 0 %}{% set _ = month_rows.append((values[mi], category)) %}{% endif %}
            {% endfor %}
            {% set month_max = (month_rows|max)[0] if month_rows else 1 %}
            <details class="month-card" {% if not month_ns.opened %}open{% endif %}>
              <summary>
                <span class="month-name">{{ month_names[mi] }}</span>
                <span>{{ ("%.2f"|format(month_total)).replace(".", ",") }}{{ ' kn' if current_year < 2023 else ' €' }}</span>
              </summary>
              {% for value, category in month_rows|sort(reverse=true) %}
                <a class="month-cat" href="{{ url_for('category_items', category=category, year=current_year, month=mi + 1) }}">
                  <div class="mobile-card-row">
                    <span class="cat-cell">{{ category_icon(category) }}{{ category }}</span>
                    <span class="amount-cell">{{ ("%.2f"|format(value)).replace(".", ",") }}</span>
                  </div>
                  <div class="month-cat-bar"><span style="width: {{ (100 * value / month_max)|round(1) }}%"></span></div>
                </a>
              {% endfor %}
            </details>
            {% set month_ns.opened = true %}
          {% endif %}
        {% endfor %}
      </div>
    {% endif %}



    {% set filters_active = filters.date_from or filters.date_to or filters.total_min is not none or filters.total_max is not none or filters.item_search or filters.warranty %}
    <details class="filters-details" id="filters-details" open>
    <summary class="only-mobile">Filteri i pretraga{% if filters_active %} <span class="filters-active">&middot; aktivni</span>{% endif %}</summary>
    <form method="get"
        action="{{ url_for('index') }}#receipts-list"
        class="panel-form">
      <input type="hidden" name="sort" value="{{ sort_by }}" />
      <input type="hidden" name="dir" value="{{ direction }}" />
      {% if available_years and available_years|length > 0 %}
        <input type="hidden" name="year" value="{{ current_year }}" />
      {% endif %}
      <div class="date-filter">
        <label for="filter-date-from">Datum računa od:</label>
        {{ date_field('date_from', filters.date_from or '', 'DD.MM.YYYY ili YYYY-MM-DD', 'filter-date-from') }}
      </div>
      <div class="date-filter">
        <label for="filter-date-to">Datum računa do:</label>
        {{ date_field('date_to', filters.date_to or '', 'DD.MM.YYYY ili YYYY-MM-DD', 'filter-date-to') }}
      </div>
      <label>Minimalni iznos:
        <input type="text" name="total_min"
               value="{{ ('%.2f'|format(filters.total_min)).replace('.', ',') if filters.total_min is not none else '' }}" />
      </label>
      <label>Maksimalni iznos:
        <input type="text" name="total_max"
               value="{{ ('%.2f'|format(filters.total_max)).replace('.', ',') if filters.total_max is not none else '' }}" />
      </label>
      <label>Pretraži stavke:
        <input type="text" name="item_search" value="{{ filters.item_search or '' }}" placeholder="npr. šunka, mlijeko..." />
      </label>
      <label>Jamstvo:
        <select name="warranty_filter">
          <option value="" {% if not filters.warranty %}selected{% endif %}>Sve</option>
          <option value="1" {% if filters.warranty == '1' %}selected{% endif %}>Da</option>
          <option value="0" {% if filters.warranty == '0' %}selected{% endif %}>Ne</option>
        </select>
      </label>
      <label>Prikaži zadnjih:
        <select name="limit">
          {% for opt in allowed_limits %}
            <option value="{{ opt }}" {% if opt == limit_value %}selected{% endif %}>
              {% if opt == 'all' %}Sve{% else %}{{ opt }}{% endif %}
            </option>
          {% endfor %}
        </select>
      </label>
      <div style="display:flex; gap:0.5rem;">
        <button class="button button-primary" type="submit">Primijeni filtere</button>
        <a class="button button-secondary" href="/">Resetiraj</a>
      </div>
    </form>
    </details>
    <script>
      // Na mobitelu su filteri sklopljeni dok nijedan nije aktivan.
      (function () {
        var details = document.getElementById('filters-details');
        if (details && window.matchMedia('(max-width: 600px)').matches && {{ 'false' if filters_active else 'true' }}) {
          details.removeAttribute('open');
        }
      })();
    </script>
    {% if receipts %}
      <div class="sort-chips only-mobile" id="receipts-list">
        {% for key, label in [('date', 'Datum'), ('total', 'Iznos'), ('updated_at', 'Ažurirano'), ('id', 'ID')] %}
          {% set is_current = sort_by == key %}
          <a class="{{ 'is-active' if is_current else '' }}"
             href="{{ url_for('index', sort=key, dir=('asc' if is_current and direction == 'desc' else 'desc')) }}#receipts-list">
            {{ label }}{% if is_current %} {{ '↓' if direction == 'desc' else '↑' }}{% endif %}
          </a>
        {% endfor %}
      </div>
      <ul class="mobile-list only-mobile">
        {% for receipt in receipts %}
          {% set currency = currency_for(receipt.date) %}
          <li>
            <a class="mobile-card" href="{{ url_for('receipt_detail', receipt_id=receipt.id) }}">
              <div class="mobile-card-row">
                <span class="mobile-card-title">{{ format_date(receipt.date) or "bez datuma" }}</span>
                <span class="mobile-card-amount">{{ ("%.2f"|format(receipt.total)).replace(".", ",") ~ ' ' ~ currency if receipt.total is not none else "—" }}</span>
              </div>
              {% if item_previews.get(receipt.id) %}
                <div class="mobile-card-items">{{ item_previews[receipt.id] }}</div>
              {% endif %}
              <div class="mobile-card-meta">
                #{{ receipt.id }}{% if receipt.time %} &middot; {{ receipt.time }}{% endif %}
                {% if receipt.warranty %} &middot; <span class="warranty-pill warranty-yes">Jamstvo</span>{% endif %}
              </div>
            </a>
          </li>
        {% endfor %}
      </ul>
      <table class="only-desktop">
        <thead>
          <tr>
            <th><a href="{{ url_for('index', sort='id', dir='asc' if sort_by != 'id' or direction == 'desc' else 'desc') }}">ID</a></th>
            <th>Stavke računa</th>
            <th><a href="{{ url_for('index', sort='date', dir='asc' if sort_by != 'date' or direction == 'desc' else 'desc') }}">Datum računa</a></th>
            <th><a href="{{ url_for('index', sort='time', dir='asc' if sort_by != 'time' or direction == 'desc' else 'desc') }}">Vrijeme računa</a></th>
            <th class="amount-header">
              <a href="{{ url_for('index', sort='total', dir='asc' if sort_by != 'total' or direction == 'desc' else 'desc') }}">
                Ukupni iznos računa (€)
              </a>
            </th>
            <th><a href="{{ url_for('index', sort='updated_at', dir='asc' if sort_by != 'updated_at' or direction == 'desc' else 'desc') }}">Datum ažuriranja računa</a></th>
            <th><a href="{{ url_for('index', sort='warranty', dir='asc' if sort_by != 'warranty' or direction == 'desc' else 'desc') }}">Jamstvo</a></th>
            <th>Akcija</th>
          </tr>
        </thead>
        <tbody>
          {% for receipt in receipts %}
          <tr>
            <td>{{ receipt.id }}</td>
            <td>{{ item_previews.get(receipt.id, '') }}</td>
            <td>{{ format_date(receipt.date) or "—" }}</td>
            <td>{{ receipt.time or "—" }}</td>
            <td class="amount-cell">
              {{ ("%.2f"|format(receipt.total)).replace(".", ",") if receipt.total is not none else "—" }}
            </td>
            <td>{{ receipt.updated_at }}</td>
            <td>
              {% if receipt.warranty %}
                <span class="warranty-pill warranty-yes">Da</span>
              {% else %}
                <span class="warranty-pill warranty-no">Ne</span>
              {% endif %}
            </td>
            <td><a class="button button-secondary button-sm" href="{{ url_for('receipt_detail', receipt_id=receipt.id) }}">Uredi</a></td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    {% else %}
      <p class="empty">Još nema obrađenih računa. Učitaj novi kako bi se ovdje pojavili.</p>
    {% endif %}
    </div>
"""
    + DATE_PICKER_JS
    + """
  </body>
</html>
"""
)



DETAIL_TEMPLATE = (
    DATE_FIELD_MACRO
    + """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Račun {{ receipt.id if receipt and receipt.id else 'Novi račun' }}</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
    <style>"""
    + BASE_STYLE
    + """
      .detail-layout {
        display: flex;
        gap: 1.5rem;
        align-items: flex-start;
        margin-top: 1rem;
        flex-wrap: wrap;
      }

      .detail-image-card {
        flex: 0 0 55%;
        max-width: 640px;
      }

      .detail-form-card {
        flex: 1 1 0;
        min-width: 0;
      }

      .receipt-image {
        width: 100%;
        height: auto;
        max-height: 100vh;
        object-fit: contain;
        border-radius: 4px;
        border: 1px solid var(--border);
        background: var(--paper);
      }

      .actions {
        margin-top: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
      }

      #items-sum-wrapper {
        margin-top: 0.5rem;
        text-align: right;
        font-size: 0.85rem;
        font-family: var(--font-display);
        color: var(--ink-soft);
      }


      .rotate-group {
        margin-top: 0.75rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
      }

      @media (max-width: 900px) {
        .detail-layout {
          flex-direction: column;
        }
        .detail-image-card,
        .detail-form-card {
          max-width: 100%;
          flex: 1 1 100%;
        }
      }

      .receipt-image-link { display: block; cursor: zoom-in; }

      .sum-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.35rem 0.6rem;
        border: 1px solid var(--border);
        border-radius: 3px;
        font-family: var(--font-display);
        font-size: 0.8rem;
        font-variant-numeric: tabular-nums;
        color: var(--ink-soft);
        background: var(--paper);
      }
      .sum-badge.is-ok { color: var(--success); border-color: var(--success); }
      .sum-badge.is-off { color: var(--stamp-dark); border-color: var(--stamp); }
      #sum-warning { display: flex; flex-direction: column; gap: 0.35rem; }
      #sum-warning[hidden] { display: none; }
      #sum-warning-text { font-family: var(--font-display); font-weight: 700; }
      .sum-warning-actions { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.3rem; }

      /* --- Mobitel: stavke kao kartice, akcije u traci zalijepljenoj za dno --- */
      @media (max-width: 600px) {
        .detail-layout { gap: 0; margin-top: 0.5rem; }
        .receipt-image { max-height: 45vh; }
        .rotate-group .button { flex: 1 1 0; }
        .rotate-group form { flex: 1 1 0; display: flex; }
        .rotate-group form .button { width: 100%; }

        .date-field-row { display: flex; width: 100%; }
        .date-field-row input { flex: 1 1 auto; }
        .date-picker-toggle { min-width: 48px; }
        .detail-form-card label { margin-top: 0.7rem; }

        #items-table, #items-table tbody { display: block; white-space: normal; background: transparent; overflow: visible; }
        #items-table thead { display: none; }
        #items-table tr {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.45rem 0.5rem;
          padding: 0.7rem;
          margin-bottom: 0.6rem;
          background: var(--paper-card);
          border: 1px solid var(--border);
          border-left: 3px solid var(--ink);
          border-radius: 4px;
        }
        #items-table td,
        #items-table tbody tr:nth-child(even) td,
        #items-table tbody tr:hover td {
          display: block;
          padding: 0;
          border: none;
          background: transparent;
        }
        #items-table td.c-desc,
        #items-table td.c-cat,
        #items-table td.c-del { grid-column: 1 / -1; }
        #items-table td[data-label]::before {
          content: attr(data-label);
          display: block;
          margin-bottom: 0.2rem;
          font-family: var(--font-display);
          font-size: 0.64rem;
          letter-spacing: 0.05em;
          text-transform: uppercase;
          color: var(--ink-soft);
        }
        #items-table .cat-select { display: flex; width: 100%; gap: 0.3rem; }
        #items-table .cat-select select { flex: 1 1 auto; min-width: 0; }
        #items-table td.c-del .button { width: 100%; min-height: 36px; }

        #items-sum-wrapper .sum-badge { display: flex; width: 100%; justify-content: center; }

        .actions {
          position: sticky;
          bottom: 0;
          z-index: 20;
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 0.5rem;
          margin: 0.9rem -0.85rem -0.85rem;
          padding: 0.6rem 0.85rem calc(0.6rem + env(safe-area-inset-bottom));
          background: var(--paper-card);
          border-top: 1px solid var(--border);
          box-shadow: 0 -6px 14px rgba(28, 38, 32, 0.08);
        }
        .actions .button { width: 100%; }
        .actions .button-primary { transform: none; background: var(--stamp); color: var(--paper-card); }
        .actions .js-back { display: none; }
      }
    </style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
        <div class="topbar-subtitle">Uređivanje računa</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="button button-onbar" href="{{ url_for('index') }}">Natrag</a>
      </div>
    </div>

    <div class="page">
      <h1>Račun {{ receipt.id if receipt and receipt.id else '(novi)' }}</h1>

      {% if form_error %}
        <div class="alert alert-error">
          {{ form_error }}
        </div>
      {% endif %}

      {% if saved %}
        <div class="alert alert-success">
          Promjene su spremljene.
        </div>
      {% endif %}

      {% if progress %}
        <div class="card" style="margin-top:1rem;">
          <div class="card-header">
            <h2>Koraci obrade</h2>
          </div>
          <pre style="max-height:200px; overflow:auto; font-size:0.8rem; margin:0;">
{% for line in progress %}{{ line }}&#10;{% endfor %}
          </pre>
        </div>
      {% endif %}

      {% if pending_count %}
        <div class="alert alert-info">
          Preostalo još {{ pending_count }} računa u redu za obradu nakon spremanja ovog.
        </div>
      {% endif %}

      <div class="detail-layout">
        <!-- LEFT: IMAGE & ROTATE -->
        <div class="card detail-image-card">
          <div class="card-header">
            <h2>Slika računa</h2>
          </div>

          {% set has_real_image = receipt and receipt.id and receipt.image_path and not receipt.image_path.startswith(('manual://', 'excel://')) %}
          {% if has_real_image %}
            {% set image_url = url_for('receipt_image', receipt_id=receipt.id) %}
            <a class="receipt-image-link" href="{{ image_url }}" target="_blank" rel="noopener" title="Otvori sliku u punoj veličini">
              <img class="receipt-image" src="{{ image_url }}" alt="Račun" />
            </a>
          {% elif preview_image_path and not preview_image_path.startswith(('manual://', 'excel://')) %}
            {% set image_url = url_for('preview_image', path=preview_image_path, v=preview_image_mtime or 0) %}
            <a class="receipt-image-link" href="{{ image_url }}" target="_blank" rel="noopener" title="Otvori sliku u punoj veličini">
              <img class="receipt-image" src="{{ image_url }}" alt="Račun" />
            </a>
          {% else %}
            <p class="small-text">Nema priložene slike.</p>
          {% endif %}

          {% if receipt and receipt.id and not is_new %}
            {% if not has_real_image %}
              <form method="post" action="{{ url_for('attach_image', receipt_id=receipt.id) }}"
                    enctype="multipart/form-data" class="js-resize-submit" style="margin-top:0.75rem;">
                <input type="file" name="image" accept="image/*" required
                       style="margin-bottom:0.5rem;" />
                <button class="button button-primary" type="submit">Pridruži sliku</button>
              </form>
            {% else %}
              <form method="post" action="{{ url_for('attach_image', receipt_id=receipt.id) }}"
                    enctype="multipart/form-data" class="js-resize-submit" style="margin-top:0.75rem;">
                <input type="file" name="image" accept="image/*" required
                       style="margin-bottom:0.5rem;" />
                <button class="button button-secondary" type="submit">Zamijeni sliku</button>
              </form>
            {% endif %}
          {% endif %}

          <p class="small-text only-desktop" style="margin-top:0.5rem;">
            <strong>Datoteka:</strong>
            {{ receipt.image_path if receipt and receipt.image_path else (preview_image_path or 'Ručni unos') }}
          </p>

          {% if rotate_target and is_new %}
            {# New, unsaved receipt – rotate via POST and re-render this page #}
            <form method="post"
                  action="{{ url_for('rotate_image_action') }}"
                  class="rotate-group">
              <input type="hidden" name="path" value="{{ rotate_target }}" />
              <input type="hidden" name="image_path" value="{{ image_path }}" />
              <input type="hidden" name="preview_image_path" value="{{ preview_image_path }}" />
              <input type="hidden" name="base_payload" value='{{ base_payload | tojson }}' />
              <input type="hidden" name="pending_payloads" value='{{ pending_payloads | tojson }}' />
              <input type="hidden" name="default_lang" value="{{ default_lang }}" />
              <input type="hidden" name="source_path" value="{{ source_path or '' }}" />

              <button class="button button-secondary" type="submit" name="direction" value="left">
                Rotiraj 90° lijevo
              </button>
              <button class="button button-secondary" type="submit" name="direction" value="right">
                Rotiraj 90° desno
              </button>
            </form>
          {% elif rotate_target %}
            {# Existing saved receipt – rotate via GET and redirect back #}
            <div class="rotate-group">
              <form method="get" action="{{ url_for('rotate_image_action') }}">
                <input type="hidden" name="path" value="{{ rotate_target }}" />
                <input type="hidden" name="next" value="{{ current_url }}" />
                <input type="hidden" name="direction" value="left" />
                <button class="button button-secondary" type="submit">
                  Rotiraj 90° lijevo
                </button>
              </form>
              <form method="get" action="{{ url_for('rotate_image_action') }}">
                <input type="hidden" name="path" value="{{ rotate_target }}" />
                <input type="hidden" name="next" value="{{ current_url }}" />
                <input type="hidden" name="direction" value="right" />
                <button class="button button-secondary" type="submit">
                  Rotiraj 90° desno
                </button>
              </form>
            </div>
          {% endif %}
        </div>

        <!-- RIGHT: FORM & ITEMS -->
        <div class="card detail-form-card">
          <div class="card-header">
            <h2>Detalji računa</h2>
            <small>Ručna korekcija podataka</small>
          </div>

          <form method="post"
                action="{% if is_new %}{{ url_for('save_new_receipt') }}{% else %}{{ url_for('receipt_detail', receipt_id=receipt.id) }}{% endif %}">
            {% if is_new %}
              <input type="hidden" name="image_path" value="{{ image_path }}" />
              <input type="hidden" name="base_payload" value='{{ base_payload | tojson }}' />
              <input type="hidden" name="pending_payloads" value='{{ pending_payloads | tojson }}' />
              <input type="hidden" name="preview_image_path" value="{{ preview_image_path }}" />
              <input type="hidden" name="source_path" value="{{ source_path or '' }}" />
            {% endif %}

            <label class="req-label" for="date-input">Datum: <span class="req" aria-hidden="true">*</span></label>
            {{ date_field('date', format_date(data.date), 'npr. 01.03.2025', 'date-input', required=true) }}

            <label>Vrijeme:</label>
            <input type="text"
                   name="time"
                   value="{{ data.time or '' }}"
                   placeholder="HH:MM[:SS]" />

            <label class="req-label" for="total-input">Ukupno (€): <span class="req" aria-hidden="true">*</span></label>
            <input type="text"
                   id="total-input"
                   name="total"
                   inputmode="decimal"
                   required
                   value="{{ ('%.2f'|format(data.total)).replace('.', ',') if data.total is not none else '' }}" />

            <label class="label-checkbox" style="margin-top:0.6rem;">
              <input type="checkbox" name="warranty" {% if data.warranty %}checked{% endif %} />
              Jamstvo
            </label>

            <h3 style="margin-top:1rem;">Stavke <span class="req" aria-hidden="true">*</span></h3>
            <table id="items-table">
              <thead>
                <tr>
                  <th>Opis <span class="req" aria-hidden="true">*</span></th>
                  <th>Kategorija <span class="req" aria-hidden="true">*</span></th>
                  <th>Količina</th>
                  <th>Jed. cijena</th>
                  <th>Ukupna cijena <span class="req" aria-hidden="true">*</span></th>
                  <th></th>
                </tr>
              </thead>
              <tbody id="items-body">
                {% for item in items %}
                <tr>
                  <td class="c-desc">
                    <input type="text"
                           name="item-description"
                           value="{{ item.description }}"
                           placeholder="Opis *"
                           aria-label="Opis stavke"
                           required />
                  </td>
                  <td class="c-cat">
                    <span class="cat-select">
                    <span class="cat-select-icon cat-tip" tabindex="0"
                          data-tip="{{ category_descriptions.get(item.category, '') }}">{{ category_icon(item.category) }}</span>
                    <select name="item-category" title="{{ category_descriptions.get(item.category, '') }}"
                            aria-label="Kategorija stavke" required>
                      <option value="" {% if item.category not in category_names %}selected{% endif %}>— kategorija * —</option>
                      {% for option in category_names %}
                        <option value="{{ option }}" title="{{ category_descriptions[option] }}" {% if item.category == option %}selected{% endif %}>
                          {{ option }}
                        </option>
                      {% endfor %}
                    </select>
                    </span>
                  </td>
                  <td class="c-qty" data-label="Količina">
                    <input type="text"
                           name="item-quantity"
                           inputmode="decimal"
                           value="{{ ('%.4f'|format(item.quantity)).replace('.', ',') if item.quantity is not none else '' }}" />
                  </td>
                  <td class="c-unit" data-label="Jed. cijena">
                    <input type="text"
                           name="item-unit-price"
                           inputmode="decimal"
                           value="{{ ('%.2f'|format(item.unit_price)).replace('.', ',') if item.unit_price is not none else '' }}" />
                  </td>
                  <td class="c-total" data-label="Ukupno *">
                    <input type="text"
                           name="item-total-price"
                           inputmode="decimal"
                           aria-label="Ukupna cijena stavke"
                           required
                           value="{{ ('%.2f'|format(item.total_price)).replace('.', ',') if item.total_price is not none else '' }}" />
                  </td>
                  <td class="c-del">
                    <button type="button" class="button button-secondary" onclick="removeRow(this)">Obriši</button>
                  </td>
                </tr>
                {% endfor %}
              </tbody>
            </table>

            <template id="item-row-template">
              <tr>
              <td class="c-desc"><input type="text" name="item-description" placeholder="Opis *" aria-label="Opis stavke" required /></td>
              <td class="c-cat">
                <span class="cat-select">
                <span class="cat-select-icon cat-tip" tabindex="0" data-tip=""></span>
                <select name="item-category" aria-label="Kategorija stavke" required>
                  <option value="" selected>— kategorija * —</option>
                  {% for option in category_names %}
                    <option value="{{ option }}" title="{{ category_descriptions[option] }}">{{ option }}</option>
                  {% endfor %}
                </select>
                </span>
              </td>
              <td class="c-qty" data-label="Količina"><input type="text" name="item-quantity" inputmode="decimal" /></td>
              <td class="c-unit" data-label="Jed. cijena"><input type="text" name="item-unit-price" inputmode="decimal" /></td>
              <td class="c-total" data-label="Ukupno *"><input type="text" name="item-total-price" inputmode="decimal" aria-label="Ukupna cijena stavke" required /></td>
              <td class="c-del"><button type="button" class="button button-secondary" onclick="removeRow(this)">Obriši</button></td>
              </tr>
            </template>

            <div id="items-sum-wrapper">
              <span class="sum-badge" id="sum-badge" aria-live="polite"></span>
            </div>
            <div class="alert alert-error" id="items-error" role="alert" hidden>Račun mora imati barem jednu stavku.</div>
            <div class="alert alert-warning" id="sum-warning" role="alert" {% if not mismatch_warning %}hidden{% endif %}>
              <span>Zbroj stavki se ne slaže s iznosom Ukupno:</span>
              <span id="sum-warning-text">{{ mismatch_warning or '' }}</span>
              <span class="small-text">Provjeri stavke i ukupni iznos ili spremi račun.</span>
              <div class="sum-warning-actions">
                <button class="button button-primary" type="submit" name="accept_mismatch" value="1" id="accept-mismatch">Spremi svejedno</button>
                <button class="button button-secondary" type="button" id="fix-mismatch">Ispravi</button>
              </div>
            </div>
            <p class="small-text form-footnote"><span class="req">*</span> Obavezno polje.</p>

            <div class="actions">
              <button class="button button-secondary" type="button" id="add-item">Dodaj stavku</button>
              <button class="button button-primary" type="submit">{{ 'Spremi račun' if is_new else 'Spremi promjene' }}</button>
              {% if is_new %}
                <button class="button button-secondary" type="submit"
                        formaction="{{ url_for('discard_new_receipt') }}"
                        formnovalidate
                        onclick="return confirm('Odbaci ovaj račun? Neće biti spremljen, a slika će biti trajno obrisana.');">
                  Odbaci ovaj račun
                </button>
              {% endif %}
              <a class="button button-secondary js-back" href="{{ url_for('index') }}">Natrag</a>
            </div>
          </form>
          {% if receipt and receipt.id and not is_new %}
            <form method="post" action="{{ url_for('delete_receipt', receipt_id=receipt.id) }}"
                  onsubmit="return confirm('Trajno obrisati ovaj račun i njegovu sliku? Ova radnja se ne može poništiti.');"
                  style="margin-top:0.6rem;">
              <button class="button button-secondary" type="submit">Obriši račun</button>
            </form>
          {% endif %}
        </div>
      </div>

      <script>
        // Parsiranje hrvatskog formata brojeva (npr. "1.234,56")
        function parseEuro(value) {
          if (!value) return NaN;
          let v = String(value).trim();

          // Ukloni razmake
          v = v.replace(/\\s+/g, '');

          // Zamijeni decimalni zarez točkom
          v = v.replace(',', '.');

          // Zadrži samo znamenke, minus i točku
          v = v.replace(/[^0-9\\.\\-]/g, '');

          const num = parseFloat(v);
          return isNaN(num) ? NaN : num;
        }

        function formatEuro(value) {
          if (!isFinite(value)) return '0,00';
          return value.toFixed(2).replace('.', ',');
        }

        // Zbroj stavki i Ukupno; mismatch = razlika veća od TOTAL_TOLERANCE.
        function currentSums() {
          let sum = 0;
          document.querySelectorAll('input[name="item-total-price"]').forEach(function (input) {
            const val = parseEuro(input.value);
            if (isFinite(val)) {
              sum += val;
            }
          });
          const totalInput = document.querySelector('input[name="total"]');
          const total = totalInput ? parseEuro(totalInput.value) : NaN;
          const mismatch = isFinite(total) && Math.abs(sum - total) > {{ total_tolerance }};
          return { sum: sum, total: total, mismatch: mismatch };
        }

        function recalcItemsSum() {
          const sums = currentSums();
          const sum = sums.sum;
          const total = sums.total;

          // Značka "zbroj stavki vs. ukupno" ispod stavki (#items-sum-wrapper)
          const badge = document.getElementById('sum-badge');
          if (badge) {
            badge.classList.remove('is-ok', 'is-off');
            if (!isFinite(total)) {
              badge.textContent = 'Σ stavke ' + formatEuro(sum);
            } else if (Math.abs(sum - total) <= {{ total_tolerance }}) {
              badge.textContent = 'Σ ' + formatEuro(sum) + ' = ukupno ✓';
              badge.classList.add('is-ok');
            } else {
              badge.textContent = 'Σ ' + formatEuro(sum) + ' ≠ ukupno ' + formatEuro(total);
              badge.classList.add('is-off');
            }
          }
        }

        function removeRow(button) {
          const row = button.closest('tr');
          if (row && row.parentNode) {
            row.parentNode.removeChild(row);
            recalcItemsSum();
          }
        }

        document.getElementById('add-item').addEventListener('click', function () {
          const tbody = document.getElementById('items-body');
          // Redak se klonira iz <template id="item-row-template"> (HTML koji Jinja
          // escapira), ne gradi iz JS stringa: nazivi kategorija su podaci korisnika.
          const row = document.getElementById('item-row-template').content.firstElementChild.cloneNode(true);
          tbody.appendChild(row);
          const firstInput = row.querySelector('input[name="item-description"]');
          if (firstInput) firstInput.focus();
        });

        document.addEventListener('input', function (event) {
          const target = event.target;
          if (!target) return;

          if (target.name === 'item-total-price' || target.name === 'total') {
            recalcItemsSum();
          }
        });

        document.addEventListener('DOMContentLoaded', recalcItemsSum);

        // Barem jedna stavka (ostala obavezna polja provjerava preglednik preko "required").
        document.addEventListener('submit', function (event) {
          const form = event.target;
          if (!form.querySelector('#items-body')) return;
          if (event.submitter && event.submitter.formNoValidate) return;
          const errorBox = document.getElementById('items-error');
          const hasItems = form.querySelectorAll('#items-body tr').length > 0;
          errorBox.hidden = hasItems;
          if (!hasItems) {
            event.preventDefault();
            errorBox.scrollIntoView({ block: 'center' });
            return;
          }
          // Zbroj stavki ≠ Ukupno: upozori i ponudi "Spremi svejedno" (taj gumb šalje
          // accept_mismatch=1, pa ga ova provjera propušta; poslužitelj provjerava isto).
          if (event.submitter && event.submitter.id === 'accept-mismatch') return;
          const sums = currentSums();
          if (sums.mismatch) {
            event.preventDefault();
            showSumWarning(sums);
          }
        });

        const sumWarning = document.getElementById('sum-warning');

        function showSumWarning(sums) {
          document.getElementById('sum-warning-text').textContent =
            'Σ ' + formatEuro(sums.sum) + ' ≠ ukupno ' + formatEuro(sums.total);
          sumWarning.hidden = false;
          sumWarning.scrollIntoView({ block: 'center' });
          document.getElementById('accept-mismatch').focus({ preventScroll: true });
        }

        // Upozorenje vrijedi za iznose iz trenutka spremanja: promjena iznosa ga skriva.
        document.addEventListener('input', function (event) {
          const name = event.target && event.target.name;
          if (name === 'item-total-price' || name === 'total') sumWarning.hidden = true;
        });

        document.getElementById('fix-mismatch').addEventListener('click', function () {
          sumWarning.hidden = true;
          document.getElementById('total-input').focus();
        });

        document.getElementById('add-item').addEventListener('click', function () {
          document.getElementById('items-error').hidden = true;
        });

        // Ikona i tooltip opisa lijevo od padajućeg izbornika prate odabranu kategoriju
        const CATEGORY_ICON_SVG = {{ category_icon_map|tojson }};
        const CATEGORY_DESCRIPTIONS = {{ category_descriptions|tojson }};

        function syncCategoryIcon(select) {
          const description = CATEGORY_DESCRIPTIONS[select.value] || '';
          const holder = select.parentElement.querySelector('.cat-select-icon');
          if (holder) {
            holder.innerHTML = CATEGORY_ICON_SVG[select.value] || '';
            holder.setAttribute('data-tip', description);
          }
          select.title = description;
        }

        document.addEventListener('change', function (event) {
          if (event.target && event.target.name === 'item-category') {
            syncCategoryIcon(event.target);
          }
        });

        document.addEventListener('DOMContentLoaded', function () {
          document.querySelectorAll('select[name="item-category"]').forEach(syncCategoryIcon);
        });

      </script>
    </div>
"""
    + DATE_PICKER_JS
    + """
  </body>
</html>
"""
)

CATEGORY_ITEMS_TEMPLATE = (
    """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Pregled kategorije {{ category }} - {{ month_name }} {{ year }}</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
    <style>"""
    + BASE_STYLE
    + """
    </style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
        <div class="topbar-subtitle">Kategorija &middot; mjesečni pregled</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="button button-onbar" href="{{ back_url }}">Natrag</a>
      </div>
    </div>

    <div class="page">
      <h2>{{ category_icon(category) }}Pregled kategorije "{{ category }}" za {{ month_name }} {{ year }}</h2>
      <p class="small-text">
        Ukupno: <strong>{{ ("%.2f"|format(total_amount)).replace(".", ",") }} €</strong>
      </p>

      {% if items %}
        <ul class="mobile-list only-mobile">
          {% for item in items %}
            <li>
              <a class="mobile-card" href="{{ url_for('receipt_detail', receipt_id=item.receipt_id) }}">
                <div class="mobile-card-row">
                  <span class="mobile-card-title">{{ item.description }}</span>
                  <span class="mobile-card-amount">{% if item.total_price is not none %}{{ ('%.2f'|format(item.total_price)).replace('.', ',') }}{% endif %}</span>
                </div>
                <div class="mobile-card-meta">
                  {{ format_date(item.raw_date) or "bez datuma" }}{% if item.time %} &middot; {{ item.time }}{% endif %} &middot; račun #{{ item.receipt_id }}
                  {% if item.quantity is not none and item.unit_price is not none %}
                    &middot; {{ ('%g'|format(item.quantity)).replace('.', ',') }} &times; {{ ('%.2f'|format(item.unit_price)).replace('.', ',') }}
                  {% endif %}
                </div>
              </a>
            </li>
          {% endfor %}
        </ul>
        <table class="only-desktop">
          <thead>
            <tr>
              <th>ID računa</th>
              <th>Datum</th>
              <th>Vrijeme</th>
              <th>Opis</th>
              <th class="amount-cell">Količina</th>
              <th class="amount-cell">Jed. cijena (€)</th>
              <th class="amount-cell">Ukupno (€)</th>
              <th>Akcija</th>
            </tr>
          </thead>
          <tbody>
            {% for item in items %}
              <tr>
                <td data-label="Račun">#{{ item.receipt_id }}</td>
                <td data-label="Datum">{{ format_date(item.raw_date) or "—" }}</td>
                <td data-label="Vrijeme">{{ item.time or "—" }}</td>
                <td data-label="Opis">{{ item.description }}</td>
                <td class="amount-cell" data-label="Količina">{% if item.quantity is not none %}{{ ('%.4f'|format(item.quantity)).replace('.', ',') }}{% endif %}</td>
                <td class="amount-cell" data-label="Jed. cijena">{% if item.unit_price is not none %}{{ ('%.2f'|format(item.unit_price)).replace('.', ',') }}{% endif %}</td>
                <td class="amount-cell" data-label="Ukupno">{% if item.total_price is not none %}{{ ('%.2f'|format(item.total_price)).replace('.', ',') }}{% endif %}</td>
                <td>
                  <a class="button button-secondary button-sm"
                     href="{{ url_for('receipt_detail', receipt_id=item.receipt_id) }}">
                    Otvori račun
                  </a>
                </td>
              </tr>
            {% endfor %}
          </tbody>
        </table>
      {% else %}
        <p class="empty">
          Nema stavki za ovu kombinaciju godine, mjeseca i kategorije.
          Ili si stvarno štedljiv, ili filteri lažu.
        </p>
      {% endif %}
    </div>
  </body>
</html>
"""
)


# Postavke zajedničkog mjesta za uvoz ("Iz zajedničkog mjesta"): folder na disku ili
# OneDrive oblak (Microsoft Graph, device code prijava). Vidi /settings rute.
SETTINGS_TEMPLATE = (
    """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Postavke &mdash; Billing me softly</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
    <style>"""
    + BASE_STYLE
    + """
      .settings-card.is-active { border-left: 4px solid var(--stamp); }
      .access-url { margin: 0.4rem 0; font-family: var(--font-display); font-size: 1.15rem; font-weight: 700; overflow-wrap: anywhere; }
      .page .alert, .settings-card .small-text { overflow-wrap: anywhere; }
      button.button:disabled { opacity: 0.45; cursor: not-allowed; }
      .settings-card .active-pill { color: var(--stamp); border-color: var(--stamp); }
      .settings-card form { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: flex-end; margin-top: 0.6rem; }
      .settings-card form label { flex: 1 1 18rem; }
      .settings-card input[type="text"] { width: 100%; }
      .settings-step { margin-top: 1rem; padding-top: 0.8rem; border-top: 1px dashed var(--border); }
      .settings-step h3 { margin: 0 0 0.3rem; font-size: 0.9rem; }
      .status-ok { color: var(--success); }
      .status-bad { color: var(--stamp-dark); }
      .device-code {
        display: inline-block;
        margin: 0.5rem 0;
        padding: 0.5rem 0.9rem;
        border: 2px dashed var(--stamp);
        font-family: var(--font-display);
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        user-select: all;
      }
      .folder-list { list-style: none; margin: 0.6rem 0; padding: 0; border: 1px solid var(--border); border-radius: 4px; }
      .folder-list li + li { border-top: 1px solid var(--border); }
      .folder-list a { display: flex; justify-content: space-between; padding: 0.6rem 0.8rem; color: inherit; text-decoration: none; }
      .folder-list a:hover, .folder-list a:active { background: var(--ledger-stripe-hover); }
      details.howto { margin-top: 0.6rem; font-size: 0.85rem; }
      details.howto summary { cursor: pointer; color: var(--ink-soft); }
      details.howto ol { padding-left: 1.2rem; line-height: 1.5; }
    </style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
        <div class="topbar-subtitle">Postavke</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="button button-onbar" href="{{ url_for('index') }}">Natrag</a>
      </div>
    </div>

    <div class="page">
      {% if error_message %}<div class="alert alert-error">{{ error_message }}</div>{% endif %}
      {% if notice_message %}<div class="alert alert-success">{{ notice_message }}</div>{% endif %}

      <h1>Pristup s drugih uređaja</h1>
      <div class="card settings-card">
        {% if access.local_only %}
          <p class="small-text" style="margin:0;">
            Aplikacija je dostupna samo na ovom računalu (server sluša na <code>127.0.0.1</code>).
            Za pristup s mobitela ili drugog računala pokreni je bez <code>--host 127.0.0.1</code>
            (i bez <code>BMS_HOST=127.0.0.1</code> u <code>.env</code>).
          </p>
        {% elif access.url %}
          <p class="small-text" style="margin-top:0;">Na mobitelu, tabletu ili drugom računalu u istoj mreži otvori:</p>
          <p class="access-url"><a href="{{ access.url }}">{{ access.url }}</a></p>
          <p class="small-text" style="margin-bottom:0;">
            Ako se adresa ne otvori, vatrozid ovog računala vjerojatno blokira port {{ access.port }}:
            dopusti Pythonu dolazne veze na privatnoj mreži (upute su u INSTALL.md, "Access from a phone").
          </p>
        {% else %}
          <p class="small-text" style="margin:0;">
            Ovo računalo trenutno nije spojeno na mrežu, pa je aplikacija dostupna samo ovdje.
          </p>
        {% endif %}
      </div>

      <h1>Kategorije troškova</h1>
      <div class="card settings-card">
        <div class="card-header">
          <h2>{{ category_names|length }} kategorija</h2>
        </div>
        <p class="small-text">
          {% for name in category_names %}{{ category_icon(name) }}{{ name }}{% if not loop.last %} &middot; {% endif %}{% endfor %}
        </p>
        <p class="small-text">
          Svaka stavka računa svrstava se u jednu od ovih kategorija prema njihovim opisima.
          Preimenovanje kategorije prepisuje i sve postojeće stavke; stavke obrisane kategorije prelaze u Ostalo.
        </p>
        <a class="button button-primary" href="{{ url_for('category_wizard') }}">Uredi kategorije</a>
      </div>

      <h1>Mjesto za izvoz izvještaja</h1>
      <p class="small-text">
        Gumb <strong>Izvoz</strong> na početnoj stranici i kraj svakog pregleda računa zapisuju
        izvještaj sa svim računima (jedna HTML datoteka za čitanje) u ovaj folder.
      </p>
      <div class="card settings-card {{ 'is-active' if export.enabled else '' }}">
        <div class="card-header">
          <h2>HTML izvještaj</h2>
          {% if export.enabled %}<span class="warranty-pill active-pill">Uključeno</span>{% else %}<span class="warranty-pill">Isključeno</span>{% endif %}
        </div>
        <p class="small-text">
          {{ path_help }} Folder mora postojati.
          {% if not export.saved and export.dir %}
            Trenutna putanja dolazi iz varijable <code>MOBILE_EXPORT_DIR</code> (.env); kad je spremiš ovdje, vrijedi ova.
          {% endif %}
        </p>
        <form method="post" action="{{ url_for('settings_save_export') }}">
          <label>Putanja do foldera
            <input type="text" name="export_dir" value="{{ export.dir }}"
                   placeholder="{{ path_example('Documents/Izvjestaji') }}" autocomplete="off" spellcheck="false" />
          </label>
          <label style="flex: 0 1 16rem;">Naziv izvještaja
            <input type="text" name="export_filename" value="{{ export.filename }}"
                   placeholder="Racuni.html" maxlength="100" autocomplete="off" spellcheck="false" />
          </label>
          <button class="button button-primary" type="submit" name="action" value="save">Spremi i izvezi sada</button>
          {% if export.enabled %}
            <button class="button button-secondary" type="submit" name="action" value="disable">Isključi izvoz</button>
          {% endif %}
        </form>
        {% if export_file %}
          <p class="small-text {{ 'status-ok' if export_dir_ok else 'status-bad' }}" style="margin-bottom:0;">
            {{ export_file }} &mdash; {{ 'folder je dostupan' if export_dir_ok else 'folder nije dostupan' }}
          </p>
          <p class="small-text" style="margin-top:0.2rem; margin-bottom:0;">
            Zadnji izvoz: {% if export_last %}{{ export_last.time }}, {{ export_last.kb }} KB{% else %}datoteka još ne postoji{% endif %}
          </p>
        {% endif %}
      </div>

      <h1 id="uvoz" style="margin-top: 2rem;">Zajedničko mjesto za uvoz</h1>
      <p class="small-text">
        Odakle gumb <strong>Učitaj slike računa iz zajedničkog mjesta</strong> uzima slike.
        Uvezena slika se nakon spremanja ili odbacivanja računa briše s izvora.
      </p>

      <div class="alert alert-info">
        Trenutno:
        {% if network.mode == 'onedrive' %}
          <strong>OneDrive oblak</strong> &mdash; {{ network.onedrive.folder_path or 'mapa nije odabrana' }}
        {% else %}
          <strong>folder na disku</strong> &mdash; {{ local_path or 'nije postavljen' }}
        {% endif %}
      </div>

      {# --- A: folder na disku --- #}
      <div class="card settings-card {{ 'is-active' if network.mode == 'local' else '' }}">
        <div class="card-header">
          <h2>Folder na disku</h2>
          {% if network.mode == 'local' %}<span class="warranty-pill active-pill">Aktivno</span>{% endif %}
        </div>
        <p class="small-text">
          {{ path_help }}
          Može biti i lokalno sinkronizirana OneDrive mapa.
        </p>
        <form method="post" action="{{ url_for('settings_save_local') }}">
          <label>Putanja do foldera
            <input type="text" name="local_path" value="{{ network.local_path }}"
                   placeholder="{{ path_example('Documents/Racuni') }}" autocomplete="off" />
          </label>
          <button class="button button-primary" type="submit">Spremi i koristi folder</button>
        </form>
        {% if local_path %}
          <p class="small-text {{ 'status-ok' if local_ok else 'status-bad' }}" style="margin-bottom:0;">
            {{ local_path }} &mdash; {{ 'folder je dostupan' if local_ok else 'folder nije dostupan' }}
          </p>
        {% endif %}
      </div>

      {# --- B: OneDrive oblak --- #}
      <div class="card settings-card {{ 'is-active' if network.mode == 'onedrive' else '' }}">
        <div class="card-header">
          <h2>OneDrive oblak</h2>
          {% if network.mode == 'onedrive' %}<span class="warranty-pill active-pill">Aktivno</span>{% endif %}
        </div>
        <p class="small-text">
          Slike se preuzimaju izravno iz OneDrive oblaka (Microsoft Graph), bez OneDrive
          klijenta na računalu.
        </p>

        <div class="settings-step">
          <h3>1. Aplikacija (Azure registracija)</h3>
          <form method="post" action="{{ url_for('settings_save_onedrive_client') }}">
            <label>Client ID (Application ID)
              <input type="text" name="client_id" value="{{ network.onedrive.client_id }}"
                     placeholder="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" autocomplete="off" spellcheck="false" />
            </label>
            <label style="flex: 0 1 14rem;">Vrsta računa
              <select name="tenant">
                {% for key, label in tenants.items() %}
                  <option value="{{ key }}" {% if network.onedrive.tenant == key %}selected{% endif %}>{{ label }}</option>
                {% endfor %}
              </select>
            </label>
            <button class="button button-secondary" type="submit">Spremi</button>
          </form>
          <details class="howto">
            <summary>Kako dobiti Client ID?</summary>
            <ol>
              <li>Otvori <a href="https://entra.microsoft.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade" target="_blank" rel="noopener">Microsoft Entra &rarr; App registrations</a> i odaberi <em>New registration</em>.</li>
              <li>Ime npr. <em>Billing me softly</em>; <em>Supported account types</em>: za osobni OneDrive odaberi opciju koja uključuje <em>personal Microsoft accounts</em>. Redirect URI ostavi prazan.</li>
              <li>U <em>Authentication</em> uključi <em>Allow public client flows</em> = <strong>Yes</strong> i spremi.</li>
              <li>U <em>API permissions</em> dodaj <em>Microsoft Graph &rarr; Delegated</em>: <code>Files.ReadWrite</code> i <code>offline_access</code>.</li>
              <li>Kopiraj <em>Application (client) ID</em> s pregleda aplikacije ovdje.</li>
            </ol>
          </details>
        </div>

        <div class="settings-step">
          <h3>2. Prijava</h3>
          {% if connected %}
            <p class="small-text status-ok">Povezano{% if account %} kao <strong>{{ account }}</strong>{% endif %}.</p>
            <form method="post" action="{{ url_for('settings_onedrive_disconnect') }}">
              <button class="button button-secondary" type="submit"
                      onclick="return confirm('Odspojiti OneDrive? Spremljena prijava bit će obrisana.');">Odspoji</button>
            </form>
          {% elif flow %}
            <p>Otvori <a href="{{ flow.verification_uri }}" target="_blank" rel="noopener"><strong>{{ flow.verification_uri }}</strong></a>
               (na bilo kojem uređaju), upiši kod i prijavi se Microsoft računom:</p>
            <div class="device-code">{{ flow.user_code }}</div>
            <p class="small-text" id="flow-status">Čekam prijavu&hellip;</p>
            <script>
              (function () {
                var statusEl = document.getElementById('flow-status');
                function poll() {
                  fetch('{{ url_for('settings_onedrive_poll') }}', { method: 'POST' })
                    .then(function (r) { return r.json(); })
                    .then(function (data) {
                      if (data.status === 'pending') { setTimeout(poll, {{ (flow.interval or 5) * 1000 }}); return; }
                      if (data.status === 'ok') {
                        window.location.href = '{{ url_for('settings_page', notice='OneDrive je povezan. Odaberi mapu.', browse='') }}';
                        return;
                      }
                      statusEl.textContent = data.message || 'Prijava nije uspjela.';
                      statusEl.className = 'small-text status-bad';
                    })
                    .catch(function () { setTimeout(poll, {{ (flow.interval or 5) * 1000 }}); });
                }
                setTimeout(poll, {{ (flow.interval or 5) * 1000 }});
              })();
            </script>
          {% else %}
            <form method="post" action="{{ url_for('settings_onedrive_connect') }}">
              <button class="button button-primary" type="submit" {% if not network.onedrive.client_id %}disabled{% endif %}>Poveži OneDrive</button>
            </form>
            {% if not network.onedrive.client_id %}<p class="small-text">Prvo spremi Client ID (korak 1).</p>{% endif %}
          {% endif %}
        </div>

        {% if connected %}
        <div class="settings-step">
          <h3>3. Mapa s računima</h3>
          <p class="small-text">Odabrano: <strong>{{ network.onedrive.folder_path or 'ništa' }}</strong></p>
          {% if browser_error %}
            <div class="alert alert-error">{{ browser_error }}</div>
          {% elif browser %}
            <p class="small-text">Pregled: <strong>{{ browser.path }}</strong></p>
            <ul class="folder-list">
              {% if browser.parent_id is not none %}
                <li><a href="{{ url_for('settings_page', browse=browser.parent_id) }}"><span>&uarr; Natrag gore</span></a></li>
              {% endif %}
              {% for folder in browser.folders %}
                <li><a href="{{ url_for('settings_page', browse=folder.id) }}"><span>&#128193; {{ folder.name }}</span><span class="small-text">{{ folder.count }}</span></a></li>
              {% else %}
                <li><span class="small-text" style="display:block; padding:0.6rem 0.8rem;">Nema podmapa.</span></li>
              {% endfor %}
            </ul>
            <form method="post" action="{{ url_for('settings_onedrive_folder') }}">
              <input type="hidden" name="folder_id" value="{{ browser.id }}" />
              <button class="button button-primary" type="submit">Koristi mapu {{ browser.path }}</button>
            </form>
          {% else %}
            <a class="button button-secondary" href="{{ url_for('settings_page', browse=network.onedrive.folder_id) }}">Odaberi mapu</a>
          {% endif %}
        </div>
        {% endif %}
      </div>
    </div>
  </body>
</html>
"""
)


CATEGORY_WIZARD_TEMPLATE = (
    """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Kategorije &mdash; Billing me softly</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
    <style>"""
    + BASE_STYLE
    + """
      .cw-steps { display: flex; gap: 0.4rem; flex-wrap: wrap; margin: 1rem 0 0; padding: 0; list-style: none; }
      .cw-steps li {
        font-family: var(--font-body); font-size: 0.82rem; font-weight: 500;
        color: var(--ink-soft); padding: 0.3rem 0.75rem; border: 1px solid var(--border); border-radius: 999px; background: var(--paper-card);
      }
      .cw-steps li.is-current { color: var(--stamp); border-color: var(--stamp); }
      .cw-step[hidden] { display: none; }
      .cw-presets { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 0.8rem; margin-top: 1rem; }
      .cw-preset { flex-direction: row; gap: 0.6rem; align-items: flex-start; cursor: pointer; margin: 0; }
      .cw-preset.card { margin-top: 0; }
      .cw-preset:has(input:checked) { border-left: 4px solid var(--stamp); }
      .cw-preset strong { display: block; margin-bottom: 0.2rem; }
      .cw-preset .cw-preset-icons { margin-top: 0.4rem; color: var(--ink-soft); line-height: 1.6; }
      .cw-list { list-style: none; margin: 1rem 0 0; padding: 0; }
      .cw-row { border: 1px solid var(--border); border-radius: 4px; background: var(--paper-card); padding: 0.7rem 0.8rem; }
      .cw-row + .cw-row { margin-top: 0.6rem; }
      .cw-row.is-fallback { border-style: dashed; }
      .cw-row-main { display: flex; gap: 0.4rem; align-items: center; }
      .cw-row-main .cw-name { flex: 1 1 auto; min-width: 0; font-weight: 600; }
      .cw-row textarea {
        display: block; width: 100%; box-sizing: border-box; margin-top: 0.5rem; resize: vertical;
        border: 1px solid var(--border); border-radius: 2px; padding: 0.42rem 0.55rem;
        font: inherit; font-size: 0.85rem; background: var(--paper-card); color: var(--ink);
      }
      .cw-tool {
        min-width: 2.2rem; height: 2.2rem; padding: 0; border: 1px solid var(--border); border-radius: 2px;
        background: transparent; color: var(--ink); cursor: pointer; font-size: 1rem; line-height: 1;
        display: inline-flex; align-items: center; justify-content: center;
      }
      .cw-tool:hover:not(:disabled) { background: var(--ledger-stripe-hover); }
      .cw-tool:disabled { opacity: 0.35; cursor: default; }
      .cw-tool .cat-icon { margin: 0; width: 1.15rem; height: 1.15rem; }
      .cw-icons { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.5rem; }
      .cw-icons[hidden] { display: none; }
      .cw-icons .cw-tool[aria-pressed="true"] { border-color: var(--stamp); color: var(--stamp); }
      .cw-meta { margin: 0.35rem 0 0; }
      .cw-nav { display: flex; gap: 0.6rem; justify-content: space-between; flex-wrap: wrap; margin-top: 1.2rem; }
      .cw-review { list-style: none; padding: 0; margin: 0.6rem 0 0; }
      .cw-review li { padding: 0.35rem 0; border-bottom: 1px dashed var(--border); }
      .cw-review li .small-text { display: block; }
      @media (max-width: 600px) {
        .cw-row textarea, .cw-row-main .cw-name { font-size: 16px; }
        .cw-tool { min-width: 44px; height: 44px; }
        .cw-nav .button { flex: 1 1 auto; text-align: center; }
      }
    </style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        {% if first_run %}
          <span class="topbar-title">Billing me softly</span>
          <div class="topbar-subtitle">Prvo pokretanje</div>
        {% else %}
          <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
          <div class="topbar-subtitle">Kategorije</div>
        {% endif %}
        </div>
      </div>
      {% if not first_run %}
      <div class="topbar-actions">
        <a class="button button-onbar" href="{{ url_for('settings_page') }}">Natrag</a>
      </div>
      {% endif %}
    </div>

    <div class="page">
      {% if error_message %}<div class="alert alert-error">{{ error_message }}</div>{% endif %}
      <ol class="cw-steps" id="cw-steps"></ol>

      {% if first_run %}
      <section class="cw-step" data-step="preset">
        <h1>Dobro došli! Postavimo kategorije troškova</h1>
        <p class="small-text">
          Svaka stavka s računa svrstat će se u jednu od tvojih kategorija, prema njihovim opisima.
          Odaberi polazište; u sljedećem koraku sve možeš preimenovati, dodati, obrisati i presložiti.
          Kategorije možeš kasnije mijenjati u Postavkama.
        </p>
        <div class="cw-presets" id="cw-presets"></div>
        <div class="cw-nav">
          <span></span>
          <button class="button button-primary" type="button" data-go="edit">Dalje</button>
        </div>
      </section>
      {% endif %}

      <section class="cw-step" data-step="edit" hidden>
        <h1>{{ 'Prilagodi kategorije' if first_run else 'Uredi kategorije' }}</h1>
        <p class="small-text">
          Naziv se prikazuje na računima i u izvještajima. Opis služi za razvrstavanje: što konkretnije napišeš
          što spada u kategoriju (i što ne), to točnije razvrstava. Redoslijed je redoslijed na početnoj stranici.
          <strong>Ostalo</strong> je uvijek zadnja kategorija i ne može se obrisati.
        </p>
        <ul class="cw-list" id="cw-list"></ul>
        <div class="cw-nav">
          <button class="button button-secondary" type="button" id="cw-add">+ Dodaj kategoriju</button>
        </div>
        <div class="alert alert-error" id="cw-edit-error" hidden></div>
        <div class="cw-nav">
          {% if first_run %}<button class="button button-secondary" type="button" data-go="preset">Natrag</button>{% else %}<span></span>{% endif %}
          <button class="button button-primary" type="button" data-go="review">Dalje</button>
        </div>
      </section>

      <section class="cw-step" data-step="review" hidden>
        <h1>Pregled</h1>
        <div class="card">
          <div class="card-header"><h2 id="cw-review-title"></h2></div>
          <ul class="cw-review" id="cw-review"></ul>
        </div>
        <div class="card" id="cw-changes-card" hidden>
          <div class="card-header"><h2>Promjene na postojećim računima</h2></div>
          <ul class="cw-review" id="cw-changes"></ul>
        </div>
        <form method="post" action="{{ url_for('category_wizard_save') }}" id="cw-form">
          <input type="hidden" name="categories_json" id="cw-json" />
          <div class="cw-nav">
            <button class="button button-secondary" type="button" data-go="edit">Natrag</button>
            <button class="button button-primary" type="submit">Spremi kategorije</button>
          </div>
        </form>
      </section>
    </div>

    <script type="application/json" id="cw-data">{{ wizard|tojson }}</script>
    {% raw %}
    <script>
    (function () {
      const W = JSON.parse(document.getElementById('cw-data').textContent);
      const FORBIDDEN = /[{}|"]/;
      const steps = W.firstRun ? ['preset', 'edit', 'review'] : ['edit', 'review'];
      const stepTitles = { preset: 'Polazište', edit: 'Uredi', review: 'Pregled' };
      let rows = [];
      let openIcons = -1;
      let presetKey = W.presets[0].key;

      const $ = (id) => document.getElementById(id);
      const clean = (text) => String(text || '').replace(/\\s+/g, ' ').trim();
      const iconSvg = (key) => W.icons[key] || W.icons[W.defaultIcon];
      const plural = (n) => n + (n % 10 === 1 && n % 100 !== 11 ? ' stavka' :
        (n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 10 || n % 100 >= 20) ? ' stavke' : ' stavki'));
      const isFallback = (row) => row.original === W.fallback || (!row.original && row.name === W.fallback);
      const copy = (list) => list.map((c) => Object.assign({}, c));

      function ensureFallbackLast() {
        let fallback = rows.find(isFallback);
        rows = rows.filter((row) => !isFallback(row));
        if (!fallback) {
          fallback = { name: W.fallback, description: 'Sve što ne pripada nijednoj drugoj kategoriji.',
                       icon: 'package', original: W.firstRun ? '' : W.fallback };
        }
        fallback.name = W.fallback;
        rows.push(fallback);
      }

      function showStep(name) {
        document.querySelectorAll('.cw-step').forEach((el) => { el.hidden = el.dataset.step !== name; });
        const list = $('cw-steps');
        list.innerHTML = '';
        steps.forEach((step, i) => {
          const li = document.createElement('li');
          li.textContent = (i + 1) + '. ' + stepTitles[step];
          if (step === name) li.className = 'is-current';
          list.appendChild(li);
        });
        window.scrollTo(0, 0);
      }

      // --- Korak 1: polazište ---
      function renderPresets() {
        const box = $('cw-presets');
        if (!box) return;
        W.presets.forEach((preset) => {
          const label = document.createElement('label');
          label.className = 'card cw-preset';
          const radio = document.createElement('input');
          radio.type = 'radio';
          radio.name = 'preset';
          radio.value = preset.key;
          radio.checked = preset.key === presetKey;
          radio.addEventListener('change', () => { presetKey = preset.key; });
          const body = document.createElement('div');
          const title = document.createElement('strong');
          title.textContent = preset.title;
          const text = document.createElement('span');
          text.className = 'small-text';
          text.textContent = preset.text;
          const icons = document.createElement('div');
          icons.className = 'cw-preset-icons small-text';
          icons.innerHTML = preset.categories.map((c) => iconSvg(c.icon)).join(' ');
          icons.title = preset.categories.map((c) => c.name).join(', ');
          body.append(title, text, icons);
          label.append(radio, body);
          box.appendChild(label);
        });
      }

      // --- Korak 2: uređivanje ---
      function tool(label, text, onClick, disabled) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'cw-tool';
        button.setAttribute('aria-label', label);
        button.title = label;
        if (text.startsWith('<svg')) button.innerHTML = text; else button.textContent = text;
        button.disabled = !!disabled;
        button.addEventListener('click', onClick);
        return button;
      }

      function move(index, delta) {
        const target = index + delta;
        if (target < 0 || target >= rows.length - 1) return;
        [rows[index], rows[target]] = [rows[target], rows[index]];
        openIcons = -1;
        renderList();
        const buttons = $('cw-list').children[target].querySelectorAll('.cw-tool');
        (buttons[delta < 0 ? 1 : 2] || buttons[0]).focus();
      }

      function renderList() {
        const list = $('cw-list');
        list.innerHTML = '';
        rows.forEach((row, index) => {
          const fallback = index === rows.length - 1;
          const li = document.createElement('li');
          li.className = 'cw-row' + (fallback ? ' is-fallback' : '');

          const main = document.createElement('div');
          main.className = 'cw-row-main';
          main.appendChild(tool('Promijeni ikonu', iconSvg(row.icon), () => {
            openIcons = openIcons === index ? -1 : index;
            renderList();
          }));
          const name = document.createElement('input');
          name.type = 'text';
          name.className = 'cw-name';
          name.value = row.name;
          name.maxLength = W.nameMax;
          name.placeholder = 'Naziv kategorije';
          name.setAttribute('aria-label', 'Naziv kategorije');
          name.readOnly = fallback;
          name.addEventListener('input', () => { row.name = name.value; renderMeta(li, row); });
          main.appendChild(name);
          if (!fallback) {
            main.appendChild(tool('Pomakni gore', '\\u2191', () => move(index, -1), index === 0));
            main.appendChild(tool('Pomakni dolje', '\\u2193', () => move(index, 1), index >= rows.length - 2));
            main.appendChild(tool('Obriši', '\\u2715', () => {
              rows.splice(index, 1);
              openIcons = -1;
              renderList();
            }));
          }
          li.appendChild(main);

          const icons = document.createElement('div');
          icons.className = 'cw-icons';
          icons.hidden = openIcons !== index;
          if (!icons.hidden) {
            Object.keys(W.icons).forEach((key) => {
              const button = tool('Ikona ' + key, W.icons[key], () => {
                row.icon = key;
                openIcons = -1;
                renderList();
              });
              button.setAttribute('aria-pressed', String(key === row.icon));
              icons.appendChild(button);
            });
          }
          li.appendChild(icons);

          const description = document.createElement('textarea');
          description.rows = 2;
          description.maxLength = W.descriptionMax;
          description.value = row.description;
          description.placeholder = 'Što spada u ovu kategoriju? Npr. trgovine, vrste proizvoda, usluge.';
          description.setAttribute('aria-label', 'Opis kategorije ' + row.name);
          description.addEventListener('input', () => { row.description = description.value; });
          li.appendChild(description);

          const meta = document.createElement('p');
          meta.className = 'cw-meta small-text';
          li.appendChild(meta);
          renderMeta(li, row);
          list.appendChild(li);
        });
        $('cw-add').disabled = rows.length >= W.countMax;
      }

      function renderMeta(li, row) {
        const meta = li.querySelector('.cw-meta');
        const parts = [];
        const count = row.original ? (W.counts[row.original] || 0) : 0;
        if (count) parts.push(plural(count));
        if (row.original && clean(row.name) !== row.original) parts.push('bilo: ' + row.original);
        meta.textContent = parts.join(' \\u00b7 ');
        meta.hidden = !parts.length;
      }

      function validate() {
        const seen = new Set();
        for (const row of rows) {
          const name = clean(row.name);
          if (!name) return 'Svaka kategorija mora imati naziv.';
          if (FORBIDDEN.test(name)) return 'Naziv "' + name + '" ne smije sadržavati znakove { } | ".';
          if (/[{}]/.test(row.description)) return 'Opis kategorije "' + name + '" ne smije sadržavati { }.';
          const key = name.toLocaleLowerCase('hr');
          if (seen.has(key)) return 'Kategorija "' + name + '" se ponavlja.';
          seen.add(key);
        }
        if (rows.length < 2) return 'Dodaj barem jednu kategoriju osim ' + W.fallback + '.';
        return '';
      }

      // --- Korak 3: pregled ---
      function payload() {
        return rows.map((row) => ({
          name: clean(row.name), description: clean(row.description), icon: row.icon, original: row.original,
        }));
      }

      function renderReview() {
        const data = payload();
        $('cw-review-title').textContent = data.length + ' kategorija';
        const list = $('cw-review');
        list.innerHTML = '';
        data.forEach((row) => {
          const li = document.createElement('li');
          li.innerHTML = iconSvg(row.icon);
          li.append(row.name);
          const description = document.createElement('span');
          description.className = 'small-text';
          description.textContent = row.description || '(bez opisa \\u2014 razvrstava se samo po nazivu)';
          li.appendChild(description);
          list.appendChild(li);
        });

        const changes = [];
        const names = new Set(data.map((row) => row.name));
        const kept = new Set(data.map((row) => row.original || (W.firstRun ? '' : row.name)).filter(Boolean));
        data.forEach((row) => {
          if (row.original && row.original !== row.name) {
            changes.push('Preimenovano: ' + row.original + ' \\u2192 ' + row.name +
              ' (' + plural(W.counts[row.original] || 0) + ')');
          }
        });
        if (!W.firstRun) {
          W.current.forEach((c) => {
            if (!kept.has(c.name) && !names.has(c.name)) {
              changes.push('Obrisano: ' + c.name + ' \\u2014 ' + plural(W.counts[c.name] || 0) + ' prelazi u ' + W.fallback);
            }
          });
        }
        const changeList = $('cw-changes');
        changeList.innerHTML = '';
        changes.forEach((text) => {
          const li = document.createElement('li');
          li.textContent = text;
          changeList.appendChild(li);
        });
        $('cw-changes-card').hidden = !changes.length;

        $('cw-json').value = JSON.stringify(data);
      }

      document.querySelectorAll('[data-go]').forEach((button) => {
        button.addEventListener('click', () => {
          const target = button.dataset.go;
          if (target === 'edit' && button.closest('[data-step="preset"]')) {
            rows = copy(W.presets.find((p) => p.key === presetKey).categories);
            ensureFallbackLast();
            openIcons = -1;
            renderList();
          }
          if (target === 'review') {
            const error = validate();
            $('cw-edit-error').textContent = error;
            $('cw-edit-error').hidden = !error;
            if (error) return;
            renderReview();
          }
          showStep(target);
        });
      });

      $('cw-add').addEventListener('click', () => {
        rows.splice(rows.length - 1, 0, { name: '', description: '', icon: W.defaultIcon, original: '' });
        openIcons = -1;
        renderList();
        const inputs = $('cw-list').querySelectorAll('.cw-name');
        inputs[inputs.length - 2].focus();
      });

      renderPresets();
      if (!W.firstRun) {
        rows = copy(W.current);
        ensureFallbackLast();
        renderList();
      }
      showStep(steps[0]);
    })();
    </script>
    {% endraw %}
  </body>
</html>
"""
)


BATCH_STATUS_TEMPLATE = (
    """
<!DOCTYPE html>
<html lang="hr">
  <head>
    <meta charset="utf-8" />
    <title>Obrada u tijeku &mdash; Billing me softly</title>"""
    + FONT_LINKS
    + ICON_LINKS
    + MOBILE_HEAD
    + """
    <style>"""
    + BASE_STYLE
    + """
      .status-queued { color: var(--ink-soft); }
      .status-processing { color: var(--stamp); }
      .status-done { color: var(--success); }
      .status-error { color: var(--stamp-dark); }

      .status-processing::before {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        margin-right: 0.35rem;
        border-radius: 50%;
        background: currentColor;
        animation: batch-pulse 1s ease-in-out infinite;
      }

      @keyframes batch-pulse {
        0%, 100% { opacity: 0.25; }
        50% { opacity: 1; }
      }

      @media (prefers-reduced-motion: reduce) {
        .status-processing::before { animation: none; }
      }
    </style>
  </head>
  <body>
    <div class="topbar">
      <div class="topbar-brand">
        <img class="topbar-logo" src="{{ url_for('app_icon') }}" alt="" width="46" height="46" />
        <div>
        <a class="topbar-title topbar-home" href="{{ url_for('index') }}" title="Početna">Billing me softly</a>
        <div class="topbar-subtitle">Obrada u tijeku</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="button button-onbar" href="{{ url_for('index') }}">Natrag</a>
      </div>
    </div>

    <div class="page">
      <h1>Obrada računa</h1>

      <div id="done-banner" class="alert alert-success" style="display:none;"></div>
      <div id="expired-banner" class="alert alert-error" style="display:none;">
        Obrada je istekla ili nije pronađena. <a class="cell-link" href="{{ url_for('index') }}">Natrag.</a>
      </div>

      {% if duplicates %}
        <div class="card" style="margin-bottom:1rem;">
          <div class="card-header">
            <h2>Preskočeno &mdash; već postoji ({{ duplicates | length }})</h2>
          </div>
          <p class="small-text">
            Ove slike su bajt-identične računu koji je već u bazi (isti sadržaj datoteke),
            pa nisu ponovno slane na OCR. Nisu spremljene ni na koji drugi način.
          </p>
          <table class="table-cards">
            <thead>
              <tr>
                <th>Datoteka</th>
                <th>Već spremljeno kao</th>
              </tr>
            </thead>
            <tbody>
              {% for dup in duplicates %}
              <tr>
                <td data-label="Datoteka">{{ dup.name }}</td>
                <td data-label="Već postoji">
                  <a class="cell-link" href="{{ url_for('receipt_detail', receipt_id=dup.receipt_id) }}">
                    Račun #{{ dup.receipt_id }}{% if dup.date %} &mdash; {{ format_date(dup.date) }}{% endif %}{% if dup.total is not none %} &mdash; {{ ('%.2f'|format(dup.total)).replace('.', ',') }} €{% endif %}
                  </a>
                </td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      {% endif %}

      {% if files %}
      <div class="card">
        <table class="table-cards">
          <thead>
            <tr>
              <th>Datoteka</th>
              <th>Status</th>
              <th>Napomena</th>
            </tr>
          </thead>
          <tbody>
            {% for file in files %}
            <tr data-idx="{{ file.idx }}">
              <td data-label="Datoteka" style="word-break: break-all;">{{ file.name }}</td>
              <td data-label="Status">
                <span class="warranty-pill status-{{ file.status }}" id="status-{{ file.idx }}">
                  {% if file.status == 'queued' %}Na čekanju
                  {%- elif file.status == 'processing' %}Obrada
                  {%- elif file.status == 'done' %}Gotovo
                  {%- elif file.status == 'error' %}Greška
                  {%- else %}{{ file.status }}{% endif %}
                </span>
              </td>
              <td class="small-text" id="error-{{ file.idx }}">{{ file.error or '' }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      {% endif %}

      <script>
        const batchId = {{ batch_id | tojson }};
        const labels = {queued: "Na čekanju", processing: "Obrada", done: "Gotovo", error: "Greška"};

        function applyStatus(file) {
          const statusEl = document.getElementById("status-" + file.idx);
          const errorEl = document.getElementById("error-" + file.idx);
          if (statusEl) {
            statusEl.className = "warranty-pill status-" + file.status;
            statusEl.textContent = labels[file.status] || file.status;
          }
          if (errorEl) {
            errorEl.textContent = file.error || "";
          }
        }

        function showExpiredNotice() {
          const el = document.getElementById("expired-banner");
          if (el) el.style.display = "block";
        }

        let redirecting = false;

        async function poll() {
          let res;
          try {
            res = await fetch("/batch/" + batchId + "/status.json");
          } catch (err) {
            return;
          }
          if (!res.ok) {
            clearInterval(timer);
            showExpiredNotice();
            return;
          }
          const data = await res.json();
          data.files.forEach(applyStatus);
          if (data.done && !redirecting) {
            redirecting = true;
            clearInterval(timer);
            const banner = document.getElementById("done-banner");
            if (data.files.length > 0) {
              banner.textContent = "Obrada završena — preusmjeravam na pregled...";
              banner.style.display = "block";
              setTimeout(function () {
                window.location.href = "/batch/" + batchId + "/review";
              }, 500);
            } else {
              // Sve slike su bile duplikati (preskočene prije OCR-a) — nema ništa
              // novo za review, ostani na ovoj stranici (vidi popis iznad).
              banner.textContent = "Obrada završena — nema ništa novo za pregled.";
              banner.style.display = "block";
            }
          }
        }

        const timer = setInterval(poll, 1200);
        poll();
      </script>
    </div>
  </body>
</html>
"""
)


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    """Datum iz oblika DD.MM.YYYY, YYYY-MM-DD ili DD.MM.YY; None ako nije prepoznat."""
    text = str(value or "").strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d.%m.%y"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _normalize_date_for_db(value: Optional[str]) -> Optional[str]:
    """
    Pretvara razne tekstualne datume u standardni format 'YYYY-MM-DD'.
    Ako ne uspije parsirati, vraća None.
    """
    parsed = _parse_date(value)
    return parsed.strftime("%Y-%m-%d") if parsed else None


_DATE_CANDIDATE_RE = re.compile(r"(?<!\d)(\d{1,4})([./-])(\d{1,2})\2(\d{1,4})(?!\d)")


def _date_interpretations(text: str) -> set:
    """Sve kalendarski valjane, ne-buduće interpretacije jednog prepisanog datuma.

    Točke su uvijek DD.MM.YY(YY). S kosom crtom/crticom i dvoznamenkastim rubovima
    ("26/09/14") oblik je dvosmislen: DD/MM/YY ili YY/MM/DD, pa vraća oba.
    """
    m = _DATE_CANDIDATE_RE.search(str(text))
    if not m:
        return set()
    a, sep, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
    layouts = []  # (godina, mjesec, dan) kao stringovi
    if len(a) == 4:
        layouts.append((a, b, c))            # YYYY-MM-DD
    elif len(c) == 4:
        layouts.append((c, b, a))            # DD.MM.YYYY
    else:
        layouts.append((c, b, a))            # DD.MM.YY
        if sep != ".":
            layouts.append((a, b, c))        # YY/MM/DD
    now = datetime.now()
    found = set()
    for y, mo, d in layouts:
        year = int(y) + (2000 if len(y) <= 2 else 0)
        try:
            dt = datetime(year, int(mo), int(d))
        except ValueError:
            continue
        if dt <= now:
            found.add(dt.strftime("%Y-%m-%d"))
    return found


def _resolve_receipt_date(candidates, model_date: Optional[str]) -> Optional[str]:
    """Odaberi datum računa iz doslovno prepisanih datuma ("date_candidates").

    Svaki kandidat glasa za sve svoje valjane interpretacije; pobjeđuje datum s
    najviše glasova (računi često nose isti dan dvaput u različitim formatima,
    npr. "14.09.26" + "26/09/14" -> 2026-09-14). Kod izjednačenja prednost ima
    datum koji je model sam vratio, a zatim noviji. Bez upotrebljivih kandidata
    vraća normaliziran model_date.
    """
    fallback = _normalize_date_for_db(model_date)
    if not isinstance(candidates, (list, tuple)):
        return fallback
    votes: Dict[str, int] = {}
    for cand in candidates:
        for iso in _date_interpretations(cand):
            votes[iso] = votes.get(iso, 0) + 1
    if not votes:
        return fallback
    best = max(votes.values())
    tied = [d for d, v in votes.items() if v == best]
    if fallback in tied:
        return fallback
    return max(tied)


def _format_date_for_display(value: Optional[str]) -> str:
    """
    Formatira datum za prikaz kao 'dd.mm.yyyy', bez obzira je li spremljen kao
    'DD.MM.YYYY', 'YYYY-MM-DD' ili 'DD.MM.YY'.
    Ako ne uspije parsirati, vrati originalni tekst.
    """
    if not value:
        return ""
    parsed = _parse_date(value)
    return parsed.strftime("%d.%m.%Y") if parsed else str(value).strip()


def _validate_receipt_payload(payload: dict) -> Optional[str]:
    """Obavezna polja pri spremanju novog i izmjeni postojećeg računa: datum
    (ne u budućnosti), ukupno, barem jedna stavka, a svaka stavka s opisom,
    kategorijom i ukupnom cijenom. Vraća poruku sa svim problemima ili None."""
    problems: List[str] = []

    date_str = payload.get("date")
    if not date_str:
        problems.append("Datum je obavezno polje.")
    else:
        try:
            # U payloadu je već normaliziran oblik 'YYYY-MM-DD'
            dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            problems.append("Datum mora biti u formatu DD.MM.YYYY ili YYYY-MM-DD.")
        else:
            if dt > datetime.today().date():
                problems.append("Datum ne može biti veći od današnjeg.")

    if payload.get("total") is None:
        problems.append("Ukupno (€) je obavezno polje.")

    items = payload.get("items") or []
    if not items:
        problems.append("Račun mora imati barem jednu stavku.")
    for number, item in enumerate(items, start=1):
        missing = []
        if not (item.get("description") or "").strip():
            missing.append("opis")
        category = item.get("category")
        if not category:
            missing.append("kategorija")
        elif category not in CATEGORY_DESCRIPTIONS:
            problems.append(f"Stavka {number}: kategorija \"{category}\" ne postoji.")
        if item.get("total_price") is None:
            missing.append("ukupna cijena")
        if missing:
            problems.append(f"Stavka {number}: nedostaje {', '.join(missing)}.")

    return " ".join(problems) or None


def _format_amount(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def _sum_mismatch_message(payload: dict) -> Optional[str]:
    """"Σ 46,71 ≠ ukupno 46,19" kad se zbroj stavki i Ukupno razlikuju više od
    TOTAL_TOLERANCE; inače None. Isti tekst kao značka ispod stavki."""
    total = payload.get("total")
    if total is None:
        return None
    items_sum = float(sum(
        item.get("total_price") or 0.0 for item in payload.get("items") or []
    ))
    if abs(items_sum - total) <= TOTAL_TOLERANCE:
        return None
    return f"Σ {_format_amount(items_sum)} ≠ ukupno {_format_amount(total)}"


def _build_receipt_data_from_payload(
    llm_payload: dict, image_path: str, language: str, image_hash: Optional[str] = None
) -> ReceiptData:
    items: List[ReceiptItem] = []
    for raw in llm_payload.get("items", []):
        raw = raw or {}
        description = _clean_string(raw.get("description") or raw.get("name"))
        if not description:
            continue
        item = ReceiptItem(
            description=description,
            category=normalize_category(_clean_string(raw.get("category"))),
            quantity=_to_optional_float(raw.get("quantity")),
            unit_price=_to_optional_float(raw.get("unit_price")),
            total_price=_to_optional_float(raw.get("total_price")),
        )
        items.append(item)

    items_sum = float(
        sum(item.total_price for item in items if item.total_price is not None)
    )
    total_value = _to_optional_float(llm_payload.get("total"))
    raw_date_value = _clean_string(llm_payload.get("date"))
    date_value = _resolve_receipt_date(llm_payload.get("date_candidates"), raw_date_value)
    time_value = _clean_string(llm_payload.get("time"))

    return ReceiptData(
        image=os.path.abspath(image_path),
        language=language,
        items=items,
        items_sum=items_sum,
        total=total_value,
        date=date_value,
        time=time_value,
        image_hash=image_hash,
    )


# Samostalna HTML stranica za čitanje računa na mobitelu (vidi export_receipts_html).
# Radi bez servera i interneta: svi su podaci ugrađeni kao JSON, a retci se
# iscrtavaju tek kad se otvori mjesec. Sirovi string jer sadrži JS regexe; nije
# Jinja template, __DATA__ se zamjenjuje običnom zamjenom teksta.
MOBILE_EXPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="hr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>Računi</title>
<style>
:root {
  --paper: #F2F4EC; --card: #FFFFFF; --ink: #1C2620; --soft: #4B564A;
  --stamp: #B23A2E; --stripe: #E6EFDF; --border: #C9D2C2; --bar: #1C2620; --on-bar: #F2F4EC;
  --chip: #FFFFFF; --ok: #2F6B3A;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Roboto Mono", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #141A16; --card: #1E2621; --ink: #E7ECE3; --soft: #A3AEA1;
    --stamp: #E88476; --stripe: #243029; --border: #36423A; --bar: #0D120F; --on-bar: #E7ECE3;
    --chip: #1E2621; --ok: #7CC48A;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.4 var(--sans); }
button { font: inherit; color: inherit; background: none; border: 0; padding: 0; text-align: left; cursor: pointer; }
button:focus-visible, input:focus-visible { outline: 2px solid var(--stamp); outline-offset: 2px; }
.num { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }

header { position: sticky; top: 0; z-index: 5; background: var(--bar); color: var(--on-bar);
  padding: max(10px, env(safe-area-inset-top)) 16px 10px; }
.brand { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 8px; }
.brand b { font: 700 14px var(--mono); letter-spacing: .1em; text-transform: uppercase; }
.brand span { font-size: 12px; opacity: .75; white-space: nowrap; }
.search { position: relative; }
.search input { width: 100%; height: 44px; padding: 0 44px 0 12px; font-size: 16px; color: var(--ink);
  background: var(--card); border: 1px solid var(--border); border-radius: 8px; -webkit-appearance: none; appearance: none; }
.search input::-webkit-search-cancel-button { display: none; }
.clear { position: absolute; right: 0; top: 0; width: 44px; height: 44px; text-align: center; color: var(--soft); font-size: 20px; }

.controls { padding: 10px 0 2px; }
.chips { display: flex; gap: 8px; overflow-x: auto; padding: 0 16px 8px; scrollbar-width: none; }
.chips::-webkit-scrollbar { display: none; }
.chip { flex: none; min-height: 40px; padding: 0 14px; background: var(--chip); border: 1px solid var(--border);
  border-radius: 20px; font: 600 14px var(--mono); }
.chip[aria-pressed="true"] { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.toolbar { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 0 16px 8px; }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.seg button { min-height: 40px; padding: 0 14px; font-size: 14px; background: var(--chip); }
.seg button[aria-pressed="true"] { background: var(--ink); color: var(--paper); }
.sort { min-height: 40px; font-size: 14px; color: var(--soft); text-decoration: underline; text-underline-offset: 3px; }

.summary { margin: 0; padding: 4px 16px 10px; font-size: 14px; color: var(--soft); }
.summary strong { color: var(--ink); font-weight: 600; }
#controls[hidden] + .summary { padding-top: 12px; }
main { padding-bottom: calc(32px + env(safe-area-inset-bottom)); }

.month { border-top: 1px solid var(--border); background: var(--card); }
.month:last-child { border-bottom: 1px solid var(--border); }
.mrow { display: flex; width: 100%; min-height: 56px; align-items: center; gap: 10px; padding: 8px 16px; }
.mrow .t { flex: 1; min-width: 0; }
.mrow .t b { display: block; font-weight: 600; }
.mrow .t small { color: var(--soft); font-size: 13px; }
.mrow .num { font-weight: 600; }
.chev { flex: none; width: 16px; height: 16px; color: var(--soft); transition: transform .12s; }
[aria-expanded="true"] > .chev { transform: rotate(90deg); }
.mrow[aria-expanded="true"] { position: sticky; top: var(--head, 110px); z-index: 2; background: var(--stripe); }

.row { display: flex; width: 100%; min-height: 52px; align-items: center; gap: 10px; padding: 8px 16px;
  border-top: 1px solid var(--border); }
.row .t { flex: 1; min-width: 0; }
.row .t b { display: block; font-weight: 500; overflow-wrap: anywhere; }
.row .t small { display: block; color: var(--soft); font-size: 13px; }
.rbody { background: var(--paper); border-top: 1px solid var(--border); padding: 4px 0 8px; }
.line { display: flex; gap: 10px; padding: 8px 16px; align-items: flex-start; }
.line + .line { border-top: 1px dashed var(--border); }
.line .t { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.line small { display: block; color: var(--soft); font-size: 13px; }
.icon { flex: none; width: 20px; height: 20px; margin-top: 1px; color: var(--soft); }
.neg { color: var(--ok); }
.pill { display: inline-block; font-size: 11px; line-height: 16px; padding: 0 6px; margin-left: 4px; border: 1px solid currentColor; border-radius: 3px; }
.pill.w { color: var(--ok); }
.note { padding: 8px 16px; font-size: 13px; color: var(--soft); }
.more { display: block; width: 100%; min-height: 48px; text-align: center; font-weight: 600; color: var(--stamp); border-top: 1px solid var(--border); }
.empty { padding: 32px 16px; text-align: center; color: var(--soft); }
#boot { padding: 32px 16px; color: var(--soft); }
[hidden] { display: none !important; }
</style>
</head>
<body>
<header id="head">
  <div class="brand"><b>Billing me softly</b><span id="stamp"></span></div>
  <div class="search">
    <input id="q" type="search" placeholder="Traži stavku, kategoriju, iznos, datum" aria-label="Pretraga stavki" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="search">
    <button id="clear" class="clear" type="button" aria-label="Obriši pretragu" hidden>×</button>
  </div>
</header>

<div id="controls" class="controls" hidden>
  <div class="chips" id="years" role="group" aria-label="Godina"></div>
  <div class="toolbar">
    <div class="seg" role="group" aria-label="Prikaz">
      <button id="modeR" type="button">Računi</button>
      <button id="modeI" type="button">Stavke</button>
    </div>
    <button id="sort" class="sort" type="button"></button>
  </div>
</div>
<p id="summary" class="summary" aria-live="polite"></p>
<main id="main">
  <div id="boot">Učitavanje… Ako ovo ne nestane, pregled datoteke ne podržava skripte: otvorite je u pregledniku (Chrome ili Safari).</div>
</main>
<noscript><div class="empty">Za prikaz je potreban JavaScript. Otvorite datoteku u pregledniku (Chrome ili Safari).</div></noscript>

<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("data").textContent);
  var PAGE = 60;
  var MONTHS = ["Siječanj","Veljača","Ožujak","Travanj","Svibanj","Lipanj","Srpanj","Kolovoz","Rujan","Listopad","Studeni","Prosinac"];
  var main = document.getElementById("main");
  var summary = document.getElementById("summary");
  var qInput = document.getElementById("q");
  var clearBtn = document.getElementById("clear");
  var controls = document.getElementById("controls");
  var yearsEl = document.getElementById("years");
  var modeR = document.getElementById("modeR");
  var modeI = document.getElementById("modeI");
  var sortBtn = document.getElementById("sort");

  // r = [id, datum, vrijeme, ukupno, izvor(0 slika, 1 Excel), jamstvo, stavke]; stavka = [opis, kat, kol, jed, iznos]
  var receipts = D.r.map(function (a) {
    var items = a[6].map(function (s) { return { d: s[0], c: s[1], q: s[2], u: s[3], t: s[4] }; });
    var sum = 0;
    items.forEach(function (i) { sum += i.t || 0; });
    var rec = { id: a[0], date: a[1], time: a[2], total: a[3], excel: a[4] === 1, w: a[5] === 1, items: items, sum: sum, month: a[1].slice(0, 7) };
    items.forEach(function (i) { i.r = rec; });
    return rec;
  });
  var byId = {};
  receipts.forEach(function (r) { byId[r.id] = r; });

  var months = {};
  receipts.forEach(function (r) {
    var m = months[r.month] || (months[r.month] = { key: r.month, receipts: [], sum: 0, items: 0 });
    m.receipts.push(r); m.sum += r.sum; m.items += r.items.length;
  });
  var years = Object.keys(months).map(function (k) { return k.slice(0, 4); })
    .filter(function (y, i, a) { return a.indexOf(y) === i; }).sort().reverse();

  var state = { year: years[0], mode: "r", desc: true, q: "" };

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function fmt(n) { return n.toLocaleString("hr-HR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }); }
  // Prije uvođenja eura (1.1.2023.) iznosi u bazi su u kunama.
  function cur(date) { var y = date.slice(0, 4); return y !== "0000" && y < "2023" ? "kn" : "€"; }
  function money(n, date) { return n == null ? "–" : fmt(n) + " " + cur(date); }
  function dateHr(s) { if (s.slice(0, 4) === "0000") return "Bez datuma"; return s.slice(8, 10) + "." + s.slice(5, 7) + "." + s.slice(0, 4) + "."; }
  function yearName(y) { return y === "0000" ? "Bez datuma" : y; }
  function monthName(key) { if (key.slice(0, 4) === "0000") return "Bez datuma"; return MONTHS[+key.slice(5, 7) - 1] + " " + key.slice(0, 4); }
  function plural(n, one, few, many) {
    var d = n % 10, h = n % 100;
    if (d === 1 && h !== 11) return n + " " + one;
    if (d >= 2 && d <= 4 && (h < 12 || h > 14)) return n + " " + few;
    return n + " " + many;
  }
  function plRac(n) { return plural(n, "račun", "računa", "računa"); }
  function plSt(n) { return plural(n, "stavka", "stavke", "stavki"); }
  function icon(c) {
    var inner = c >= 0 ? D.icons[c] : "";
    return '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + inner + "</svg>";
  }
  var CHEV = '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>';
  function norm(s) {
    return String(s).toLowerCase().replace(/đ/g, "d").normalize("NFD").replace(/[̀-ͯ]/g, "");
  }
  function catName(c) { return c >= 0 ? D.cats[c] : "Bez kategorije"; }
  function sign(t) { return t != null && t < 0 ? " neg" : ""; }

  function moneyPair(eur, kn) {
    var parts = [];
    if (eur !== null) parts.push(fmt(eur) + " €");
    if (kn !== null) parts.push(fmt(kn) + " kn");
    return parts.join(" + ") || "0,00";
  }

  function monthRow(key, sub, amount, open) {
    return '<section class="month"><button type="button" class="mrow" data-act="month" data-m="' + key + '" aria-expanded="' + (open ? "true" : "false") + '">' +
      '<span class="t"><b>' + monthName(key) + "</b><small>" + esc(sub) + "</small></span>" +
      '<span class="num">' + esc(amount) + "</span>" + CHEV + "</button><div class=\"mbody\"></div></section>";
  }

  function receiptRowHtml(r) {
    var label = r.excel ? "Uvoz iz Excela" : (r.time ? r.time.slice(0, 5) : "");
    return '<button type="button" class="row" data-act="rec" data-id="' + r.id + '" aria-expanded="false">' +
      '<span class="t"><b>' + dateHr(r.date) + (r.w ? '<span class="pill w">Jamstvo</span>' : "") + "</b>" +
      "<small>" + esc([label, plSt(r.items.length)].filter(Boolean).join(" · ")) + "</small></span>" +
      '<span class="num">' + money(r.total != null ? r.total : r.sum, r.date) + "</span>" + CHEV + "</button>";
  }
  function itemRowHtml(i) {
    return '<button type="button" class="row" data-act="rec" data-id="' + i.r.id + '" aria-expanded="false">' + icon(i.c) +
      '<span class="t"><b>' + esc(i.d) + "</b><small>" + dateHr(i.r.date) + " · " + esc(catName(i.c)) + "</small></span>" +
      '<span class="num' + sign(i.t) + '">' + money(i.t, i.r.date) + "</span>" + CHEV + "</button>";
  }
  function receiptBodyHtml(r) {
    var h = '<div class="rbody">';
    if (!r.items.length) h += '<div class="note">Račun nema unesenih stavki.</div>';
    r.items.forEach(function (i) {
      var meta = catName(i.c);
      if (i.q != null && i.u != null && i.q !== 1) meta += " · " + String(i.q).replace(".", ",") + " × " + fmt(i.u);
      h += '<div class="line">' + icon(i.c) + '<div class="t">' + esc(i.d) + "<small>" + esc(meta) + "</small></div>" +
        '<div class="num' + sign(i.t) + '">' + (i.t == null ? "–" : fmt(i.t)) + "</div></div>";
    });
    if (r.total != null && Math.abs(r.total - r.sum) > 0.05 && r.items.length)
      h += '<div class="note">Zbroj stavki: ' + money(r.sum, r.date) + " · ukupno na računu: " + money(r.total, r.date) + "</div>";
    if (r.excel) h += '<div class="note">Mjesečni iznos uvezen iz Excela, nije stvarni račun.</div>';
    return h + "</div>";
  }

  // Lista po mjesecu se iscrtava tek kad se mjesec otvori, u porcijama po PAGE redaka.
  var openLists = new WeakMap();
  function monthEntries(key) {
    if (state.q) return (lastResults[key] || []).slice();
    var m = months[key];
    if (state.mode === "r") return m.receipts.slice();
    var all = [];
    m.receipts.forEach(function (r) { r.items.forEach(function (i) { all.push(i); }); });
    return all;
  }
  function sorted(list) {
    // Podaci stižu od najnovijeg prema najstarijem.
    return state.desc ? list : list.slice().reverse();
  }
  function appendPage(body) {
    var st = openLists.get(body);
    var html = "";
    var end = Math.min(st.shown + PAGE, st.list.length);
    for (var n = st.shown; n < end; n++) html += st.isItem ? itemRowHtml(st.list[n]) : receiptRowHtml(st.list[n]);
    st.shown = end;
    var old = body.querySelector(":scope > .more");
    if (old) old.remove();
    body.insertAdjacentHTML("beforeend", html);
    if (st.shown < st.list.length)
      body.insertAdjacentHTML("beforeend", '<button type="button" class="more" data-act="more">Prikaži još (' + (st.list.length - st.shown) + ")</button>");
  }
  function openMonth(btn) {
    var body = btn.nextElementSibling;
    openLists.set(body, { list: sorted(monthEntries(btn.dataset.m)), shown: 0, isItem: !!state.q || state.mode === "i" });
    body.innerHTML = "";
    btn.setAttribute("aria-expanded", "true");
    appendPage(body);
  }
  function closeMonth(btn) {
    btn.nextElementSibling.innerHTML = "";
    btn.setAttribute("aria-expanded", "false");
  }

  function renderYear() {
    var keys = Object.keys(months).filter(function (k) { return k.slice(0, 4) === state.year; }).sort();
    if (state.desc) keys.reverse();
    var sum = 0, recs = 0, its = 0;
    keys.forEach(function (k) { sum += months[k].sum; recs += months[k].receipts.length; its += months[k].items; });
    summary.innerHTML = "<strong>" + yearName(state.year) + "</strong>: " + plRac(recs) + " · " + plSt(its) + " · <strong class=\"num\">" + fmt(sum) + " " + cur(state.year + "-01-01") + "</strong>";
    main.innerHTML = keys.map(function (k) {
      var m = months[k];
      return monthRow(k, plRac(m.receipts.length) + " · " + plSt(m.items), fmt(m.sum) + " " + cur(k + "-01"), false);
    }).join("");
  }

  var searchIndex = null;
  var lastResults = {};
  function buildIndex() {
    searchIndex = [];
    receipts.forEach(function (r) {
      r.items.forEach(function (i) {
        searchIndex.push({ i: i, h: norm([i.d, catName(i.c), i.t == null ? "" : fmt(i.t), dateHr(r.date), monthName(r.month)].join(" ")) });
      });
    });
  }
  function renderSearch() {
    if (!searchIndex) buildIndex();
    var terms = norm(state.q).split(/\s+/).filter(Boolean);
    lastResults = {};
    var count = 0, eur = 0, kn = 0, hasEur = false, hasKn = false;
    searchIndex.forEach(function (e) {
      for (var n = 0; n < terms.length; n++) if (e.h.indexOf(terms[n]) < 0) return;
      var key = e.i.r.month;
      (lastResults[key] || (lastResults[key] = [])).push(e.i);
      count++;
      if (cur(key) === "kn") { kn += e.i.t || 0; hasKn = true; } else { eur += e.i.t || 0; hasEur = true; }
    });
    summary.innerHTML = count
      ? "Pronađeno: <strong>" + plSt(count) + "</strong> · <strong class=\"num\">" + esc(moneyPair(hasEur ? eur : null, hasKn ? kn : null)) + "</strong>"
      : "";
    var keys = Object.keys(lastResults).sort();
    if (state.desc) keys.reverse();
    if (!count) { main.innerHTML = '<div class="empty">Nema stavki za „' + esc(state.q) + '“.</div>'; return; }
    main.innerHTML = keys.map(function (k, idx) {
      var s = 0;
      lastResults[k].forEach(function (i) { s += i.t || 0; });
      return monthRow(k, plSt(lastResults[k].length), fmt(s) + " " + cur(k + "-01"), false);
    }).join("");
    var first = main.querySelector(".mrow");
    if (first) openMonth(first);
  }

  function renderControls() {
    yearsEl.innerHTML = years.map(function (y) {
      return '<button type="button" class="chip" data-year="' + y + '" aria-pressed="' + (y === state.year) + '">' + yearName(y) + "</button>";
    }).join("");
    modeR.setAttribute("aria-pressed", state.mode === "r");
    modeI.setAttribute("aria-pressed", state.mode === "i");
    sortBtn.textContent = state.desc ? "Novije prvo" : "Starije prvo";
    controls.hidden = !!state.q;
    clearBtn.hidden = !qInput.value;
  }
  function render() {
    renderControls();
    if (state.q) renderSearch(); else renderYear();
    measureHead();
  }
  function measureHead() {
    document.documentElement.style.setProperty("--head", document.getElementById("head").offsetHeight + "px");
  }

  yearsEl.addEventListener("click", function (e) {
    var b = e.target.closest("[data-year]");
    if (b) { state.year = b.dataset.year; render(); b = yearsEl.querySelector('[aria-pressed="true"]'); if (b && b.scrollIntoView) b.scrollIntoView({ inline: "center", block: "nearest" }); }
  });
  modeR.addEventListener("click", function () { state.mode = "r"; render(); });
  modeI.addEventListener("click", function () { state.mode = "i"; render(); });
  sortBtn.addEventListener("click", function () { state.desc = !state.desc; render(); });

  main.addEventListener("click", function (e) {
    var b = e.target.closest("[data-act]");
    if (!b) return;
    if (b.dataset.act === "month") {
      if (b.getAttribute("aria-expanded") === "true") closeMonth(b); else openMonth(b);
    } else if (b.dataset.act === "more") {
      appendPage(b.parentElement);
    } else if (b.dataset.act === "rec") {
      var next = b.nextElementSibling;
      if (b.getAttribute("aria-expanded") === "true") {
        if (next && next.classList.contains("rbody")) next.remove();
        b.setAttribute("aria-expanded", "false");
      } else {
        b.insertAdjacentHTML("afterend", receiptBodyHtml(byId[b.dataset.id]));
        b.setAttribute("aria-expanded", "true");
      }
    }
  });

  var timer = null;
  function applyQuery() {
    var v = qInput.value.trim();
    state.q = v.length >= 2 ? v : "";
    render();
    window.scrollTo(0, 0);
  }
  qInput.addEventListener("input", function () {
    clearBtn.hidden = !qInput.value;
    clearTimeout(timer);
    timer = setTimeout(applyQuery, 220);
  });
  qInput.addEventListener("search", function () { clearTimeout(timer); applyQuery(); });
  clearBtn.addEventListener("click", function () {
    qInput.value = "";
    clearTimeout(timer);
    applyQuery();
    qInput.focus();
  });
  window.addEventListener("resize", measureHead);

  document.getElementById("stamp").textContent = "Izvoz " + dateHr(D.generated) + " " + D.generated.slice(11);
  document.title = "Računi · izvoz " + dateHr(D.generated);
  render();
})();
</script>
</body>
</html>
"""

_mobile_export_lock = threading.Lock()


def export_receipts_html(db_path: str, out_path: str) -> tuple[int, int]:
    """Zapiši sve račune i stavke u jednu samostalnu HTML datoteku.

    Zapisuje preko privremene datoteke i os.replace, da OneDrive nikad ne
    sinkronizira napola zapisanu datoteku. Roditeljski folder se namjerno ne
    stvara: ako ne postoji (npr. OneDrive nije montiran), to je greška.
    Vraća (broj_računa, broj_stavki).
    """
    category_index = {name: i for i, name in enumerate(CATEGORY_NAMES)}
    conn = get_db_connection(db_path)
    try:
        items_by_receipt: Dict[int, list] = {}
        for row in conn.execute(
            "SELECT receipt_id, description, category, quantity, unit_price, total_price "
            "FROM receipt_items ORDER BY receipt_id, position, id"
        ):
            items_by_receipt.setdefault(row["receipt_id"], []).append([
                row["description"],
                category_index.get(row["category"], -1),
                row["quantity"],
                row["unit_price"],
                row["total_price"],
            ])
        receipts = []
        for row in conn.execute(
            "SELECT id, date, time, total, image_path, warranty FROM receipts"
        ):
            parsed = _parse_date(row["date"])
            receipts.append([
                row["id"],
                parsed.strftime("%Y-%m-%d") if parsed else "0000-00-00",
                row["time"],
                row["total"],
                1 if (row["image_path"] or "").startswith("excel://") else 0,
                1 if row["warranty"] else 0,
                items_by_receipt.get(row["id"], []),
            ])
    finally:
        conn.close()
    receipts.sort(key=lambda r: (r[1], r[2] or "", r[0]), reverse=True)

    data = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cats": CATEGORY_NAMES,
        "icons": [CATEGORY_ICONS.get(name, "") for name in CATEGORY_NAMES],
        "r": receipts,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = MOBILE_EXPORT_TEMPLATE.replace("__DATA__", payload)

    temp_path = f"{out_path}.{uuid4().hex}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            handle.write(html)
        os.replace(temp_path, out_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return len(receipts), sum(len(r[6]) for r in receipts)


# Mjesto za izvoz izvještaja (Postavke): folder i naziv datoteke spremaju se u
# DATA_DIR/mobile_export.json. Dok ništa nije spremljeno, vrijede MOBILE_EXPORT_DIR
# i MOBILE_EXPORT_FILENAME iz okoline/.env (prazan folder = izvoz isključen).
# Zasebna datoteka, ne network_import.json: load_network_settings() zadržava samo
# polja koja poznaje, pa bi spremanje postavki uvoza obrisalo postavke izvoza.
EXPORT_SETTINGS_PATH = os.path.join(str(DATA_DIR), "mobile_export.json")
_WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}


def _clean_export_filename(raw: Optional[str]) -> tuple[str, Optional[str]]:
    """Naziv izvještaja -> (naziv, None) ili ("", poruka greške). Bez ekstenzije
    .html/.htm dodaje se .html. Pravila su Windowsova jer folder je obično na C:."""
    name = (raw or "").strip()
    if not name:
        return "", "Upiši naziv izvještaja."
    if "/" in name or "\\" in name or name in (".", ".."):
        return "", "Naziv izvještaja je samo naziv datoteke, bez foldera (bez / i \\)."
    if re.search(r'[<>:"|?*\x00-\x1f]', name):
        return "", 'Naziv izvještaja ne smije sadržavati znakove < > : " | ? *'
    if not name.lower().endswith((".html", ".htm")):
        name += ".html"
    stem = name.rsplit(".", 1)[0].rstrip(" .")
    if not stem or stem.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        return "", f"{name} nije dopušten naziv datoteke."
    if len(name) > 100:
        return "", "Naziv izvještaja je predug (najviše 100 znakova)."
    return name, None


CATEGORY_NAME_MAX = 40
CATEGORY_DESCRIPTION_MAX = 400
CATEGORY_COUNT_MAX = 40
# { } lome str.format() batch prompta; | i " lome popis naziva u JSON shemi prompta.
_CATEGORY_FORBIDDEN_CHARS = set('{}|"')


def parse_category_wizard(raw: str, current_names: List[str]):
    """Provjeri popis kategorija iz čarobnjaka (JSON polje categories_json).

    Svaki red: {"name", "description", "icon", "original"}; "original" je naziv
    postojeće kategorije iz koje je red nastao ("" za novu). Vraća
    (rows, renames, removed, error): rows su (naziv, opis, ikona) s
    FALLBACK_CATEGORY uvijek na kraju; renames stari -> novi; removed su
    postojeće kategorije koje više nisu na popisu."""
    try:
        data = json.loads(raw or "")
    except ValueError:
        return None, None, None, "Popis kategorija nije ispravan. Osvježi stranicu i pokušaj ponovno."
    if not isinstance(data, list) or not all(isinstance(entry, dict) for entry in data):
        return None, None, None, "Popis kategorija nije ispravan. Osvježi stranicu i pokušaj ponovno."

    current = set(current_names)
    rows: List[tuple] = []
    seen: Dict[str, str] = {}
    claimed: set = set()
    renames: Dict[str, str] = {}
    fallback_description = CATEGORY_PRESETS["prazno"][2][0][1]
    fallback_icon = CATEGORY_PRESETS["prazno"][2][0][2]

    entries = []
    for entry in data:
        name = " ".join(str(entry.get("name") or "").split())
        description = " ".join(str(entry.get("description") or "").split())
        icon = str(entry.get("icon") or "")
        original = str(entry.get("original") or "")
        entries.append((name, description, icon, original))
    # Nova kategorija s nazivom postojeće (obrisana pa ponovno dodana) zadržava
    # njezine stavke, ako taj naziv ne preuzima neki drugi red.
    explicit = {original for _, _, _, original in entries if original}
    entries = [
        (name, description, icon, name if not original and name in current and name not in explicit else original)
        for name, description, icon, original in entries
    ]

    for name, description, icon, original in entries:
        if name == FALLBACK_CATEGORY or original == FALLBACK_CATEGORY:
            fallback_description = description or fallback_description
            fallback_icon = icon or fallback_icon
            claimed.add(FALLBACK_CATEGORY)
            continue
        if not name:
            return None, None, None, "Svaka kategorija mora imati naziv."
        if len(name) > CATEGORY_NAME_MAX:
            return None, None, None, f"Naziv \"{name}\" je predug (najviše {CATEGORY_NAME_MAX} znakova)."
        if _CATEGORY_FORBIDDEN_CHARS & set(name) or "{" in description or "}" in description:
            return None, None, None, f"Kategorija \"{name}\": naziv ne smije sadržavati {{ }} | \", a opis {{ }}."
        if len(description) > CATEGORY_DESCRIPTION_MAX:
            return None, None, None, f"Opis kategorije \"{name}\" je predug (najviše {CATEGORY_DESCRIPTION_MAX} znakova)."
        key = name.casefold()
        if key in seen or key == FALLBACK_CATEGORY.casefold():
            return None, None, None, f"Kategorija \"{name}\" se ponavlja."
        seen[key] = name
        if original:
            if original not in current or original in claimed:
                return None, None, None, "Popis kategorija je zastario. Osvježi stranicu i pokušaj ponovno."
            claimed.add(original)
            if original != name:
                renames[original] = name
        rows.append((name, description, icon if icon in CATEGORY_ICON_LIBRARY else DEFAULT_CATEGORY_ICON))

    if not rows:
        return None, None, None, f"Dodaj barem jednu kategoriju osim {FALLBACK_CATEGORY}."
    if len(rows) + 1 > CATEGORY_COUNT_MAX:
        return None, None, None, f"Najviše {CATEGORY_COUNT_MAX} kategorija."
    rows.append((
        FALLBACK_CATEGORY,
        fallback_description,
        fallback_icon if fallback_icon in CATEGORY_ICON_LIBRARY else DEFAULT_CATEGORY_ICON,
    ))
    removed = [name for name in current_names if name not in claimed and name != FALLBACK_CATEGORY]
    return rows, renames, removed, None


def load_export_settings() -> dict:
    """{"enabled", "dir", "filename", "saved"}; "saved" = postavke su spremljene u
    Postavkama (inače su vrijednosti iz okoline/.env)."""
    settings = {
        "enabled": bool(MOBILE_EXPORT_DIR),
        "dir": MOBILE_EXPORT_DIR,
        "filename": MOBILE_EXPORT_FILENAME,
        "saved": False,
    }
    try:
        with open(EXPORT_SETTINGS_PATH, encoding="utf-8") as handle:
            stored = json.load(handle)
    except (OSError, ValueError):
        return settings
    if not isinstance(stored, dict):
        return settings
    settings["saved"] = True
    settings["enabled"] = bool(stored.get("enabled"))
    if isinstance(stored.get("dir"), str):
        settings["dir"] = stored["dir"]
    filename, error = _clean_export_filename(stored.get("filename"))
    if not error:
        settings["filename"] = filename
    return settings


def save_export_settings(enabled: bool, export_dir: str, filename: str) -> None:
    _write_private_json(EXPORT_SETTINGS_PATH, {"enabled": enabled, "dir": export_dir, "filename": filename})


def _mobile_export_path() -> Optional[str]:
    """Puna putanja izvještaja, ili None kad je izvoz isključen."""
    settings = load_export_settings()
    if not settings["enabled"] or not settings["dir"]:
        return None
    return os.path.join(to_local_path(settings["dir"]), settings["filename"])


def _refresh_mobile_export(db_path: str) -> Optional[str]:
    """Osvježi izvoz ako je uključen. Vraća opis greške ili None.
    Nikad ne baca iznimku: pri učitavanju je račun u tom trenutku već spremljen
    i greška izvoza to ne smije prikazati kao neuspjeh spremanja."""
    out_path = _mobile_export_path()
    if not out_path:
        return None
    try:
        with _mobile_export_lock:
            receipt_count, item_count = export_receipts_html(db_path, out_path)
    except Exception as exc:
        log_progress(f"Izvoz izvještaja nije uspio ({out_path}): {exc}")
        return str(exc)
    log_progress(f"Izvoz izvještaja osvježen: {receipt_count} računa, {item_count} stavki.")
    return None


def build_receipt_data(image_path: str, language: str, image_hash: Optional[str] = None) -> ReceiptData:
    log_progress(f"Pokrećem Gemini Vision pipeline za {image_path}...")
    llm_payload = call_gemini_vision_parser(image_path)
    return _build_receipt_data_from_payload(llm_payload, image_path, language, image_hash=image_hash)



def receipt_from_payload(payload: dict) -> ReceiptData:
    items = []
    for raw in payload.get("items", []):
        items.append(
            ReceiptItem(
                description=raw.get("description", ""),
                total_price=_to_optional_float(raw.get("total_price")),
                quantity=_to_optional_float(raw.get("quantity")),
                unit_price=_to_optional_float(raw.get("unit_price")),
                category=_clean_string(raw.get("category")),
            )
        )
    return ReceiptData(
        image=payload.get("image", ""),
        language=payload.get("language", ""),
        items=items,
        items_sum=float(payload.get("items_sum") or 0.0),
        total=_to_optional_float(payload.get("total")),
        date=_clean_string(payload.get("date")),
        time=_clean_string(payload.get("time")),
        warranty=bool(payload.get("warranty")),
        image_hash=_clean_string(payload.get("image_hash")),
    )


def apply_form_updates(base_payload: dict, form_data) -> dict:
    descriptions = form_data.getlist("item-description")
    categories = form_data.getlist("item-category")
    quantities = form_data.getlist("item-quantity")
    unit_prices = form_data.getlist("item-unit-price")
    total_prices = form_data.getlist("item-total-price")

    updated_items: List[dict] = []
    for idx, desc in enumerate(descriptions):
        desc_value = (desc or "").strip()
        category_value = (categories[idx] if idx < len(categories) else "").strip() or None
        quantity_value = quantities[idx] if idx < len(quantities) else ""
        unit_price_value = unit_prices[idx] if idx < len(unit_prices) else ""
        total_price_value = total_prices[idx] if idx < len(total_prices) else ""

        quantity_float = _to_optional_float(quantity_value)
        unit_price_float = _to_optional_float(unit_price_value)
        total_price_float = _to_optional_float(total_price_value)

        if not desc_value and quantity_float is None and unit_price_float is None and total_price_float is None:
            continue

        updated_items.append(
            {
                "description": desc_value,
                "category": category_value,
                "quantity": quantity_float,
                "unit_price": unit_price_float,
                "total_price": total_price_float,
            }
        )

    raw_date_value = (form_data.get("date") or "").strip() or None
    date_value = _normalize_date_for_db(raw_date_value)
    time_value = (form_data.get("time") or "").strip() or None
    total_value = _to_optional_float(form_data.get("total"))
    warranty_value = form_data.get("warranty") == "on"

    items_sum = float(sum((item["total_price"] or 0.0) for item in updated_items if item.get("total_price") is not None))

    payload = json.loads(json.dumps(base_payload))
    payload["items"] = updated_items
    payload["items_sum"] = items_sum
    payload["total"] = total_value
    # Nečitljiv datum ostaje kakav je upisan, da validacija javi pogrešan format
    # (a ne "obavezno polje") i da ga obrazac prikaže za ispravak. Takav se
    # račun ne sprema: _validate_receipt_payload ga odbija.
    payload["date"] = date_value or raw_date_value
    payload["time"] = time_value
    payload["warranty"] = warranty_value
    return payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Path to receipt image (png, jpg, ...)")
    parser.add_argument(
        "--lang",
        default=DEFAULT_LANG,
        help=f"Language label saved in output JSON (default: '{DEFAULT_LANG}')",
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help=f"SQLite database for reviewed receipts (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the review web server instead of running single-image parsing.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host/IP for the web server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the web server (default: 5000)",
    )
    return parser.parse_args(argv)


def _migrate_legacy_repo_data(data_dir: str) -> None:
    """
    Jednokratna migracija: ako receipts.db/uploads/ još postoje u korijenu
    repozitorija (stari CWD-relativni default) a u novom home-based data_dir
    još nema baze, premjesti ih. Nakon prvog pokretanja nema efekta.
    """
    legacy_root = os.path.dirname(os.path.abspath(__file__))
    legacy_db = os.path.join(legacy_root, "receipts.db")
    legacy_uploads = os.path.join(legacy_root, "uploads")
    target_db = os.path.join(data_dir, "receipts.db")
    target_uploads = os.path.join(data_dir, "uploads")

    if not os.path.exists(target_db) and os.path.exists(legacy_db):
        os.makedirs(data_dir, exist_ok=True)
        shutil.move(legacy_db, target_db)
        log_progress(f"Migrirana baza iz '{legacy_db}' u '{target_db}'.")

    # "Već migrirano" provjeravamo po sadržaju, ne po pukom postojanju direktorija —
    # bootstrap.py unaprijed kreira prazan uploads/ pa gola isdir() provjera pogrešno
    # preskoči migraciju stvarnih slika.
    target_uploads_has_content = os.path.isdir(target_uploads) and any(os.scandir(target_uploads))
    if os.path.isdir(legacy_uploads) and not target_uploads_has_content:
        os.makedirs(data_dir, exist_ok=True)
        if os.path.isdir(target_uploads):
            os.rmdir(target_uploads)
        shutil.move(legacy_uploads, target_uploads)
        log_progress(f"Migriran uploads/ direktorij iz '{legacy_uploads}' u '{target_uploads}'.")

        # image_path u bazi je apsolutna putanja snimljena pod starim (repo-root) prefiksom —
        # nakon fizičkog premještanja uploads/ mora se prepisati na novi prefiks, inače
        # postojeći računi izgube sliku.
        if os.path.exists(target_db):
            conn = sqlite3.connect(target_db)
            try:
                conn.execute(
                    "UPDATE receipts SET image_path = ? || substr(image_path, ?) "
                    "WHERE image_path LIKE ? || '%'",
                    (target_uploads, len(legacy_uploads) + 1, legacy_uploads),
                )
                conn.commit()
                log_progress(f"Ažurirane putanje slika u bazi ({conn.total_changes} redaka).")
            finally:
                conn.close()


def _repair_broken_image_paths(db_path: str, uploads_dir: str) -> None:
    """
    Popravlja image_path retke koji ne postoje na disku na trenutnoj putanji —
    tipično nakon kopiranja receipts.db + uploads/ s drugog OS-a/lokacije (npr.
    Linux -> Windows), gdje je stara apsolutna putanja (drugi prefiks, drugi
    separator) i dalje zapisana u bazi iako su slike fizički već u uploads_dir.
    Traži datoteku istog imena unutar uploads_dir i, ako postoji, prepisuje
    putanju. Sentinel vrijednosti (manual://..., excel://...) nikad nemaju
    odgovarajuću datoteku pa se tiho preskaču.
    """
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT id, image_path FROM receipts").fetchall()
        fixed = 0
        for receipt_id, image_path in rows:
            if not image_path or os.path.exists(image_path):
                continue
            candidate = os.path.join(uploads_dir, os.path.basename(image_path))
            if candidate != image_path and os.path.isfile(candidate):
                conn.execute(
                    "UPDATE receipts SET image_path = ? WHERE id = ?",
                    (candidate, receipt_id),
                )
                fixed += 1
        if fixed:
            conn.commit()
            log_progress(f"Popravljene putanje slika za {fixed} računa (pronađeno po imenu datoteke u '{uploads_dir}').")
    finally:
        conn.close()


def main(argv: Optional[List[str]] = None) -> int:
    # Log je na hrvatskom (č, ć, đ). Na Windowsu se izlaz preusmjeren u datoteku
    # (npr. zadatak pri prijavi) inače piše u kodnoj stranici sustava: cp1250 (hrvatske
    # postavke) daje datoteku koja nije UTF-8, a cp1252 (zapadne) nema č/ć/đ pa bi takav
    # redak srušio zahtjev. Zato uvijek UTF-8; u WSL-u to ništa ne mijenja.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    if args.db_path == DEFAULT_DB_PATH:
        _migrate_legacy_repo_data(str(DATA_DIR))

    init_db(args.db_path)

    if args.db_path == DEFAULT_DB_PATH:
        _repair_broken_image_paths(args.db_path, UPLOAD_DIR)

    if args.serve:
        log_progress(f"Pokrećem web poslužitelj na http://{args.host}:{args.port}")
        app = create_app(args.db_path, args.lang, bind_host=args.host)
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
        return 0

    image_path = args.image
    if not image_path:
        print("Greška: morate navesti putanju do slike računa.", file=sys.stderr)
        return 1

    if not os.path.exists(image_path):
        print(f"Greška: ne postoji datoteka '{image_path}'.", file=sys.stderr)
        return 1

    try:
        # Hash izvornih bajtova, prije nego što prepare_image_for_gemini nešto promijeni na disku.
        image_hash = _sha256_of_file(image_path)
        prepared_image = prepare_image_for_gemini(image_path)
        receipt = build_receipt_data(prepared_image, args.lang, image_hash=image_hash)
    except RuntimeError as exc:
        print(f"Gemini obrada nije uspjela: {exc}", file=sys.stderr)
        return 2

    save_receipt_to_db(receipt, args.db_path)

    print(f"Obrada dovršena za '{receipt.image}'.")
    print(f"Prepoznato stavki: {len(receipt.items)}")
    print(f"Zbroj stavki: {_format_decimal(receipt.items_sum)}")
    if receipt.date:
        print(f"Datum računa: {receipt.date}")
    if receipt.time:
        print(f"Vrijeme računa: {receipt.time}")
    if receipt.total is not None:
        print(f"Ukupno (pretpostavljeno): {_format_decimal(receipt.total)}")
        if abs(receipt.items_sum - receipt.total) > TOTAL_TOLERANCE:
            diff = receipt.items_sum - receipt.total
            diff_str = f"{diff:+.2f}".replace(".", ",")
            print(
                (
                    "UPOZORENJE: Zbroj stavki i ukupni iznos se razlikuju "
                    f"({_format_decimal(receipt.items_sum)} vs {_format_decimal(receipt.total)}, razlika {diff_str})."
                ),
                file=sys.stderr,
            )
    else:
        print("Nije pronađen ukupni iznos.")
    print(f"Spremljeno u bazu: {args.db_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
