# config.py

import os
from pathlib import Path

# --- Data direktorij (OS-agnostic: uvijek u Users home folderu) ---
# Override: BILLING_DATA_DIR env varijabla (postavljena prije importa configa).
DATA_DIR = Path(os.environ.get("BILLING_DATA_DIR") or (Path.home() / "BillingMeSoftly"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Učitaj .env iz data direktorija (ako postoji) — ne prepisuje već postavljene
# prave environment varijable (override=False), samo im daje fallback.
try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=DATA_DIR / ".env", override=False)
except ImportError:
    pass

# Gornja granica tokena koje Gemini smije generirati u jednom odgovoru.
# Odgovor troši ~68 tokena po stavci (izmjereno 2026-11-22 na gemini-3.6-flash:
# 5 računa / 141 stavka = 9608 tokena), pa 8000 nije bilo dovoljno za batch dugih
# računa. Na besplatnom tieru kvota je po zahtjevu, veći cap ne troši kvotu brže.
MAX_NEW_TOKENS = 32768

# Tolerancija razlike između total i zbroja stavki
TOTAL_TOLERANCE = 0.05

# --- Upload / rad s datotekama ---
UPLOAD_DIR = str(DATA_DIR / "uploads")
DEFAULT_DB_PATH = str(DATA_DIR / "receipts.db")
MAX_UPLOAD_FILES = int(os.environ.get("MAX_UPLOAD_FILES", "100"))

# --- Obrada slike ---
DEFAULT_RESIZE_MAX = (800, 1800)  # širina, visina
# Smanjivanje u pregledniku prije slanja (CLIENT_RESIZE_JS): širina i visina se
# množe s CLIENT_RESIZE_FACTOR (0.50 = 50 %), ali kraća stranica ne ide ispod
# CLIENT_RESIZE_MIN_SHORT_SIDE px (npr. 12 MP 4032x3024 -> 2016x1512).
# Spremljena slika se nakon pregleda ionako smanjuje na DEFAULT_RESIZE_MAX, pa
# faktor određuje oštrinu slike koju dobije Gemini (do _GEMINI_IMAGE_MAX_SIZE).
CLIENT_RESIZE_FACTOR = 0.50
CLIENT_RESIZE_MIN_SHORT_SIDE = 750
ENABLE_IMAGE_NORMALIZATION = True

# --- UI defaulti ---
DEFAULT_LANG = "hrv"

# --- Gemini API ---
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
#GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MAX_PARALLEL = int(os.environ.get("GEMINI_MAX_PARALLEL", "1"))
GEMINI_REQUESTS_PER_MINUTE = int(os.environ.get("GEMINI_REQUESTS_PER_MINUTE", "2"))
GEMINI_MAX_429_RETRIES = int(os.environ.get("GEMINI_MAX_429_RETRIES", "4"))
# Koliko slika se šalje u jednom Gemini zahtjevu (RPD kvota je po zahtjevu, ne po slici)
GEMINI_IMAGES_PER_REQUEST = int(os.environ.get("GEMINI_IMAGES_PER_REQUEST", "5"))

# Lokacija lokalno syncanog OneDrive foldera za uvoz računa
ONEDRIVE_IMPORT_DIR = os.environ.get("ONEDRIVE_IMPORT_DIR", "")

# HTML izvoz svih računa za čitanje na mobitelu: odredišni folder (mora postojati)
# i naziv datoteke. Prazan folder isključuje izvoz. Osvježava se nakon učitavanja
# računa i na gumb "Izvoz" u zaglavlju dashboarda.
MOBILE_EXPORT_DIR = os.environ.get("MOBILE_EXPORT_DIR", "")
MOBILE_EXPORT_FILENAME = "Racuni.html"
