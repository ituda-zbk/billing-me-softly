# Instalacija i pokretanje

## Preduvjeti

- Linux, macOS ili Windows (OS-agnostic — iste naredbe posvuda)
- Python 3.10+
- Google Gemini API kljuc ([generativelanguage.googleapis.com](https://ai.google.dev/))

## Pokretac (preporuceno)

Isti postupak na Windowsu, Linuxu i macOS-u; jedino se razlikuje datoteka na koju se klikne:

- Windows: dvoklik na `start.bat`
- macOS: dvoklik na `start.command`
- Linux: `./start.sh` (prvo pokretanje doda *Billing me softly* u izbornik aplikacija, `~/.local/share/applications`, pa dalje dovoljan klik u izborniku)
- bilo gdje: `python start.py` (na Linuxu/macOS `python3`)

Ako je aplikacija preuzeta kao ZIP (a ne `git clone`), sustav moze blokirati prvi dvoklik jer su datoteke s interneta: na Windowsu SmartScreen → **Vise informacija → Ipak pokreni**; na macOS-u jednom pokusaj otvoriti `start.command`, zatim **System Settings → Privacy & Security → Open Anyway**.

Aplikacija se pokrece iz vlastitog foldera `~/billing_me_softly_runtime` (na Windowsu `C:\Users\<ime>\billing_me_softly_runtime`; promjena: `BMS_RUNTIME_DIR`), a ne iz foldera u koji je preuzeta: svako pokretanje u taj folder kopira datoteke aplikacije koje su se promijenile (npr. nakon `git pull`). U njega se kopiraju i pokretaci, pa se aplikacija moze pokretati i odande; tada promjene uzima iz zapamcenog izvornog foldera (`source.txt`). Podaci ostaju u `~/BillingMeSoftly`.

Prvo pokretanje stavi na radnu povrsinu precac **Billing me softly** s ikonom aplikacije (Windows `.lnk`, macOS `.command`, Linux `.desktop`), samo jednom: obrisani precac se ne vraca (oznaka `desktop-shortcut.done` u runtime folderu; obrisi je za novi precac).

Prvo pokretanje pripremi okruzenje: privatno Python okruzenje u `~/billing_me_softly_runtime/.venv` (sistemski Python ostaje netaknut; na Debianu/Ubuntuu treba paket `python3-venv`), ovisnosti iz `requirements.txt`, data direktorij i `GEMINI_API_KEY` (pita jednom, sprema u `~/BillingMeSoftly/.env`). Svako pokretanje zatim pokrene server u pozadini (prozor se moze zatvoriti) i otvori aplikaciju u pregledniku na mreznoj adresi racunala (npr. `http://192.168.1.21:5000/`, ista adresa radi i s mobitela u istoj mrezi); bez mreze (ili s `--host 127.0.0.1`) na `http://localhost:5000/`. Ako aplikacija vec radi, samo otvori preglednik.

| Naredba | Opis |
|--------|------|
| `python start.py --stop` | Zaustavi server pokrenut pokretacem |
| `python start.py --status` | Radi li server |
| `python start.py --no-browser` | Pokreni bez otvaranja preglednika |
| `python start.py --port 5001` | Drugi port; trajno: `BMS_PORT=5001` u okruzenju ili `.env` |
| `python start.py --host 127.0.0.1` | Samo ovo racunalo (bez pristupa s mobitela); trajno: `BMS_HOST` |

Ako port 5000 koristi drugi program (na macOS-u ga drzi AirPlay Receiver), pokretac uzme prvi slobodni port (5001, 5002, ...) i zapamti ga kao `BMS_PORT` u `~/BillingMeSoftly/.env`, pa adresa ostaje ista. Izricito zadan port (`--port` ili prava env varijabla `BMS_PORT`) se ne mijenja.

Log servera: `~/BillingMeSoftly/logs/server.log` (iznad 5 MB se premjesti u `server.log.1`). Nakon `git pull` zaustavi server (`--stop`) i pokreni ponovno; ovisnosti se ponovno instaliraju samo ako se `requirements.txt` promijenio.

### Pristup s mobitela

Adresu za mobitel, tablet ili drugo racunalo u istoj mrezi ispise pokretac, a pise i u aplikaciji pod **Postavke → Pristup s drugih uredaja**. Ako se na mobitelu ne otvori, vatrozid racunala blokira port:

- **Windows:** kad Windows pita smije li Python komunicirati na mrezama, dopusti **privatne mreze**, a Wi-Fi mreza mora biti postavljena kao *privatna* (Postavke → Mreza i internet → Wi-Fi → mreza → Vrsta mreznog profila). Ako je pitanje odbijeno: *Sigurnost sustava Windows → Vatrozid i zastita mreze → Dopusti aplikaciju kroz vatrozid* → `python.exe` iz `billing_me_softly_runtime\.venv`.
- **macOS:** ako je vatrozid ukljucen, dopusti Pythonu dolazne veze kad pita (System Settings → Network → Firewall → Options).
- **Linux:** `ufw`: `sudo ufw allow 5000/tcp`; `firewalld`: `sudo firewall-cmd --add-port=5000/tcp --permanent && sudo firewall-cmd --reload` (s vlastitim portom ako nije 5000).

## Postavljanje okruzenja bez pokretaca (jednom, po racunalu)

```bash
python bootstrap.py
```

Ovo:
- kreira data direktorij u Users home folderu (`~/BillingMeSoftly/` — na Windowsu `C:\Users\<ime>\BillingMeSoftly\`, na Linuxu/macOS `~/BillingMeSoftly/`) (`uploads/` poddirektorij aplikacija kreira sama po potrebi)
- instalira ovisnosti iz `requirements.txt`
- ako `GEMINI_API_KEY` nije vec postavljen (ni kao env varijabla ni u `.env`), pita za njega i sprema ga u `~/BillingMeSoftly/.env`

Direktorij se moze promijeniti postavljanjem `BILLING_DATA_DIR` prije pokretanja `bootstrap.py`/`receipt_ocr.py`.

### Rucna instalacija ovisnosti (alternativa)

```bash
pip install -r requirements.txt
```

## Konfiguracija

### Obavezne varijable okruzenja

| Varijabla | Opis |
|-----------|------|
| `GEMINI_API_KEY` | API kljuc za Google Gemini Vision |

Moze se postaviti kao prava environment varijabla (nacin se razlikuje po OS-u: `export` u `~/.bashrc` na Linuxu/macOS, `setx` / System Properties na Windowsu), ili jednostavnije — jednom, na isti nacin na oba OS-a — upisati u `~/BillingMeSoftly/.env` (to radi `bootstrap.py` automatski). Prava environment varijabla uvijek ima prednost pred `.env` datotekom.

### Opcionalne varijable okruzenja

| Varijabla | Zadana vrijednost | Opis |
|-----------|-------------------|------|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model za OCR parsiranje |
| `GEMINI_MAX_PARALLEL` | `1` | Broj paralelnih poziva prema Gemini API-ju (defaultno sekvencijalna obrada) |
| `GEMINI_REQUESTS_PER_MINUTE` | `2` | Maksimalan broj zahtjeva po minuti (sliding window, 60 s) |
| `GEMINI_MAX_429_RETRIES` | `4` | Broj ponovnih pokusaja kod rate limita (429) |
| `GEMINI_IMAGES_PER_REQUEST` | `5` | Koliko slika ide u jedan Gemini zahtjev (dnevna kvota broji zahtjeve, ne slike) |
| `MAX_UPLOAD_FILES` | `100` | Maksimalan broj slika po jednom uploadu ili uvozu iz zajednickog mjesta |
| `ONEDRIVE_IMPORT_DIR` | *(prazno)* | Putanja do OneDrive foldera za grupni uvoz racuna (npr. `C:\Users\<ime>\OneDrive\...` na Windowsu, ili put do lokalno sinkroniziranog foldera na Linuxu/macOS); vrijedi dok se u **Postavke → Zajednicko mjesto za uvoz** ne spremi drugo |
| `MOBILE_EXPORT_DIR` | *(prazno)* | Postojeći folder za `Racuni.html`, HTML izvještaj svih računa za čitanje na bilo kojem uređaju. Osvježava se kad se pregleda zadnji račun iz učitavanja i na gumb **Izvoz** (prazno = isključeno). Vrijedi dok se folder i naziv izvještaja ne spreme u **Postavke → Mjesto za izvoz izvještaja** |
| `BILLING_DATA_DIR` | `~/BillingMeSoftly` | Gdje se sprema `receipts.db` i `uploads/`; promijeni samo ako zadana lokacija u home folderu ne odgovara |
| `BMS_PORT` | `5000` | Port na kojem pokretac (`start.py`) pokrece server |
| `BMS_HOST` | `0.0.0.0` | Adresa na kojoj server pokretaca slusa; `127.0.0.1` = samo ovo racunalo (bez pristupa s mobitela) |
| `BMS_RUNTIME_DIR` | `~/billing_me_softly_runtime` | Folder u koji pokretac kopira aplikaciju i iz kojeg je pokrece (samo prava env varijabla, ne `.env`) |

### Konfiguracijski parametri (`config.py`)

| Parametar | Zadana vrijednost | Opis |
|-----------|-------------------|------|
| `MAX_NEW_TOKENS` | `32768` | Gornja granica tokena koje Gemini generira u jednom odgovoru (stvarni limit: 8192 za jednu sliku, 4000 po slici za batch) |
| `TOTAL_TOLERANCE` | `0.05` | Dopustena razlika (EUR) izmedu zbroja stavki i ukupnog iznosa |
| `DEFAULT_RESIZE_MAX` | `(800, 1800)` | Maksimalna sirina i visina slike za pohranu (primjenjuje se kad se racun spremi) |
| `CLIENT_RESIZE_FACTOR` | `0.50` | Preglednik prije slanja smanjuje sliku na ovaj udio sirine i visine |
| `CLIENT_RESIZE_MIN_SHORT_SIDE` | `750` | Kraca stranica smanjene slike ne ide ispod ovoga (px) |
| `DEFAULT_LANG` | `hrv` | Zadani jezik za OCR |

## Pokretanje

### Web server (primarni nacin koristenja)

```bash
python receipt_ocr.py --serve --host 0.0.0.0 --port 5000
```

(Na Windowsu koristi `python`, na Linuxu/macOS obicno `python3` — ovisno o instalaciji.)

Aplikacija je dostupna na `http://localhost:5000`. Kod uploada vise slika odjednom (Browse ili OneDrive uvoz), obrada se odvija u pozadini — preglednik odmah preusmjeri na stranicu uzivo statusa (`/batch/<id>`) koja prikazuje napredak po svakoj slici (na cekanju / obraduje se / gotovo / greska) i sama nastavlja na formu za pregled cim je batch gotov.

### Obrada pojedinacne slike (CLI)

```bash
python receipt_ocr.py /putanja/do/slike.jpg
```

### Sve CLI opcije

```bash
python receipt_ocr.py --help
```

| Opcija | Opis |
|--------|------|
| `image_path` | Putanja do slike racuna (za CLI obradu) |
| `--lang` | Jezik racuna (zadano: `hrv`) |
| `--db-path` | Putanja do SQLite baze (zadano: `~/BillingMeSoftly/receipts.db`) |
| `--serve` | Pokreni web server |
| `--host` | Adresa za web server (zadano: `0.0.0.0`) |
| `--port` | Port za web server (zadano: `5000`) |

### Pokretanje u pozadini

Najjednostavnije je pokretacem (vidi [Pokretac](#pokretac-preporuceno)): server radi u pozadini, a `python start.py --stop` ga zaustavlja. Bez pokretaca:

Linux/macOS (tmux):

```bash
tmux new-session -d -s services "python3 receipt_ocr.py --serve"
```

Windows (PowerShell, u pozadini):

```powershell
Start-Process python -ArgumentList "receipt_ocr.py --serve" -WindowStyle Hidden
```

## Baza podataka i podaci

SQLite baza (`receipts.db`) i `uploads/` se automatski kreiraju pri prvom pokretanju, u `~/BillingMeSoftly/` (odn. `BILLING_DATA_DIR` ako je postavljen). Nije potrebna nikakva rucna inicijalizacija.

### Prijenos podataka na drugo racunalo / drugi OS

Za premjestanje (npr. Linux -> Windows) kopiraj `receipts.db` i cijeli `uploads/` folder zajedno u data direktorij novog racunala (`~/BillingMeSoftly/`). Baza pamti apsolutne putanje slika sa starog racunala, ali aplikacija pri svakom pokretanju automatski popravi putanje: za svaki racun ciju sliku ne nalazi na zapisanoj putanji potrazi datoteku istog imena u `uploads/` i prepise putanju. Nije potrebna nikakva rucna intervencija — samo se pobrini da se kopiraju i baza i sve slike.

### Neispravne slike

Ako neka uploadana slika stigne prazna ili ostecena (npr. 0 bajtova), aplikacija ju preskoci uz jasnu poruku za tu jednu sliku — ostale slike iz istog uploada se normalno obrade.

### Nadogradnja sa starije verzije

Ako su na ovom racunalu vec postojali `receipts.db`/`uploads/` u korijenu repozitorija (stariji nacin rada, prije ovog OS-agnostic azuriranja), aplikacija ih pri prvom sljedecem pokretanju automatski premjesti u `~/BillingMeSoftly/` — jednokratno, bez gubitka podataka.

## Podrzani formati slika

PNG, JPG, JPEG, WebP, HEIC, TIF, TIFF — automatski se konvertiraju u format kompatibilan s Gemini API-jem. HEIC podrska dolazi iz `pillow-heif` (instaliran preko `requirements.txt`).
