# Billing Me Softly

**Self-hosted receipt scanner and expense tracker.** Snap a photo of a receipt, let Google Gemini Vision read it, review the result, and see where your money goes, by category and month. Runs on Windows, Linux and macOS, and keeps all your data in a local SQLite file.

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Platforms: Windows | Linux | macOS](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)

![Dashboard: spending by category and month](docs/screenshots/dashboard.png)

> Built for Croatian receipts: the UI and OCR prompts are in Croatian and amounts are in EUR. The screenshots above use fictional demo data.
>
> *Kratko na hrvatskom:* Billing Me Softly je aplikacija za evidenciju kućnih troškova. Slikaš račun, Google Gemini Vision prepozna stavke, cijene i kategorije, ti ih pregledaš i ispraviš, a aplikacija prikazuje potrošnju po kategorijama i mjesecima. Podaci ostaju na tvom računalu (SQLite), a radi na Windowsu, Linuxu i macOS-u.

## Features

- **OCR with Gemini Vision.** Extracts line items, quantities, prices, date, time and total from receipt photos (PNG, JPG, WebP, HEIC, TIFF) and assigns each item one of your expense categories. Receipts that print the same date in several formats (e.g. `14.09.26` in the fiscal part and `26/09/14` on the card-terminal slip) are resolved to a single correct date instead of confusing year and day.
- **Batch upload.** Upload up to 100 photos at once or import them from a *shared place*: a folder on disk (for example a synced OneDrive folder) or a OneDrive cloud folder read through Microsoft Graph, chosen on the **Postavke** (settings) page under *Zajedničko mjesto za uvoz*. Hovering the import button shows which folder it will read. Processing runs in the background with a live per-image progress page; images that fail OCR are not kept, and folder originals stay in place for a retry.
- **Phone-friendly.** Responsive layout below 600 px with *Slikaj račun* (camera) and *Iz galerije* buttons, month cards instead of wide tables, and "Add to Home Screen" / PWA support (Android share target over HTTPS).
- **Smaller uploads.** The browser shrinks photos to 50% of their width and height before sending (never below 750 px on the short side), after hashing the original so duplicate detection stays exact. Any failure falls back to sending the original.
- **Free-tier friendly.** Up to 5 images go into a single Gemini request, because the free daily quota is counted per request, not per image. Requests are rate-limited and quota exhaustion is detected and reported.
- **Review before saving.** Every parsed receipt opens in an edit form: fix items, categories and prices, rotate the image, flag warranty items, or discard it on the spot if it's unreadable or a duplicate (nothing is saved and the image is deleted). Already-saved receipts can be deleted the same way from their edit page. Date, total and at least one item with description, category and price are required (marked with `*`). The form shows the sum of items next to the total, and if they don't match, saving stops with a warning such as *Σ 46,71 ≠ ukupno 46,19* and the choice to correct it or save anyway (the CLI prints an explicit warning).
- **Duplicate detection.** Re-uploading (or re-importing from a OneDrive folder) the exact same photo is caught by content hash before it ever reaches Gemini — you're taken straight to the receipt that's already saved instead of burning API quota on it again.
- **Your own categories.** A short wizard on first start sets up the expense categories (a recommended set of 19, a basic 8, or your own); they can be renamed, added, removed, reordered and re-described later, and saved receipts follow along.
- **Manual entry.** Add a receipt without any image.
- **Dashboard.** A year overview with summary cards (year total with the change against the same complete months of last year, monthly average, the current month, the biggest category); a monthly chart that switches between the total, bars stacked by each month's top five categories, or a single category, with the current month highlighted; each category's share of the year; a category-by-month table shaded as a heat map, with a year total and a 12-month trend line per category; filters (date range with a calendar, amount range, item search, warranty); and a drill-down to the individual items behind any cell. The receipt list previews the first five items of each receipt.
- **Robust batches.** One empty or corrupt image no longer fails the other images in the same upload.
- **One-click start.** `start.bat` / `start.command` / `start.sh` set everything up on first use, then start the server in the background and open the browser.
- **Portable data.** Everything lives in `~/BillingMeSoftly/` (`receipts.db` plus `uploads/`). Copy that folder to another machine, even Windows to Linux, and image paths are repaired automatically on the next start.

| Review and edit a receipt | Drill down into a category |
|---|---|
| ![Receipt review screen](docs/screenshots/receipt.png) | ![Category drill-down](docs/screenshots/category.png) |

## Quick start

You need Python 3.10+ and a Gemini API key (get one at [ai.google.dev](https://ai.google.dev/); the free tier is enough for personal use).

```bash
git clone https://github.com/ituda-zbk/billing-me-softly.git
```

Then start the app the same way every time:

| | |
|---|---|
| **Windows** | double-click `start.bat` |
| **macOS** | double-click `start.command` |
| **Linux** | run `./start.sh` once; after that, *Billing me softly* is in your applications menu |
| any OS | `python start.py` (`python3` on Linux/macOS) |

Downloaded as a ZIP instead of cloned? The first double-click may be blocked because the files came from the internet: on Windows, SmartScreen → **More info → Run anyway**; on macOS, try to open `start.command` once, then **System Settings → Privacy & Security → Open Anyway**.

The app runs from its own folder, `~/billing_me_softly_runtime` (override with `BMS_RUNTIME_DIR`), not from the folder you cloned or downloaded: every start copies changed app files there, so after a `git pull` the next start picks up the new version (if the server is already running, stop it first with `--stop`). The start scripts are copied too, so you can also start the app from that folder. The first start also puts a **Billing me softly** shortcut with the app's icon on your desktop (only once: if you delete it, it stays deleted). The first start sets everything up: a private Python environment in `~/billing_me_softly_runtime/.venv` (your system Python is left alone), the dependencies from `requirements.txt`, the data folder `~/BillingMeSoftly`, and your API key, which it asks for once and stores in `~/BillingMeSoftly/.env`. Every start then runs the server in the background and opens the app in your browser at this computer's network address (for example `http://192.168.1.21:5000/`, the same address you can open on your phone) or, with no network, at `http://localhost:5000/`; if the app is already running, it just opens the browser.

```bash
python start.py --stop        # stop the background server
python start.py --status      # is it running?
python start.py --port 5001   # another port (or BMS_PORT / BMS_HOST in the environment or .env)
```

If port 5000 is taken by another program (on macOS the AirPlay Receiver uses it), the launcher picks the next free port and remembers it as `BMS_PORT` in `~/BillingMeSoftly/.env`, so the address stays the same. The server log is in `~/BillingMeSoftly/logs/server.log`. After `git pull`, the next start reinstalls dependencies only if `requirements.txt` changed (stop the server first so the new code is loaded).

Prefer to do it by hand?

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_key"    # Windows PowerShell: $env:GEMINI_API_KEY="your_key"
python receipt_ocr.py --serve
```

Process a single image from the command line and store it in the database:

```bash
python receipt_ocr.py /path/to/receipt.jpg
```

### Using it from your phone

Open the address the launcher printed (also shown under **Postavke → Pristup s drugih uređaja**) on a phone or tablet on the same network. If it doesn't load, this computer's firewall is blocking the port:

- **Windows:** when Windows asks whether Python may communicate on networks, allow **Private networks**, and make sure your Wi-Fi is set as a *Private* network (Settings → Network & internet → Wi-Fi → your network → Network profile type). If you dismissed the question, allow `python.exe` under *Windows Security → Firewall & network protection → Allow an app through firewall*.
- **macOS:** if the firewall is on, allow incoming connections for Python when asked (System Settings → Network → Firewall → Options).
- **Linux:** with `ufw`, `sudo ufw allow 5000/tcp`; with `firewalld`, `sudo firewall-cmd --add-port=5000/tcp --permanent && sudo firewall-cmd --reload` (use your port if it isn't 5000).

> **Security note:** the web UI has no login. By default the server listens on `0.0.0.0` so other devices on your network can use it. On a single machine, or on any untrusted network, run it with `--host 127.0.0.1` (with the launcher: `python start.py --host 127.0.0.1`, or permanently `BMS_HOST=127.0.0.1` in `~/BillingMeSoftly/.env`). Do not expose it to the internet.

## Configuration

Settings come from environment variables or from `~/BillingMeSoftly/.env` (real environment variables take precedence).

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model used for OCR |
| `BILLING_DATA_DIR` | `~/BillingMeSoftly` | Where `receipts.db` and `uploads/` are stored |
| `ONEDRIVE_IMPORT_DIR` | *(empty)* | Default shared place for the folder import, used until another one is saved on the **Postavke** page (*Zajedničko mjesto za uvoz*) |
| `MOBILE_EXPORT_DIR` | *(empty)* | Existing folder for `Racuni.html`, a self-contained HTML report of all receipts, readable on any device. Refreshed after each upload or folder import is reviewed and by the **Izvoz** button (empty = off). Used until a folder and report name are saved on the **Postavke** page |
| `GEMINI_IMAGES_PER_REQUEST` | `5` | Images sent per Gemini request |
| `GEMINI_REQUESTS_PER_MINUTE` | `2` | Client-side rate limit |
| `GEMINI_MAX_PARALLEL` | `1` | Parallel Gemini requests (1 = one after another) |
| `MAX_UPLOAD_FILES` | `100` | Maximum files per upload |
| `BMS_PORT` | `5000` | Port the launcher (`start.py`) starts the server on |
| `BMS_HOST` | `0.0.0.0` | Address the launcher's server listens on; `127.0.0.1` = this computer only |
| `BMS_RUNTIME_DIR` | `~/billing_me_softly_runtime` | Folder the launcher copies the app to and runs it from (real environment variable only, not `.env`) |

More detail, including background running on Windows and Linux and moving data between machines, is in [INSTALL.md](INSTALL.md).

## How it works

```
photo -> EXIF fix and resize -> Gemini Vision (up to 5 images per request)
      -> JSON parse and auto-repair -> review form -> SQLite (receipts + receipt_items)
```

The whole app is one Flask file, [receipt_ocr.py](receipt_ocr.py), plus [config.py](config.py); [start.py](start.py) is the launcher that installs and starts it. HTML, CSS and JS are inline templates, so there is nothing to build. Receipt images stay as files in `uploads/`; all parsed data lives in the database.

## Privacy

Your data is stored locally. The one exception: receipt images are sent to Google's Gemini API for recognition, so they are subject to Google's terms for that API. Don't upload documents you wouldn't want processed that way.

## Expense categories

On first start the app opens a short wizard: pick a starting set, then rename, add, remove, reorder and re-describe categories and choose their icons. You can change them later under **Postavke → Kategorije troškova**; renaming a category also renames it on every saved item, and items of a removed category move to *Ostalo*.

Starting sets: the recommended 19 (Namirnice, Kava/piće/duhan, Dom i kućanstvo, Ljubimci, Zdravlje, Odjeća i obuća, Djeca i obrazovanje, Sport i rekreacija, Prijevoz, Osiguranje, Telekom i pretplate, Struja, Voda, Plin, Odvoz otpada, Komunalna naknada, Naknada za vode, Slobodno vrijeme, Ostalo), a basic 8 with utilities merged, or an empty list.

Each category has a description, shown as a tooltip in the UI and sent to Gemini to guide classification: the more specific it is, the better items are sorted.

## Contributing

Issues and pull requests are welcome. There is no test suite yet, so please describe how you verified a change.

## License

[MIT](LICENSE)
