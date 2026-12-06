# Installation and running

## Prerequisites

- Linux, macOS or Windows (OS-agnostic: the same commands everywhere)
- Python 3.10+
- A Google Gemini API key ([generativelanguage.googleapis.com](https://ai.google.dev/))

The app's interface is in Croatian. Where this guide names a screen or button, the Croatian label is given as it appears in the app, with a translation in parentheses.

## Launcher (recommended)

The steps are the same on Windows, Linux and macOS; only the file you click differs:

- Windows: double-click `start.bat`
- macOS: double-click `start.command`
- Linux: `./start.sh` (the first run adds *Billing me softly* to the application menu, `~/.local/share/applications`, so after that a click in the menu is enough)
- anywhere: `python start.py` (`python3` on Linux/macOS)

If the app was downloaded as a ZIP (not with `git clone`), the system may block the first double-click because the files came from the internet: on Windows, SmartScreen → **More info → Run anyway**; on macOS, try to open `start.command` once, then **System Settings → Privacy & Security → Open Anyway**.

The app runs from its own folder, `~/billing_me_softly_runtime` (on Windows `C:\Users\<name>\billing_me_softly_runtime`; change it with `BMS_RUNTIME_DIR`), not from the folder it was downloaded to: every start copies the app files that have changed (e.g. after `git pull`) into that folder. The launchers are copied there too, so the app can also be started from there; it then takes changes from the remembered source folder (`source.txt`). Data stays in `~/BillingMeSoftly`.

The first run puts a **Billing me softly** shortcut with the app icon on the desktop (Windows `.lnk`, macOS `.command`, Linux `.desktop`), only once: a deleted shortcut is not recreated (marker `desktop-shortcut.done` in the runtime folder; delete it to get a new shortcut).

The first run sets up the environment: a private Python environment in `~/billing_me_softly_runtime/.venv` (the system Python is left untouched; on Debian/Ubuntu this needs the `python3-venv` package), the dependencies from `requirements.txt`, the data directory and `GEMINI_API_KEY` (asked once, saved to `~/BillingMeSoftly/.env`). Every run then starts the server in the background (the window can be closed) and opens the app in the browser at the computer's network address (e.g. `http://192.168.1.21:5000/`; the same address works from a phone on the same network); without a network (or with `--host 127.0.0.1`) at `http://localhost:5000/`. If the app is already running, it only opens the browser.

| Command | Description |
|--------|------|
| `python start.py --stop` | Stop the server started by the launcher |
| `python start.py --status` | Check whether the server is running |
| `python start.py --no-browser` | Start without opening the browser |
| `python start.py --port 5001` | Use another port; permanently: `BMS_PORT=5001` in the environment or `.env` |
| `python start.py --host 127.0.0.1` | This computer only (no access from a phone); permanently: `BMS_HOST` |

If port 5000 is used by another program (on macOS, AirPlay Receiver holds it), the launcher takes the first free port (5001, 5002, ...) and remembers it as `BMS_PORT` in `~/BillingMeSoftly/.env`, so the address stays the same. An explicitly given port (`--port` or a real `BMS_PORT` environment variable) is never changed.

Server log: `~/BillingMeSoftly/logs/server.log` (above 5 MB it is moved to `server.log.1`). After `git pull`, stop the server (`--stop`) and start it again; dependencies are reinstalled only if `requirements.txt` has changed.

### Access from a phone

The address for a phone, tablet or another computer on the same network is printed by the launcher and is also shown in the app under **Postavke → Pristup s drugih uređaja** (Settings → Access from other devices). If it doesn't open on the phone, the computer's firewall is blocking the port:

- **Windows:** when Windows asks whether Python may communicate on networks, allow **private networks**, and the Wi-Fi network must be set as *private* (Settings → Network & internet → Wi-Fi → the network → Network profile type). If the prompt was declined: *Windows Security → Firewall & network protection → Allow an app through firewall* → `python.exe` from `billing_me_softly_runtime\.venv`.
- **macOS:** if the firewall is on, allow Python incoming connections when asked (System Settings → Network → Firewall → Options).
- **Linux:** `ufw`: `sudo ufw allow 5000/tcp`; `firewalld`: `sudo firewall-cmd --add-port=5000/tcp --permanent && sudo firewall-cmd --reload` (with your own port if it isn't 5000).

## Setting up the environment without the launcher (once per computer)

```bash
python bootstrap.py
```

This:
- creates the data directory in the user's home folder (`~/BillingMeSoftly/`: on Windows `C:\Users\<name>\BillingMeSoftly\`, on Linux/macOS `~/BillingMeSoftly/`) (the app creates the `uploads/` subdirectory itself when needed)
- installs the dependencies from `requirements.txt`
- if `GEMINI_API_KEY` is not set yet (neither as an environment variable nor in `.env`), asks for it and saves it to `~/BillingMeSoftly/.env`

The directory can be changed by setting `BILLING_DATA_DIR` before running `bootstrap.py`/`receipt_ocr.py`.

### Installing dependencies manually (alternative)

```bash
pip install -r requirements.txt
```

## Configuration

### Required environment variables

| Variable | Description |
|-----------|------|
| `GEMINI_API_KEY` | API key for Google Gemini Vision |

It can be set as a real environment variable (the method differs by OS: `export` in `~/.bashrc` on Linux/macOS, `setx` / System Properties on Windows), or, more simply and the same way on every OS, written once into `~/BillingMeSoftly/.env` (`bootstrap.py` does this automatically). A real environment variable always takes precedence over the `.env` file.

### Optional environment variables

| Variable | Default | Description |
|-----------|-------------------|------|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model used for OCR parsing |
| `GEMINI_MAX_PARALLEL` | `1` | Number of parallel calls to the Gemini API (sequential processing by default) |
| `GEMINI_REQUESTS_PER_MINUTE` | `2` | Maximum number of requests per minute (sliding window, 60 s) |
| `GEMINI_MAX_429_RETRIES` | `4` | Number of retries on a rate limit (429) |
| `GEMINI_IMAGES_PER_REQUEST` | `5` | How many images go into one Gemini request (the daily quota counts requests, not images) |
| `MAX_UPLOAD_FILES` | `100` | Maximum number of images per upload or per import from the shared location |
| `ONEDRIVE_IMPORT_DIR` | *(empty)* | Path to a OneDrive folder for bulk receipt import (e.g. `C:\Users\<name>\OneDrive\...` on Windows, or the path to a locally synced folder on Linux/macOS); applies until something else is saved under **Postavke → Zajedničko mjesto za uvoz** (Settings → Shared import location) |
| `MOBILE_EXPORT_DIR` | *(empty)* | An existing folder for `Racuni.html`, an HTML report of all receipts that can be read on any device. It is refreshed when the last receipt of an upload has been reviewed and by the **Izvoz** (Export) button (empty = off). Applies until a folder and report name are saved under **Postavke → Mjesto za izvoz izvještaja** (Settings → Report export location) |
| `BILLING_DATA_DIR` | `~/BillingMeSoftly` | Where `receipts.db` and `uploads/` are stored; change it only if the default location in the home folder doesn't suit you |
| `BMS_PORT` | `5000` | Port on which the launcher (`start.py`) starts the server |
| `BMS_HOST` | `0.0.0.0` | Address the launcher's server listens on; `127.0.0.1` = this computer only (no access from a phone) |
| `BMS_RUNTIME_DIR` | `~/billing_me_softly_runtime` | Folder the launcher copies the app into and runs it from (real environment variable only, not `.env`) |

### Configuration parameters (`config.py`)

| Parameter | Default | Description |
|-----------|-------------------|------|
| `MAX_NEW_TOKENS` | `32768` | Upper limit on the tokens Gemini generates in one reply (actual limit: 8192 for a single image, 4000 per image for a batch) |
| `TOTAL_TOLERANCE` | `0.05` | Allowed difference (EUR) between the sum of the items and the total |
| `DEFAULT_RESIZE_MAX` | `(800, 1800)` | Maximum width and height of a stored image (applied when the receipt is saved) |
| `CLIENT_RESIZE_FACTOR` | `0.50` | Before uploading, the browser shrinks the image to this fraction of its width and height |
| `CLIENT_RESIZE_MIN_SHORT_SIDE` | `750` | The short side of the shrunk image never goes below this (px) |
| `DEFAULT_LANG` | `hrv` | Default OCR language |

## Running

### Web server (the main way to use the app)

```bash
python receipt_ocr.py --serve --host 0.0.0.0 --port 5000
```

(Use `python` on Windows, usually `python3` on Linux/macOS, depending on the installation.)

The app is available at `http://localhost:5000`. When several images are uploaded at once (Browse or OneDrive import), processing runs in the background: the browser immediately redirects to a live status page (`/batch/<id>`) that shows progress for each image (waiting / processing / done / error) and moves on to the review form by itself as soon as the batch is finished.

### Processing a single image (CLI)

```bash
python receipt_ocr.py /path/to/image.jpg
```

### All CLI options

```bash
python receipt_ocr.py --help
```

| Option | Description |
|--------|------|
| `image_path` | Path to a receipt image (for CLI processing) |
| `--lang` | Receipt language (default: `hrv`) |
| `--db-path` | Path to the SQLite database (default: `~/BillingMeSoftly/receipts.db`) |
| `--serve` | Start the web server |
| `--host` | Web server address (default: `0.0.0.0`) |
| `--port` | Web server port (default: `5000`) |

### Running in the background

The simplest way is the launcher (see [Launcher](#launcher-recommended)): the server runs in the background and `python start.py --stop` stops it. Without the launcher:

Linux/macOS (tmux):

```bash
tmux new-session -d -s services "python3 receipt_ocr.py --serve"
```

Windows (PowerShell, in the background):

```powershell
Start-Process python -ArgumentList "receipt_ocr.py --serve" -WindowStyle Hidden
```

## Database and data

The SQLite database (`receipts.db`) and `uploads/` are created automatically on first start, in `~/BillingMeSoftly/` (or `BILLING_DATA_DIR` if set). No manual initialisation is needed.

### Moving data to another computer / another OS

To move (e.g. Linux → Windows), copy `receipts.db` and the whole `uploads/` folder together into the new computer's data directory (`~/BillingMeSoftly/`). The database remembers the absolute image paths from the old computer, but the app repairs them automatically on every start: for each receipt whose image isn't found at the stored path, it looks for a file with the same name in `uploads/` and rewrites the path. No manual work is needed; just make sure both the database and all the images are copied.

### Broken images

If an uploaded image arrives empty or damaged (e.g. 0 bytes), the app skips it with a clear message for that one image; the other images from the same upload are processed normally.

### Upgrading from an older version

If `receipts.db`/`uploads/` already existed in the repository root on this computer (the older way of working, before the OS-agnostic update), the app moves them to `~/BillingMeSoftly/` automatically on the next start: once, without losing data.

## Supported image formats

PNG, JPG, JPEG, WebP, HEIC, TIF, TIFF: converted automatically to a format compatible with the Gemini API. HEIC support comes from `pillow-heif` (installed via `requirements.txt`).
