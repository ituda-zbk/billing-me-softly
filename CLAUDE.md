# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Project

Receipt OCR and expense tracker. Google Gemini Vision reads receipt photos (items, categories, prices, date, total); the user reviews every receipt in a Flask web UI before it is saved to SQLite. All UI text and OCR prompts are in Croatian. Amounts dated before 2023 are kuna, later ones EUR (there is no currency column; `currency_for()` / `_currency_for_date()` decides by date).

## Running

```bash
python start.py                                        # launcher (also start.bat / start.command / start.sh): copies the app to ~/billing_me_softly_runtime, first run sets up .venv + requirements + key there, then every run starts the server in the background and opens the browser; --stop, --status, --port
python bootstrap.py                                    # once: creates ~/BillingMeSoftly/, installs requirements.txt, asks for GEMINI_API_KEY
python receipt_ocr.py --serve --host 0.0.0.0 --port 5000
python receipt_ocr.py /path/to/receipt.jpg             # single image via CLI, saved straight to the DB
```

Settings come from real environment variables or `~/BillingMeSoftly/.env` (loaded in `config.py` with `override=False`, so a real env var always wins). Required: `GEMINI_API_KEY`. Optional ones and their defaults are in `config.py` and INSTALL.md.

**Model choice (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`).** `gemini-2.5-flash` encodes each image as only ~258 tokens and badly misreads long receipts once a request carries 2+ images (a 43-item Lidl receipt: 41/43 correct alone, 11–17/43 in a batch); 3.x models use ~1064 tokens per image and read the same batch correctly. `_gemini_generation_config()` picks the `generationConfig` per model: 2.x and exactly `gemini-3.5-flash` get `temperature: 0.2` + `thinkingBudget: 0`, every other model `thinkingLevel: "minimal"` and no `temperature` (the old settings made `gemini-3.5-flash-lite` return 400). Google's docs say `gemini-3.8-flash` doesn't support `minimal`, so it would need its own branch.

## Layout

- `receipt_ocr.py` (~8,300 lines): the whole app. Roughly: prompts and category presets → DB → image helpers → JSON parsing → Gemini client → batch pipeline → OneDrive/settings → `create_app()` routes → icons and inline templates → date helpers → HTML report export → CLI `main()`.
- `config.py`: constants and env-var defaults. `DATA_DIR` = `~/BillingMeSoftly` (override `BILLING_DATA_DIR`); `UPLOAD_DIR` and the DB live under it, never in the repo.
- `start.py` (stdlib only, must run before any dependency is installed): the app runs from a runtime folder, `~/billing_me_softly_runtime` (`BMS_RUNTIME_DIR`), never from the checkout. `sync_runtime()` copies `RUNTIME_REQUIRED_FILES` / `RUNTIME_OPTIONAL_FILES` that differ (atomic replace) and records the source folder in `source.txt`, so start.py run from the runtime folder still syncs from it; if the server is already running, new files apply only after `--stop` + start. A new app file that must ship has to be added to those lists. `.venv/` is in the runtime folder, requirements re-installed when the sha256 of `requirements.txt` differs from `.venv/requirements.sha256`, server started detached (Windows `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP`, POSIX new session) with output to `DATA_DIR/logs/server.log`, pid in `DATA_DIR/server.pid`. "Already running" = `/manifest.webmanifest` answers with `name` "Billing me softly"; keep that route reachable before category setup. `BMS_PORT` / `BMS_HOST` from env or `.env`; if the port is taken (HTTP answer from another app, or not bindable) and wasn't given explicitly (`--port` / real env var), `find_free_port()` picks the next one and `save_dotenv_value()` stores it as `BMS_PORT` in `.env` (macOS AirPlay holds 5000). On Linux with a desktop session, `ensure_linux_menu_entry()` writes `~/.local/share/applications/billing-me-softly.desktop` (runs the runtime `start.command` in a terminal; icon fetched from `/icon-192.png`). Postavke shows "Pristup s drugih uređaja" (LAN URL via `lan_address()` in receipt_ocr.py, or a notice when bound to 127.0.0.1 via `create_app(bind_host=…)`, or offline). The browser opens `app_url()`: the LAN address from `lan_address()` (UDP connect to TEST-NET 192.0.2.1, no packet sent; loopback/link-local/no route = none) when listening on all interfaces, else `http://localhost:<port>/`. Plain HTTP: the Flask server has no TLS. `start.bat` is ASCII with CRLF and prefers `py -3` over `python` (the WindowsApps `python` is a Store stub).
- `bootstrap.py`, `requirements.txt` (`flask`, `werkzeug`, `pillow`, `pillow-heif`, `requests`, `python-dotenv`).
- `docs/screenshots/`: README images, made from a fictional demo database (never real receipts). Regenerate the same way if the UI changes.
- Not in git (see `.gitignore`): `backups/` (local code/DB backups) and `HANDOFF.md` (local notes naming paths and testers). The repo is public: never commit either.

## Data flow

Upload (`/upload`) or folder/OneDrive import (`/import_onedrive`) → sha256 of the **raw** bytes → duplicate check → background batch → `prepare_image_for_gemini()` (EXIF rotation, HEIC/TIFF → JPEG, shrink **in place** to `_GEMINI_IMAGE_MAX_SIZE`) → Gemini → JSON parse/repair → `ReceiptData` → review form → `save_receipt_to_db()`.

- **Duplicates are exact-hash only.** The hash must be taken before any normalize/convert/resize touches the file. The browser hashes the original before shrinking it and sends it as `image_sha256`; `_client_hash_or_none()` accepts it only if it is valid hex and the counts match. Byte-identical files never reach Gemini; they are listed on `/batch/<id>` as "Preskočeno — već postoji". There is no fuzzy "same receipt, different photo" matching.
- **Batches.** `_start_batch_or_redirect()` always redirects to `/batch/<id>` (even when every file was a duplicate: then the batch is finished at once, no thread). `process_images_batch()` groups jobs into chunks of `GEMINI_IMAGES_PER_REQUEST` and sends each chunk as ONE request (the free daily quota counts requests, not images), but reports status per image via `on_status`. A daily-quota 429 (`GeminiDailyQuotaExceeded`) stops the remaining chunks. Batch state is in memory (`_upload_batches`, 2 h TTL) and is lost on restart; open review forms survive because they post their own payload.
- **One bad image must not fail the chunk.** `process_image_chunk()` checks each image with `_validate_image_readable()` and drops a broken one as an error for that index only. `call_gemini_vision_batch_parser()` maps every result to its `index`; a missing, duplicated or out-of-range index becomes `None` and is **never** saved as a result.
- **Failed images are removed** from `uploads/` by `_remove_unprocessed_uploads()`; originals in the import folder stay so the import can be retried.
- **Review flow.** The first processed receipt is shown with the rest as `pending_payloads` (JSON in the form). Save (`/receipt/save_new`) or discard (`/receipt/discard_new`) moves to the next one. All DETAIL_TEMPLATE rendering goes through `_render_detail()`. Saving a new receipt and editing a saved one enforce the same required fields in `_validate_receipt_payload()`: date (not in the future), total, at least one item, and per item description, an active category and total price. The form marks them with `*` and `required` (an item without a valid category gets an empty "— kategorija * —" option, never a silent first category). After that, if the item sum and total differ by more than `TOTAL_TOLERANCE`, saving stops with a warning (`_sum_mismatch_message()`, "Σ 46,71 ≠ ukupno 46,19"); "Spremi svejedno" resubmits with `accept_mismatch=1`. The browser shows the same warning before submitting; the server check is the one that counts. After a successful save the image is shrunk to `DEFAULT_RESIZE_MAX` and the import original is deleted via `_delete_onedrive_source()` (also on discard and on duplicate-skip, so a resolved file is never imported again).
- **Image lifecycle in `uploads/`:** browser-shrunk upload (`CLIENT_RESIZE_FACTOR`, min `CLIENT_RESIZE_MIN_SHORT_SIDE` px short side) → Gemini size (1400×2600) → stored size (800×1800) after save.

## Gemini client and parsing — rules

- `_post_gemini_generate_content()` is the shared POST with 429 retry and daily-quota detection (`_classify_429()`); `_reserve_gemini_request_slot()` is the sliding-window rate limit (cost is per request, not per image).
- `_extract_model_text()` joins the text of **all** `parts` of the first candidate (skipping `"thought": true`). Gemini 3.x splits one JSON reply across several parts; reading only `parts[0]` gave truncated JSON. Never go back to `parts[0]`.
- `parse_llm_json(text, key='"items"')` tries plain JSON, then repair (code fences, text around the object, trailing commas), then `_truncate_broken_items_array()` cuts the last half-written element of `key`. Batch replies use `key='"receipts"'`; the truncation is depth-aware because each receipt has its own nested `"items"`.
- Output-token caps: `_GEMINI_MAX_OUTPUT_TOKENS` (8192, single image) and `_gemini_batch_max_output_tokens(n)` = `min(MAX_NEW_TOKENS, max(8192, 4000 * n))`. Replies cost ~68 tokens per **item**; the old 4096 cap for 5 images stopped at `MAX_TOKENS` after the first long receipt.
- **Dates.** The prompt asks the model to copy every date on the receipt literally into `date_candidates` (receipts often print the same day twice, e.g. `14.09.26` and a terminal slip `26/09/14` = YY/MM/DD). `_resolve_receipt_date()` picks by voting over `_date_interpretations()`; future dates are rejected and the model's own `"date"` is only a fallback/tie-break. Reason: without thinking, the model copies both dates correctly but misreads them (year ↔ day). Never put sample dates from a real receipt into the prompt (the model copies them). All date parsing elsewhere goes through `_parse_date()`.
- The batch prompt goes through `str.format()`, so `_GEMINI_DATE_RULES` and category descriptions must not contain `{` or `}`.

## Database

`init_db()` creates three tables (`categories` is described under Categories) and runs idempotent migrations on every start:

- `receipts`: `image_path` (unique), `language`, `total`, `items_sum`, `date` (`YYYY-MM-DD`), `time`, `warranty`, `image_hash` (indexed), timestamps.
- `receipt_items`: one row per item, `receipt_id` FK with `ON DELETE CASCADE`, `position`, `description`, `category`, `quantity`, `unit_price`, `total_price`.

No JSON blob is stored: `fetch_receipt_payload()` rebuilds the `{image, language, items, ...}` dict the templates use, and `save_receipt_to_db()` / `update_receipt_record()` split it back into rows (`_replace_receipt_items()` deletes and reinserts). Migrations: `_migrate_legacy_data_json()` (old `data_json` column), `_migrate_category_names()`, `_repair_manual_placeholders()` (older code saved `manual://<id>` as an absolute path `…/manual:/<id>`).

**Placeholders.** Receipts without an image store a label, not a path: `manual://<id>` (manual entry) or `excel://…` (1,100+ imported historical rows). Test with `_is_placeholder()`; never pass a label through `os.path.abspath()`.

**Startup (default `--db-path` only):** `_migrate_legacy_repo_data()` moves an old repo-root `receipts.db`/`uploads/` into `DATA_DIR`; `_repair_broken_image_paths()` repoints any `image_path` that doesn't exist to the same file name in `UPLOAD_DIR`, which is what makes copying `receipts.db` + `uploads/` between machines/OSes work.

**Deleting files.** Paths arrive from forms, so deletion is limited: images only inside `UPLOAD_DIR`, import originals only inside the configured import folders (`_is_inside()`, `_allowed_source_dirs()`, `_safe_remove()`). The app has no login; anyone who can reach the port can use it, including a connected OneDrive.

## Categories

Categories are **data**, set by the user: table `categories` (`name` PK, `position`, `description`, `icon` = key into `CATEGORY_ICON_LIBRARY`). Active ones live in module-level `CATEGORIES` / `CATEGORY_NAMES` / `CATEGORY_DESCRIPTIONS` / `CATEGORY_ICON_KEYS` / `CATEGORY_ICONS` / `CATEGORY_ICON_SVG`, filled by `set_active_categories()`, which mutates them **in place** (Jinja globals hold the same objects; never rebind them). From them come the prompts (`gemini_vision_prompt()`, `gemini_batch_prompt(n)`, built per request), dashboard row order, the form's `<select>`, tooltips and the HTML report export.

- **First run.** `init_db()` → `_seed_categories_for_existing_data()` (a DB that has items but no `categories` rows predates the wizard and gets `DEFAULT_CATEGORIES`, so existing users never see the wizard) → `_activate_categories()` (empty table = `DEFAULT_CATEGORIES` in memory only, e.g. for the CLI). In the web app, `require_category_setup` (`before_request`) redirects everything except icons/manifest/sw to `/setup/categories` until the table has rows.
- **Wizard** (`/setup/categories`, `CATEGORY_WIZARD_TEMPLATE`): first run = preset (`CATEGORY_PRESETS`: recommended 19, basic 8, empty) → edit → review; later, from Postavke = edit → review starting from the current list. Rows carry `original` (the existing name they came from); `parse_category_wizard()` validates and derives renames/removals, `save_categories()` rewrites `receipt_items` in one transaction (renames via temporary names so swaps work; removed → `Ostalo`).
- **`FALLBACK_CATEGORY` ("Ostalo")** always exists, is always last and cannot be renamed or removed: the dashboard, year chart and uncategorised items rely on it.
- Names must not contain `{ } | "`, descriptions not `{ }` (batch prompt goes through `str.format()`; `|` and `"` delimit the enum in the JSON schema).
- Prompt example lines that name specific categories (`_GEMINI_CATEGORY_EXAMPLE_RULES`) are included only when all those categories are active; with the recommended set the prompt is unchanged from before the wizard.
- `LEGACY_CATEGORY_RENAMES` (2026-10 rename) still runs on start and in `normalize_category()`, but only when the new name is active and the old name is not (a user may create a category called "Hrana" again).
- Icon keys in `CATEGORY_ICON_LIBRARY` are stored in the DB: add new icons freely, never rename a key.

## Routes

`/` dashboard (filters incl. `item_search`, year chart, category × month table), `/category_items`, `/upload`, `/import_onedrive`, `/batch/<id>` (+ `status.json`, `review`), `/receipt/save_new`, `/receipt/discard_new`, `/receipt/<id>` (view/edit), `/receipt/<id>/delete`, `/receipt/<id>/attach_image`, `/receipt/<id>/image`, `/preview_image`, `/rotate_image_action`, `/setup/categories` (wizard), `/settings` (+ `export`, `local`, `onedrive/*`), `/export_mobile`, PWA (`/manifest.webmanifest`, `/sw.js`, `/icon-<size>.png`, `/favicon.*`).

## Frontend

All HTML/CSS/JS is inline in Jinja template strings (`INDEX_TEMPLATE`, `DETAIL_TEMPLATE`, `CATEGORY_ITEMS_TEMPLATE`, `SETTINGS_TEMPLATE`, `CATEGORY_WIZARD_TEMPLATE`, `BATCH_STATUS_TEMPLATE`), built by concatenating shared pieces. Every template's `<head>` takes `FONT_LINKS`, `ICON_LINKS` and `MOBILE_HEAD` (viewport, manifest, service worker, `CLIENT_RESIZE_JS`), and its CSS starts from `BASE_STYLE` (the "Ledger & Ink" design: CSS variables `--paper`/`--ink`/`--stamp`, IBM Plex Mono for numbers, `.button-primary/-secondary/-onbar`, ledger zebra tables, `.warranty-pill`). New pages reuse these instead of a parallel style, and put the logo in `.topbar-brand`.

- **Mobile breakpoint is 600 px.** `.only-mobile` / `.only-desktop` hold two layouts in one template; tap targets ≥44 px; inputs `font-size: 16px` (else iOS zooms). Check every template change on desktop too: the view above 600 px must not change.
- File inputs are hidden with `.visually-hidden` inside a `<label>` (iOS won't open a `display:none` input) and auto-submit through `window.bmsSubmitUpload()`, which shrinks the image in the browser and falls back to the original on any error.
- Global CSS sets `label { flex-direction: column }`; override it locally where a label must be inline (see `.yc-select`).
- Date fields with a calendar: start the template with `DATE_FIELD_MACRO`, call `{{ date_field(name, value, placeholder, id) }}` and add `DATE_PICKER_JS` before `</body>` (used by the receipt form and the dashboard date filters).
- Larger scripts go in `{% raw %}` blocks; pass data with `<script type="application/json">…|tojson`. JS regexes inside non-raw Python strings must double their backslashes (`\\d`), or newer Python warns and will later fail.
- **Year chart** (`build_year_chart()` → JSON, drawn by plain JS): Ukupno / Po kategorijama (each month's own top 5 stacked, the rest incl. "Ostalo" in grey) / one category; choice kept in `localStorage`. Stacked colours are by **rank within the month**, not by category, so there is no legend; the tooltip names them (the user's deliberate choice). The chart's average divides by months with data, the table's by 12.
- UI text names neither the AI provider (Gemini may be swapped for another API) nor "mobitel" for the report.
- PWA install and Android "Share → Računi" (`share_target` → `POST /upload`) need HTTPS; iOS "Add to Home Screen" works over plain HTTP on the LAN.

## Network place and HTML report export

- **Import source** (`/settings` under "Mjesto za uvoz", stored in `DATA_DIR/network_import.json`, mode 600; without it `ONEDRIVE_IMPORT_DIR` applies): `local` = a folder (path cleaned by `to_local_path()`: quotes stripped, `~` expanded), or `onedrive` = a OneDrive cloud folder via Microsoft Graph with plain `requests`. Cloud needs the user's own Entra app registration (public client, delegated `Files.ReadWrite` + `offline_access`); sign-in is device-code flow, so it works from a phone over the LAN IP. Refresh token in `DATA_DIR/onedrive_token.json` (600). Cloud imports use `source_path = onedrive://<item id>`, and resolving them sends a Graph `DELETE` (item goes to the OneDrive recycle bin).
- **HTML report export** (`export_receipts_html()`, `MOBILE_EXPORT_TEMPLATE`, a raw string, not Jinja): one self-contained HTML report with all data as JSON, written atomically, readable on any device (the UI never calls it a phone report; code names still say "mobile"). Location is set on `/settings` under "Mjesto za izvoz izvještaja" (folder + editable report name, default `Racuni.html`), stored in `DATA_DIR/mobile_export.json` (mode 600, `load_export_settings()` / `save_export_settings()`, POST `/settings/export`). It is a separate file from `network_import.json` because `load_network_settings()` keeps only the fields it knows. Until something is saved, `MOBILE_EXPORT_DIR` (env var; empty = off) and `MOBILE_EXPORT_FILENAME` apply; once saved, the file wins, including "off". `_clean_export_filename()` adds `.html` and rejects path separators, characters Windows forbids and reserved names. Never put a personal path in `config.py` (the repo is public). Refreshed when the last receipt of a review run is saved or discarded, by the **Izvoz** button and by "Spremi i izvezi sada"; an export error is shown on the page and never fails a save. The folder is never created by the app.

## Notes

- No test suite and no linter. Test through the web UI or CLI; a database copy plus a stubbed `_post_gemini_generate_content` avoids spending quota.
- `prepare_image_for_gemini()` changes the file in place: copy an image before testing with it.
- Users run the app natively on Windows, macOS or Linux, never in WSL (development happens in WSL; test Windows behaviour via `powershell.exe`). Paths from forms and saved settings go through `to_local_path()` (strip quotes, expand `~`), no cross-OS conversion. Path help and placeholders on Postavke come from `path_help` / `path_example()` per OS (`IS_WINDOWS`, `IS_MACOS`). `main()` and `start.py` reconfigure stdout/stderr to UTF-8 (`č`/`ć` aren't in Windows-1252, so redirected output would otherwise crash).
- `README.md` is the public GitHub page.
