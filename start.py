#!/usr/bin/env python3
"""
Pokretač aplikacije (Windows, Linux, macOS; samo standardna biblioteka).

Aplikacija se pokreće iz vlastitog foldera ~/billing_me_softly_runtime
(ili BMS_RUNTIME_DIR), ne iz foldera u koji je preuzeta (git clone / zip):
svako pokretanje u taj folder kopira datoteke aplikacije koje su se
promijenile (npr. nakon git pull). Podaci ostaju u ~/BillingMeSoftly.

Prvo pokretanje (priprema okruženja, jednom):
  - privatno Python okruženje u <runtime>/.venv (ne dira sistemski Python;
    na Linuxu sistemski pip ionako odbija instalaciju, PEP 668)
  - ovisnosti iz requirements.txt (ponovno samo kad se requirements.txt promijeni)
  - data direktorij (~/BillingMeSoftly ili BILLING_DATA_DIR) i GEMINI_API_KEY u .env

Svako pokretanje:
  - ako aplikacija već radi, samo otvori preglednik
  - inače pokreni server u pozadini (log u <data>/logs/server.log), pričekaj da
    odgovori i otvori preglednik na adresi računala u lokalnoj mreži
    (npr. http://192.168.1.21:5000/, ista adresa radi i s mobitela), a bez
    mreže na http://localhost:<port>/

Korištenje:
  python start.py               pripremi (ako treba), pokreni, otvori preglednik
  python start.py --stop        zaustavi server pokrenut ovim pokretačem
  python start.py --status      radi li server
  python start.py --no-browser  pokreni bez otvaranja preglednika
  python start.py --port 5001   drugi port (ili BMS_PORT u okruženju / .env)

Ako je zadani port 5000 zauzet (na macOS-u ga drži AirPlay Receiver), pokretač
uzme prvi slobodni (5001, 5002, ...) i zapamti ga kao BMS_PORT u .env, da
adresa za mobitel ostane ista. Na Linuxu s grafičkim sučeljem doda aplikaciju
u izbornik aplikacija (~/.local/share/applications).

Pri prvom pokretanju (samo jednom; oznaka u <runtime>/desktop-shortcut.done)
na radnu površinu stavi prečac "Billing me softly" s ikonom aplikacije
(favicon iz receipt_ocr.py): na Windowsu .lnk, na macOS-u .command, na
Linuxu .desktop. Obrisani prečac se ne vraća.

Na Windowsu dvoklik na start.bat, na macOS-u start.command, na Linuxu ./start.sh.
"""

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

MIN_PYTHON = (3, 10)
APP_NAME = "Billing me softly"  # mora odgovarati "name" u /manifest.webmanifest
DEFAULT_PORT = 5000
DEFAULT_HOST = "0.0.0.0"  # dostupno i s mobitela u lokalnoj mreži, kao do sada
READY_TIMEOUT_SECONDS = 60
LOG_MAX_BYTES = 5 * 1024 * 1024

IS_WINDOWS = os.name == "nt"
SCRIPT_DIR = Path(__file__).resolve().parent


def _runtime_dir() -> Path:
    override = os.environ.get("BMS_RUNTIME_DIR")
    return Path(override).expanduser() if override else Path.home() / "billing_me_softly_runtime"


# Aplikacija radi iz runtime foldera; SCRIPT_DIR je odakle je ovaj start.py
# pokrenut (izvorni folder, ili sam runtime folder).
APP_DIR = _runtime_dir()
# Datoteke koje čine aplikaciju u runtime folderu (obavezne + pokretači, da se
# aplikacija može pokretati i izravno iz runtime foldera).
RUNTIME_REQUIRED_FILES = ("receipt_ocr.py", "config.py", "requirements.txt", "start.py")
# TornReceipt.png: izvor većih ikona aplikacije (PWA); bez njega se koristi 128 px favicon.
RUNTIME_OPTIONAL_FILES = ("start.bat", "start.sh", "start.command", "LICENSE", "TornReceipt.png")
# Runtime folder pamti izvorni folder, pa start.py pokrenut iz runtime foldera
# i dalje preuzima promjene (npr. nakon git pull u izvornom folderu).
SOURCE_RECORD = APP_DIR / "source.txt"
VENV_DIR = APP_DIR / ".venv"
REQUIREMENTS = APP_DIR / "requirements.txt"
REQUIREMENTS_STAMP = VENV_DIR / "requirements.sha256"


def say(message: str) -> None:
    print(f"[Billing me softly] {message}", flush=True)


class LauncherError(RuntimeError):
    """Greška s porukom za korisnika."""


# --- Putanje i postavke -----------------------------------------------------

def data_dir() -> Path:
    override = os.environ.get("BILLING_DATA_DIR")
    return Path(override) if override else Path.home() / "BillingMeSoftly"


def read_dotenv(path: Path) -> dict:
    """Jednostavno KEY=VALUE čitanje .env (pokretač ne smije ovisiti o python-dotenv)."""
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def save_dotenv_value(key: str, value: str) -> Path:
    """Upiši ili zamijeni KEY=VALUE u <data>/.env (ostali redovi ostaju)."""
    path = data_dir() / ".env"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    out, replaced = [], False
    for line in lines:
        if "=" in line and line.split("=", 1)[0].strip() == key:
            out.append(f"{key}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    if not IS_WINDOWS:
        path.chmod(0o600)
    return path


def setting(name: str, default: str) -> str:
    """Prava env varijabla ima prednost pred .env (isto kao config.py)."""
    return os.environ.get(name) or read_dotenv(data_dir() / ".env").get(name) or default


def venv_python() -> Path:
    if IS_WINDOWS:
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def pid_file() -> Path:
    return data_dir() / "server.pid"


def log_file() -> Path:
    return data_dir() / "logs" / "server.log"


# --- Priprema okruženja -------------------------------------------------------

def ensure_python_version() -> None:
    if sys.version_info < MIN_PYTHON:
        raise LauncherError(
            f"Potreban je Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} ili noviji "
            f"(pokrenut je {sys.version.split()[0]}). Preuzmi ga s https://www.python.org/downloads/"
        )


def ensure_venv() -> None:
    if venv_python().exists():
        return
    say(f"Prvo pokretanje: pripremam Python okruženje u {VENV_DIR} ...")
    result = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)])
    if result.returncode != 0 or not venv_python().exists():
        hint = ""
        if sys.platform.startswith("linux"):
            hint = " Na Debianu/Ubuntuu prvo instaliraj paket: sudo apt install python3-venv"
        raise LauncherError(f"Ne mogu napraviti Python okruženje (.venv).{hint}")


def requirements_hash() -> str:
    return hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()


def ensure_requirements() -> None:
    wanted = requirements_hash()
    try:
        if REQUIREMENTS_STAMP.read_text(encoding="utf-8").strip() == wanted:
            return
    except OSError:
        pass
    say("Instaliram ovisnosti iz requirements.txt (može potrajati minutu-dvije) ...")
    result = subprocess.run(
        [str(venv_python()), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)]
    )
    if result.returncode != 0:
        raise LauncherError("Instalacija ovisnosti nije uspjela (vidi poruke iznad). Provjeri internetsku vezu i pokušaj ponovno.")
    REQUIREMENTS_STAMP.write_text(wanted, encoding="utf-8")


def ensure_api_key() -> None:
    directory = data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    env_path = directory / ".env"
    if os.environ.get("GEMINI_API_KEY") or read_dotenv(env_path).get("GEMINI_API_KEY"):
        return
    if not sys.stdin or not sys.stdin.isatty():
        raise LauncherError(
            f"GEMINI_API_KEY nije postavljen. Pokreni start jednom iz terminala da ga upišeš, "
            f"ili ga dodaj u {env_path} kao GEMINI_API_KEY=..."
        )
    say("Aplikaciji treba Google Gemini API ključ: https://aistudio.google.com/apikey")
    api_key = input("Upiši GEMINI_API_KEY i pritisni Enter: ").strip()
    if not api_key:
        raise LauncherError("Ključ nije upisan. Pokreni start ponovno kad ga budeš imao.")
    existing = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    with env_path.open("a", encoding="utf-8") as handle:
        if existing and not existing.endswith("\n"):
            handle.write("\n")
        handle.write(f"GEMINI_API_KEY={api_key}\n")
    if not IS_WINDOWS:
        env_path.chmod(0o600)
    say(f"Ključ je spremljen u {env_path}.")


def prepare_environment() -> None:
    ensure_python_version()
    ensure_venv()
    ensure_requirements()
    ensure_api_key()


# --- Runtime folder -----------------------------------------------------------

def _is_app_folder(path: Path) -> bool:
    return all((path / name).is_file() for name in RUNTIME_REQUIRED_FILES)


def source_dir():
    """Folder iz kojeg se kopira: onaj iz kojeg je start.py pokrenut, a kad je
    pokrenut iz samog runtime foldera, zapamćeni izvorni folder (ako postoji)."""
    if SCRIPT_DIR != APP_DIR.resolve():
        return SCRIPT_DIR
    try:
        recorded = Path(SOURCE_RECORD.read_text(encoding="utf-8").strip())
    except OSError:
        return None
    if recorded.resolve() != APP_DIR.resolve() and _is_app_folder(recorded):
        return recorded
    return None


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def sync_runtime() -> list:
    """Kopiraj promijenjene datoteke aplikacije u runtime folder. Vraća popis
    kopiranih datoteka (prazan = ništa se nije promijenilo)."""
    source = source_dir()
    if source is None:
        if not _is_app_folder(APP_DIR):
            raise LauncherError(f"U {APP_DIR} nema aplikacije, a izvorni folder nije poznat. Pokreni start iz foldera aplikacije.")
        return []
    if not _is_app_folder(source):
        missing = [name for name in RUNTIME_REQUIRED_FILES if not (source / name).is_file()]
        raise LauncherError(f"U {source} nedostaje: {', '.join(missing)}.")
    APP_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in RUNTIME_REQUIRED_FILES + RUNTIME_OPTIONAL_FILES:
        src, dst = source / name, APP_DIR / name
        if not src.is_file() or _same_bytes(src, dst):
            continue
        # Preko privremene datoteke: prekinuto kopiranje ne ostavlja pola datoteke.
        temp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(src, temp)
        os.replace(temp, dst)
        copied.append(name)
    try:
        recorded = SOURCE_RECORD.read_text(encoding="utf-8").strip()
    except OSError:
        recorded = ""
    if recorded != str(source):
        SOURCE_RECORD.write_text(str(source), encoding="utf-8")
    return copied


# --- Server ------------------------------------------------------------------

def probe(port: int) -> str:
    """'ours' = odgovara ova aplikacija, 'other' = port drži nešto drugo, 'free' = nitko."""
    url = f"http://127.0.0.1:{port}/manifest.webmanifest"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            body = response.read(4096)
    except urllib.error.HTTPError:
        return "other"
    except (urllib.error.URLError, OSError):
        return "free"
    try:
        return "ours" if json.loads(body.decode("utf-8")).get("name") == APP_NAME else "other"
    except ValueError:
        return "other"


def rotate_log(path: Path) -> None:
    try:
        if path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
    except OSError:
        pass


def start_server(host: str, port: int) -> int:
    log_path = log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rotate_log(log_path)
    command = [str(venv_python()), str(APP_DIR / "receipt_ocr.py"), "--serve", "--host", host, "--port", str(port)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} start.py: {' '.join(command)}\n")
        log.flush()
        options = dict(cwd=str(APP_DIR), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if IS_WINDOWS:
            # Bez prozora i u vlastitoj grupi procesa: zatvaranje prozora start.bat ne gasi server.
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True  # odvojeno od terminala (preživi njegovo zatvaranje)
        process = subprocess.Popen(command, **options)
    pid_file().write_text(json.dumps({"pid": process.pid, "port": port}), encoding="utf-8")
    return process.pid


def process_alive(pid: int) -> bool:
    if IS_WINDOWS:
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def port_bindable(host: str, port: int) -> bool:
    """Može li server zauzeti port (probe ne vidi programe koji ne govore HTTP)."""
    address = "0.0.0.0" if host in ("", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((address, port))
        except OSError:
            return False
    return True


def find_free_port(host: str, start: int, attempts: int = 20):
    for candidate in range(start + 1, start + 1 + attempts):
        if probe(candidate) == "free" and port_bindable(host, candidate):
            return candidate
    return None


def wait_until_ready(pid: int, port: int) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if probe(port) == "ours":
            return
        if not process_alive(pid):
            raise LauncherError(f"Server se odmah zaustavio. Zadnje poruke iz {log_file()}:\n{tail(log_file())}")
        time.sleep(0.5)
    raise LauncherError(f"Server ne odgovara nakon {READY_TIMEOUT_SECONDS} s. Pogledaj {log_file()}.")


def read_pid_file() -> dict:
    try:
        data = json.loads(pid_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def stop_server() -> int:
    info = read_pid_file()
    pid, port = info.get("pid"), info.get("port", DEFAULT_PORT)
    if not pid or not process_alive(pid):
        pid_file().unlink(missing_ok=True)
        if probe(port) == "ours":
            say(f"Server na portu {port} nije pokrenut ovim pokretačem; zaustavi ga tamo gdje je pokrenut.")
            return 1
        say("Server ne radi.")
        return 0
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    for _ in range(20):
        if not process_alive(pid):
            break
        time.sleep(0.25)
    pid_file().unlink(missing_ok=True)
    say("Server je zaustavljen.")
    return 0


def lan_address():
    """IP adresa kojom ovo računalo izlazi u mrežu, ili None (nema mreže).

    UDP connect ne šalje nijedan paket: samo pita sustav kojim bi sučeljem
    poslao promet prema adresi izvan računala (192.0.2.1 je rezervirana
    TEST-NET adresa). Bez mrežne veze nema rute i connect javi grešku."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            address = sock.getsockname()[0]
        ip = ipaddress.ip_address(address)
    except (OSError, ValueError):
        return None
    # 169.254.x.x = sustav nije dobio adresu od mreže; s nje nitko ne pristupa.
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified:
        return None
    return address


def app_url(host: str, port: int) -> str:
    """Adresa za preglednik: mrežna adresa računala kad server sluša na svim
    sučeljima i mreža postoji (radi i na drugim uređajima), inače localhost."""
    local = f"http://localhost:{port}/"
    if host in ("0.0.0.0", "", "::"):
        address = lan_address()
        return f"http://{address}:{port}/" if address else local
    try:
        if ipaddress.ip_address(host).is_loopback:
            return local
    except ValueError:
        return local if host == "localhost" else f"http://{host}:{port}/"
    return f"http://{host}:{port}/"


def ensure_linux_menu_entry(port: int) -> None:
    """Linux s grafičkim sučeljem: stavka "Billing me softly" u izborniku
    aplikacija (dvoklik na start.sh većina upravitelja datoteka samo otvori u
    uređivaču). Pokreće start.command iz runtime foldera u terminalu, koji kod
    greške čeka Enter. Ikona se preuzme s pokrenutog servera."""
    if not sys.platform.startswith("linux"):
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return
    apps_dir = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "applications"
    entry = apps_dir / "billing-me-softly.desktop"
    icon = APP_DIR / "icon.png"
    if not icon.exists():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/icon-192.png", timeout=5) as response:
                icon.write_bytes(response.read())
        except (urllib.error.URLError, OSError):
            pass
    content = "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        f"Name={APP_NAME}",
        "Comment=Računi i kućni troškovi",
        f'Exec="{APP_DIR / "start.command"}"',
        f"Icon={icon}" if icon.exists() else "Icon=accessories-calculator",
        "Terminal=true",
        "Categories=Office;Finance;",
        "",
    ])
    try:
        if entry.exists() and entry.read_text(encoding="utf-8") == content:
            return
        apps_dir.mkdir(parents=True, exist_ok=True)
        entry.write_text(content, encoding="utf-8")
        entry.chmod(0o755)
    except OSError:
        return
    say(f"Dodano u izbornik aplikacija: {APP_NAME} ({entry})")


# --- Prečac na radnoj površini (samo pri prvom pokretanju) -------------------

SHORTCUT_NAME = APP_NAME
SHORTCUT_MARKER = APP_DIR / "desktop-shortcut.done"


def favicon_png() -> bytes:
    """Favicon aplikacije (128 px PNG) iz _APP_ICON_PNG_B64 u receipt_ocr.py;
    pokretač ne smije uvoziti receipt_ocr (Flask još nije instaliran)."""
    source = (APP_DIR / "receipt_ocr.py").read_text(encoding="utf-8")
    match = re.search(r"^_APP_ICON_PNG_B64 = \((.*?)^\)", source, re.S | re.M)
    if not match:
        raise LauncherError("favicon nije pronađen u receipt_ocr.py")
    return base64.b64decode("".join(re.findall(r'"([^"]*)"', match.group(1))))


def png_to_ico(png: bytes) -> bytes:
    """ICO s jednom PNG slikom (Windows Vista i noviji to podržavaju); do 256 px."""
    width, height = struct.unpack(">II", png[16:24])
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", width % 256, height % 256, 0, 0, 1, 32, len(png), 6 + 16)
    return header + entry + png


def _desktop_dir():
    if IS_WINDOWS:
        # Radna površina može biti preusmjerena u OneDrive; Windows zna gdje je.
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            capture_output=True, text=True,
        )
        path = result.stdout.strip()
        return Path(path) if path else None
    if sys.platform.startswith("linux"):
        # Naziv je lokaliziran (npr. "Radna površina"); xdg-user-dir ga zna.
        try:
            result = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True)
            path = result.stdout.strip()
            if path and Path(path) != Path.home():
                return Path(path)
        except OSError:
            pass
    desktop = Path.home() / "Desktop"
    return desktop if desktop.is_dir() else None


def _windows_shortcut(desktop: Path, icon_png: Path) -> Path:
    icon = APP_DIR / "favicon.ico"
    icon.write_bytes(png_to_ico(icon_png.read_bytes()))
    link = desktop / f"{SHORTCUT_NAME}.lnk"
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:BMS_LNK); "
        "$s.TargetPath = $env:BMS_TARGET; $s.WorkingDirectory = $env:BMS_WORKDIR; "
        "$s.IconLocation = $env:BMS_ICON + ',0'; $s.Description = $env:BMS_DESC; $s.Save()"
    )
    # Putanje idu kroz varijable okoline, da razmaci i navodnici ne lome naredbu.
    env = dict(os.environ, BMS_LNK=str(link), BMS_TARGET=str(APP_DIR / "start.bat"),
               BMS_WORKDIR=str(APP_DIR), BMS_ICON=str(icon), BMS_DESC="Pokreni Billing me softly")
    result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                            env=env, capture_output=True, text=True)
    if result.returncode != 0 or not link.exists():
        raise LauncherError((result.stderr or result.stdout).strip() or "PowerShell nije napravio prečac")
    return link


def _macos_shortcut(desktop: Path, icon_png: Path) -> Path:
    link = desktop / f"{SHORTCUT_NAME}.command"
    link.write_text(f'#!/bin/sh\nexec "{APP_DIR / "start.command"}" "$@"\n', encoding="utf-8")
    link.chmod(0o755)
    # Ikona datoteke postavlja se kroz AppKit (NSWorkspace setIcon); neuspjeh nije greška.
    script = (
        'use framework "AppKit"\n'
        "on run argv\n"
        "set img to current application's NSImage's alloc()'s initWithContentsOfFile:(item 1 of argv)\n"
        "current application's NSWorkspace's sharedWorkspace()'s setIcon:img forFile:(item 2 of argv) options:0\n"
        "end run\n"
    )
    subprocess.run(["osascript", "-", str(icon_png), str(link)], input=script, text=True, capture_output=True)
    return link


def _linux_shortcut(desktop: Path, icon_png: Path) -> Path:
    link = desktop / "billing-me-softly.desktop"
    link.write_text("\n".join([
        "[Desktop Entry]",
        "Type=Application",
        f"Name={SHORTCUT_NAME}",
        "Comment=Računi i kućni troškovi",
        f'Exec="{APP_DIR / "start.command"}"',
        f"Icon={icon_png}",
        "Terminal=true",
        "Categories=Office;Finance;",
        "",
    ]), encoding="utf-8")
    link.chmod(0o755)
    # GNOME pokreće .desktop s radne površine tek kad je označen kao pouzdan.
    try:
        subprocess.run(["gio", "set", str(link), "metadata::trusted", "true"], capture_output=True)
    except OSError:
        pass
    return link


def ensure_desktop_shortcut() -> None:
    """Prečac na radnoj površini, samo pri prvom pokretanju (oznaka se zapiše i
    kad ne uspije, da se pokušaj ne ponavlja pri svakom pokretanju)."""
    if SHORTCUT_MARKER.exists():
        return
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return  # bez grafičkog sučelja nema radne površine; pokušaj kad je bude
    try:
        desktop = _desktop_dir()
        if desktop is None:
            raise LauncherError("radna površina nije pronađena")
        icon_png = APP_DIR / "favicon.png"
        icon_png.write_bytes(favicon_png())
        if IS_WINDOWS:
            link = _windows_shortcut(desktop, icon_png)
        elif sys.platform == "darwin":
            link = _macos_shortcut(desktop, icon_png)
        else:
            link = _linux_shortcut(desktop, icon_png)
        say(f"Prečac na radnoj površini: {link}")
    except (LauncherError, OSError) as exc:
        say(f"Prečac na radnoj površini nije napravljen ({exc}); aplikaciju pokreći s {APP_DIR}.")
    SHORTCUT_MARKER.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")


def open_browser(url: str) -> None:
    if not webbrowser.open(url):
        say(f"Otvori u pregledniku: {url}")


# --- Glavni tok --------------------------------------------------------------

def main(argv=None) -> int:
    # Hrvatska slova (č, ć) nisu u Windows-1252: bez ovoga print() u preusmjerenom
    # izlazu (datoteka, cijev, zakazani zadatak) na zapadnom Windowsu ruši pokretač.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Pokreni Billing me softly i otvori ga u pregledniku.")
    parser.add_argument("--stop", action="store_true", help="zaustavi server pokrenut ovim pokretačem")
    parser.add_argument("--status", action="store_true", help="ispiši radi li server")
    parser.add_argument("--no-browser", action="store_true", help="ne otvaraj preglednik")
    parser.add_argument("--port", type=int, help=f"port (zadano BMS_PORT ili {DEFAULT_PORT})")
    parser.add_argument("--host", help=f"adresa (zadano BMS_HOST ili {DEFAULT_HOST}; 127.0.0.1 = samo ovo računalo)")
    args = parser.parse_args(argv)

    if args.stop:
        return stop_server()

    port = args.port or int(setting("BMS_PORT", str(DEFAULT_PORT)))
    host = args.host or setting("BMS_HOST", DEFAULT_HOST)

    state = probe(port)
    if state == "free" and not args.status and not port_bindable(host, port):
        state = "other"  # port drži program koji ne odgovara na HTTP
    # Zauzet port: sam biraj drugi, osim kad ga je korisnik izričito zadao
    # (--port ili prava env varijabla BMS_PORT; .env piše i sam pokretač).
    if state == "other" and not args.status and not args.port and not os.environ.get("BMS_PORT"):
        new_port = find_free_port(host, port)
        if new_port:
            env_path = save_dotenv_value("BMS_PORT", str(new_port))
            say(f"Port {port} koristi drugi program; aplikacija će koristiti port {new_port} (zapamćeno u {env_path}).")
            port, state = new_port, "free"

    url = app_url(host, port)
    local_url = f"http://localhost:{port}/"
    also_local = "" if url == local_url else f"; na ovom računalu i {local_url}"

    if args.status:
        say({"ours": f"Radi: {url}{also_local}", "other": f"Port {port} koristi drugi program.", "free": "Ne radi."}[state])
        return 0 if state == "ours" else 1

    try:
        if state == "other":
            raise LauncherError(f"Port {port} već koristi drugi program. Pokreni s drugim portom, npr. --port {port + 1}.")
        first_install = not _is_app_folder(APP_DIR)
        copied = sync_runtime()
        if first_install:
            say(f"Aplikacija je instalirana u {APP_DIR}")
        elif copied:
            say(f"Nova verzija kopirana u {APP_DIR}: {', '.join(copied)}")
        if state == "ours":
            say(f"Aplikacija već radi: {url}{also_local}")
            if copied and not first_install:
                say("Nova verzija se primjenjuje nakon ponovnog pokretanja: start --stop, pa start.")
        else:
            prepare_environment()
            say("Pokrećem server u pozadini ...")
            pid = start_server(host, port)
            wait_until_ready(pid, port)
            say(f"Aplikacija radi: {url}{also_local}")
            say(f"Log: {log_file()}; zaustavljanje: start --stop")
        ensure_linux_menu_entry(port)
        ensure_desktop_shortcut()
    except LauncherError as exc:
        say(f"GREŠKA: {exc}")
        return 1
    except KeyboardInterrupt:
        say("Prekinuto.")
        return 1

    if not args.no_browser:
        open_browser(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
