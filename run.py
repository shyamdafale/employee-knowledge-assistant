"""One-command launcher: sets everything up (first run) and starts the app.

    Windows:      double-click run.bat
    macOS/Linux:  ./run.sh
    Any OS:       python run.py

What it does, skipping any step that is already done:
  1. Creates the virtual environment (.venv), recreating it if it was copied from another machine.
  2. Installs/updates the Python dependencies (only when requirements.txt changed).
  3. Creates .env from .env.example and (first run only) asks for an optional Claude API key.
  4. Makes sure Ollama (local fallback LLM) is installed, running and has the model pulled.
  5. Builds the document index (only when the documents or index settings changed).
  6. Starts the Streamlit app and opens it in the browser.

Options:
  --reindex      force rebuilding the document index
  --reinstall    delete and recreate the virtual environment
  --skip-ollama  don't install/start/pull Ollama (use Claude only)
  --no-browser   don't open the browser automatically
  --port N       preferred port (default 8501; the next free port is used if busy)

This file uses only the Python standard library, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WINDOWS = os.name == "nt"
VENV_PY = VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
REQ_FILE = ROOT / "requirements.txt"
REQ_STAMP = VENV / ".requirements.sha256"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
STATE_FILE = ROOT / ".setup_state.json"
MIN_PY, MAX_PY = (3, 10), (3, 13)
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
SMALL_OLLAMA_MODEL = "llama3.2:1b"


# ----------------------------------------------------------------------------- output
def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def info(msg: str) -> None:
    print(f"    {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"    WARNING: {msg}", flush=True)


class SetupError(RuntimeError):
    pass


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, **kwargs)


# ----------------------------------------------------------------------------- state / .env
def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def set_env_value(key: str, value: str) -> None:
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        if pattern.match(line):
            lines[i] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- 1. python + venv
def check_python() -> None:
    version = sys.version_info[:2]
    if not (MIN_PY <= version <= MAX_PY):
        raise SetupError(
            f"Python {version[0]}.{version[1]} found, but 3.10 - 3.13 is required "
            "(the ML libraries don't support other versions yet). Install Python 3.12 from https://www.python.org."
        )


def venv_is_healthy() -> bool:
    if not VENV_PY.exists():
        return False
    cfg = VENV / "pyvenv.cfg"
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("home") and "=" in line:
                home = Path(line.split("=", 1)[1].strip())
                if not home.exists():  # venv copied from another machine
                    return False
    try:
        result = run([VENV_PY, "-c", "import sys; print(sys.version_info[:2])"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def ensure_venv(reinstall: bool) -> None:
    step("Python virtual environment")
    if reinstall and VENV.exists():
        info("Removing existing .venv (--reinstall)")
        shutil.rmtree(VENV, ignore_errors=True)
    if venv_is_healthy():
        info(f"OK ({VENV})")
        return
    if VENV.exists():
        info("Existing .venv is broken or from another computer - recreating it")
        shutil.rmtree(VENV, ignore_errors=True)
    info("Creating .venv ...")
    result = run([sys.executable, "-m", "venv", VENV])
    if result.returncode != 0 or not VENV_PY.exists():
        hint = " On Ubuntu/Debian run: sudo apt install python3-venv" if sys.platform.startswith("linux") else ""
        raise SetupError("Could not create the virtual environment." + hint)


# ----------------------------------------------------------------------------- 2. dependencies
def requirements_hash() -> str:
    return hashlib.sha256(REQ_FILE.read_bytes()).hexdigest()


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def ensure_dependencies() -> None:
    step("Python packages")
    wanted = requirements_hash()
    if REQ_STAMP.exists() and REQ_STAMP.read_text().strip() == wanted:
        info("OK (already installed)")
        return
    info("Installing packages - the first time this takes several minutes ...")
    run([VENV_PY, "-m", "pip", "install", "--upgrade", "pip", "--quiet"])

    # On Linux the default PyTorch wheel bundles ~3 GB of CUDA libraries.
    # Without an NVIDIA GPU, install the small CPU-only build first.
    if sys.platform.startswith("linux") and not has_nvidia_gpu():
        info("Installing CPU-only PyTorch (no NVIDIA GPU detected) ...")
        cpu = run([VENV_PY, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
        if cpu.returncode != 0:
            warn("CPU-only PyTorch install failed; the default build will be installed instead.")

    result = run([VENV_PY, "-m", "pip", "install", "-r", REQ_FILE])
    if result.returncode != 0:
        raise SetupError(
            "Package installation failed (see the messages above). Check your internet connection; "
            "behind a corporate proxy set HTTPS_PROXY first, e.g.  set HTTPS_PROXY=http://proxy:port"
        )
    REQ_STAMP.write_text(wanted)
    info("Packages installed")


# ----------------------------------------------------------------------------- 3. .env / Claude key
def total_ram_gb() -> float | None:
    try:
        if IS_WINDOWS:
            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024**3
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return int(out.strip()) / 1024**3
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024**2
    except Exception:  # noqa: BLE001 - RAM detection is best effort
        return None
    return None


def ensure_env_file(state: dict) -> None:
    step("Configuration (.env)")
    if not ENV_FILE.exists():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        info("Created .env from .env.example")

        ram = total_ram_gb()
        if ram is not None and ram < 12 and read_env().get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL) == DEFAULT_OLLAMA_MODEL:
            set_env_value("OLLAMA_MODEL", SMALL_OLLAMA_MODEL)
            info(f"{ram:.0f} GB RAM detected - using the smaller local model {SMALL_OLLAMA_MODEL}")

    env = read_env()
    has_key = bool(env.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))
    if has_key:
        info("Claude API key: configured")
    elif not state.get("asked_for_key") and sys.stdin.isatty():
        print(
            "\n    Optional: paste your Claude (Anthropic) API key to use Claude as the main model.\n"
            "    Press Enter to skip - the app then runs fully locally with Ollama.\n"
            "    (The key is saved only in the local .env file, which is never committed.)"
        )
        key = getpass("    Claude API key (input hidden): ").strip()
        state["asked_for_key"] = True
        save_state(state)
        if key:
            set_env_value("ANTHROPIC_API_KEY", key)
            info("Key saved to .env")
        else:
            info("Skipped - Ollama will be used (add ANTHROPIC_API_KEY to .env any time).")
    else:
        info("Claude API key: not set - the local Ollama model will answer (edit .env to add one).")


# ----------------------------------------------------------------------------- 4. Ollama
def ollama_executable() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = []
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA", "")
        candidates.append(Path(local) / "Programs" / "Ollama" / "ollama.exe")
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/Ollama.app/Contents/Resources/ollama"), Path("/usr/local/bin/ollama"),
                       Path("/opt/homebrew/bin/ollama")]
    else:
        candidates += [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def install_ollama() -> str | None:
    if IS_WINDOWS and shutil.which("winget"):
        info("Installing Ollama with winget ...")
        run(["winget", "install", "-e", "--id", "Ollama.Ollama", "--accept-package-agreements",
             "--accept-source-agreements", "--silent"])
    elif sys.platform == "darwin" and shutil.which("brew"):
        info("Installing Ollama with Homebrew ...")
        run(["brew", "install", "ollama"])
    else:
        warn("Ollama is not installed. Install it from https://ollama.com/download "
             "(Linux: curl -fsSL https://ollama.com/install.sh | sh) and run this launcher again.")
        return None
    return ollama_executable()


def ollama_api(base_url: str, path: str, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}{path}", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def start_ollama(exe: str, base_url: str) -> bool:
    info("Starting the Ollama server ...")
    kwargs: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen([exe, "serve"], **kwargs)
    except OSError as exc:
        warn(f"Could not start Ollama: {exc}")
        return False
    for _ in range(30):
        if ollama_api(base_url, "/api/tags") is not None:
            return True
        time.sleep(1)
    return False


def model_is_pulled(tags: dict, model: str) -> bool:
    names = {m.get("name", "") for m in tags.get("models", [])}
    wanted = model if ":" in model else f"{model}:latest"
    return wanted in names or model in names


def ensure_ollama(skip: bool) -> bool:
    step("Ollama (local fallback LLM)")
    env = read_env()
    if skip or env.get("LLM_PROVIDER", "auto").lower() == "anthropic":
        info("Skipped (Claude only)")
        return False
    base_url = env.get("OLLAMA_BASE_URL") or "http://localhost:11434"
    models = [env.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL]
    if env.get("EMBEDDING_PROVIDER", "huggingface").lower() == "ollama":
        models.append(env.get("OLLAMA_EMBEDDING_MODEL") or "nomic-embed-text")

    tags = ollama_api(base_url, "/api/tags")
    exe = ollama_executable()
    if tags is None:
        if exe is None:
            exe = install_ollama()
            if exe is None:
                return False
        if not start_ollama(exe, base_url):
            warn("Ollama did not start. Open the Ollama app manually; Claude will be used if a key is set.")
            return False
        tags = ollama_api(base_url, "/api/tags") or {}
    info(f"Ollama is running at {base_url}")

    for model in models:
        if model_is_pulled(tags, model):
            info(f"Model {model}: OK")
            continue
        if exe is None:
            warn(f"Model {model} is missing and the ollama command was not found. Run: ollama pull {model}")
            continue
        info(f"Downloading model {model} (one-time, can be several GB) ...")
        if run([exe, "pull", model]).returncode != 0:
            warn(f"Could not download {model}. Run later: ollama pull {model}")
    return True


# ----------------------------------------------------------------------------- 5. index
def documents_fingerprint() -> str:
    env = read_env()
    docs_dir = ROOT / (env.get("DOCS_DIR") or "data/documents")
    digest = hashlib.sha256()
    for key in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "OLLAMA_EMBEDDING_MODEL", "CHUNK_SIZE", "CHUNK_OVERLAP",
                "COLLECTION_NAME"):
        digest.update(f"{key}={env.get(key, '')};".encode())
    if docs_dir.exists():
        for path in sorted(p for p in docs_dir.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(docs_dir)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def ensure_index(force: bool) -> None:
    step("Document index")
    env = read_env()
    index_dir = ROOT / (env.get("VECTOR_DB_DIR") or "vector_db")
    stamp = index_dir / ".fingerprint"
    fingerprint = documents_fingerprint()
    if not force and stamp.exists() and stamp.read_text().strip() == fingerprint and (index_dir / "index_manifest.json").exists():
        info("OK (documents unchanged)")
        return
    info("Indexing documents (the first run also downloads the embedding model, ~90 MB) ...")
    if run([VENV_PY, "ingest.py"]).returncode != 0:
        raise SetupError("Building the document index failed (see the messages above).")
    stamp.write_text(fingerprint)


# ----------------------------------------------------------------------------- 6. launch
def free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SetupError(f"No free port found between {preferred} and {preferred + 19}")


def open_browser_when_ready(url: str) -> None:
    def worker() -> None:
        for _ in range(180):
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as resp:
                    if resp.status == 200:
                        webbrowser.open(url)
                        return
            except Exception:  # noqa: BLE001
                time.sleep(1)

    threading.Thread(target=worker, daemon=True).start()


def launch_app(port: int, open_browser: bool) -> int:
    step("Starting the Employee Knowledge Assistant")
    port = free_port(port)
    url = f"http://localhost:{port}"
    info(f"Open {url} in your browser (it opens automatically). Press Ctrl+C here to stop.")
    if open_browser:
        open_browser_when_ready(url)
    env = dict(os.environ, STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    try:
        return subprocess.call(
            [str(VENV_PY), "-m", "streamlit", "run", "app.py",
             "--server.headless=true", f"--server.port={port}", "--browser.gatherUsageStats=false"],
            cwd=ROOT, env=env,
        )
    except KeyboardInterrupt:
        return 0


# ----------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="Set up (if needed) and start the Employee Knowledge Assistant.")
    parser.add_argument("--reindex", action="store_true", help="force rebuilding the document index")
    parser.add_argument("--reinstall", action="store_true", help="recreate the virtual environment")
    parser.add_argument("--skip-ollama", action="store_true", help="don't install/start/pull Ollama")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument("--port", type=int, default=8501, help="preferred port (default 8501)")
    args = parser.parse_args()

    print(f"Employee Knowledge Assistant - launcher ({platform.system()}, Python {platform.python_version()})")
    os.chdir(ROOT)
    try:
        check_python()
        state = load_state()
        ensure_venv(args.reinstall)
        ensure_dependencies()
        ensure_env_file(state)
        ollama_ok = ensure_ollama(args.skip_ollama)
        if not ollama_ok and not (read_env().get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
            warn("Neither Claude nor Ollama is available yet: the app will start, but cannot answer "
                 "until you add a Claude key to .env or install Ollama.")
        ensure_index(args.reindex)
        return launch_app(args.port, not args.no_browser)
    except SetupError as exc:
        print(f"\nSETUP FAILED: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
