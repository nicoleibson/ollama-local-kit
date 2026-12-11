#!/usr/bin/env python3
"""Ventana Tkinter local para ver, ejecutar y chatear con el kit Ollama.

No abre servidor ni navegador. Todos los subprocess de la CLI se lanzan con
OLLAMA_KIT_LOCAL=1 y sin variables de nube/API key, de modo que no se puedan
gastar créditos por accidente. Las acciones que escriben o descargan modelos
piden confirmación. No se lanza ninguna inferencia al abrir la ventana.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

HOME = Path.home()
KIT_ROOT = Path("/ia-local/project/ollama-local-kit")
CLI_PATH = Path(os.environ.get("OLLAMA_KIT_CLI", str(KIT_ROOT / "ollama-cli.py")))
if not CLI_PATH.is_file():
    CLI_PATH = Path(__file__).resolve().parent / "ollama-cli.py"
CATALOG_PATH = Path(os.environ.get("OLLAMA_COMMANDS", str(KIT_ROOT / "ollama-commands.json")))
SESSIONS_DIR = Path(os.environ.get("OLLAMA_SESSIONS_DIR", str(HOME / ".ollama-sessions")))
FLOW_DIR = Path(os.environ.get("OLLAMA_FLOW_DIR", str(HOME / ".ollama-flow")))
DEBUG_LOG = HOME / ".ollama-debug.log"
PROMPTS_PATH = HOME / ".ollama-prompts.json"
BENCH_HISTORY = HOME / ".ollama-bench-history.jsonl"
DEFAULT_MODEL = "gemma3:gpu"
REASONING_MODEL = "nemotron3:gpu"
# La casilla global de precisión se propaga a todos los subprocess vía entorno.
PRECISE_MODE = False

# --- IDE -------------------------------------------------------------------
IDE_STATE_PATH = Path(os.environ.get("OLLAMA_IDE_STATE", str(HOME / ".ollama-ide.json")))
IDE_TOOLS_DIR = (Path(os.environ["OLLAMA_IDE_TOOLS"]).expanduser()
                 if os.environ.get("OLLAMA_IDE_TOOLS") else None)
IDE_MAX_EDIT_BYTES = 2_000_000
IDE_PROVIDERS = ("local", "nvidia", "gemini", "cloud")
IDE_PROVIDER_TITLES = {
    "local": "Local (sin créditos)",
    "nvidia": "NVIDIA NIM (nube)",
    "gemini": "Google Gemini (nube)",
    "cloud": "Ollama Cloud (nube)",
}
IDE_PROVIDER_KEYS = {
    "nvidia": "NVIDIA_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "cloud": "OLLAMA_API_KEY",
}
IDE_PROVIDER_KEYFILES = {
    "nvidia": HOME / ".nvidia-api-key",
    "gemini": HOME / ".gemini-api-key",
    "cloud": HOME / ".ollama-cloud-key",
}
IDE_TEMPLATES = ("python", "node", "bash", "vacío")
IDE_IGNORED_DIRS = frozenset({
    ".git", ".hg", ".svn", "__pycache__", ".cache", ".mypy_cache",
    ".pytest_cache", "node_modules", ".venv", "venv", "env", "snap",
    ".npm", ".local/share/opencode", "site-packages",
})
IDE_DANGEROUS = re.compile(
    r"(^|[;&|]\s*)(sudo|doas|rm\s+-[^\s]*[rf]|rm\s+--recursive|mkfs(\.|\s)|"
    r"dd\s+if=|shutdown|reboot|poweroff|halt|systemctl\s+(stop|disable|mask|"
    r"isolate)|kill(all)?\s+-9\s+1\b|git\s+push\s+--force|git\s+reset\s+--hard|"
    r"git\s+clean\s+-[a-zA-Z]*f|chmod\s+777|truncate\s+-s\s*0|>\s*/dev/[sh]d|"
    r"curl[^\n|]*\|\s*(ba)?sh|wget[^\n|]*\|\s*(ba)?sh|:\(\)\s*\{)",
    re.IGNORECASE,
)


# Se eliminan antes de llamar a la CLI. OLLAMA_KIT_LOCAL basta para que el CLI
# use el servidor de esta máquina aunque existan keys guardadas en ~/.ollama-*.
CLEAR_ENV = (
    "OLLAMA_HOST",
    "OLLAMA_API_KEY",
    "NVIDIA_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "OLLAMA_KIT_PROVIDER",
    "OLLAMA_KIT_PRECISE",
    "OPENAI_BASE_URL",
)

# Solo entradas de solo lectura del catálogo. Quedan fuera bench, reindexado,
# review con modelo, borrados, stop y copias de seguridad.
SAFE_CATALOG_KEYS = frozenset({
    "date", "whoami", "pwd", "uname", "hostname", "os", "uptime", "free",
    "meminfo", "df", "df_inode", "ls", "lsblk", "lscpu", "sensors", "temp",
    "ip", "ports", "proc_cpu", "logs", "ollama_list", "ollama_ps",
    "ollama_status", "gpu", "governor", "sys_info", "cpu_info", "mem_info",
    "disk_info", "gpu_info", "net_info", "proc_info", "logs_tail",
    "ollama_report", "ollama_models", "ollama_doctor", "big_files",
    "systemd_failed", "py_compile", "shell_check", "json_check", "run_tests",
    "git_status", "git_diff", "git_log", "kit_doctor", "debug_log",
})


# ---------------------------------------------------------------------------
# Helpers comprobables sin interfaz
# ---------------------------------------------------------------------------

def local_env(extra: dict | None = None) -> dict:
    """Devuelve el entorno de los subprocess, forzando modo local."""
    env = os.environ.copy()
    for key in CLEAR_ENV:
        env.pop(key, None)
    env["OLLAMA_KIT_LOCAL"] = "1"
    env.setdefault("OLLAMA_KIT_TASK_MODE", "1")
    if PRECISE_MODE:
        env["OLLAMA_KIT_PRECISE"] = "1"
    if extra:
        env.update(extra)
    return env


def gui_timeout() -> int:
    """El perfil preciso puede tardar más de 300 s en un solo subprocess."""
    return 900 if PRECISE_MODE else 300


def build_cli_argv(*args: object) -> list[str]:
    """Argumentos para ejecutar la CLI con el mismo intérprete que la GUI."""
    return [sys.executable, str(CLI_PATH)] + [str(a) for a in args]


def pretty_command(command: list[str] | str) -> str:
    if isinstance(command, str):
        return command
    return " ".join(shlex.quote(part) for part in command)


def format_process(proc: subprocess.CompletedProcess, timeout: int = 0) -> str:
    chunks: list[str] = []
    if proc.stdout:
        chunks.append(proc.stdout.rstrip())
    if proc.stderr:
        chunks.append("[stderr]\n" + proc.stderr.rstrip())
    if timeout and proc.returncode == 124:
        chunks.append(f"TIMEOUT tras {timeout} s")
    elif proc.returncode:
        chunks.append(f"[código de salida {proc.returncode}]")
    if not chunks:
        chunks.append("(sin salida)")
    return "\n".join(chunks) + "\n"


def run_process_text(argv: list[str] | None = None, command: str | None = None,
                     timeout: int = 180) -> str:
    """Ejecuta argv o una orden de catálogo, siempre con entorno local."""
    if argv is None and command is None:
        raise ValueError("Falta argv o command")
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "env": local_env(),
        "cwd": str(HOME),
    }
    target: list[str] | str
    if command is not None:
        target = command
        kwargs.update(shell=True, executable="/bin/bash")
    else:
        target = argv or []
    try:
        proc = subprocess.run(target, **kwargs)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        fake = subprocess.CompletedProcess(target, 124, stdout, stderr)
        return format_process(fake, timeout)
    return format_process(proc, timeout)


def cli_text(args: list[str], timeout: int = 180) -> str:
    return run_process_text(build_cli_argv(*args), timeout=timeout)


def parse_model_rows(text: str) -> list[list[str]]:
    """Convierte la salida de `cli list` en filas [tag, desc, vel, uso]."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("TAG", "---")):
            continue
        parts = re.split(r"\s{2,}", stripped, maxsplit=3)
        if not parts or ":" not in parts[0]:
            continue
        parts += [""] * (4 - len(parts))
        rows.append(parts[:4])
    return rows


def catalog_entries() -> list[dict[str, str]]:
    """Entradas permitidas del catálogo, ordenadas por clave."""
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    entries = []
    for key, value in data.items():
        if key.startswith("_") or key not in SAFE_CATALOG_KEYS or not isinstance(value, dict):
            continue
        command = str(value.get("cmd") or value.get("script") or "").strip()
        if not command:
            continue
        entries.append({
            "key": key,
            "cmd": command,
            "desc": str(value.get("desc", "")),
        })
    return sorted(entries, key=lambda item: item["key"])


def session_rows() -> list[dict[str, object]]:
    rows = []
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        rows.append({
            "name": str(data.get("name") or path.stem),
            "msgs": len(data.get("messages", [])),
            "model": str(data.get("model") or "?"),
            "updated": str(data.get("updated") or "?"),
        })
    return sorted(rows, key=lambda row: str(row["updated"]), reverse=True)


def flow_rows() -> list[dict[str, object]]:
    rows = []
    if not FLOW_DIR.is_dir():
        return rows
    for job in sorted((p for p in FLOW_DIR.iterdir() if p.is_dir()),
                      key=lambda p: p.stat().st_mtime, reverse=True):
        state_path = job / "state.json"
        if not state_path.is_file():
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        signature = state.get("signature") if isinstance(state, dict) else {}
        signature = signature if isinstance(signature, dict) else {}
        results = job / "results.jsonl"
        done = 0
        if results.is_file():
            done = sum(1 for line in results.read_text(encoding="utf-8").splitlines()
                       if line.strip())
        prompt = str(signature.get("prompt") or "")
        if not prompt and signature.get("labels"):
            prompt = "etiquetas: " + ", ".join(map(str, signature["labels"]))
        rows.append({
            "name": job.name,
            "mode": str(state.get("mode", "?")),
            "model": str(signature.get("model") or "?"),
            "done": done,
            "prompt": prompt[:80],
            "created": str(state.get("created") or "?"),
            "job": str(job),
        })
    return rows


def build_chat_argv(model: str, prompt: str, session: str = "",
                    new_session: bool = False, system: str = "",
                    stats: bool = False) -> list[str]:
    args = ["chat", "-m", model, "--no-stream"]
    if session:
        args += ["--session", session]
    if new_session:
        args.append("--new-session")
    if system:
        args += ["--system", system]
    if stats:
        args.append("--stats")
    args.append(prompt)
    return build_cli_argv(*args)


def build_flow_argv(mode: str, path: str, prompt: str = "", labels: str = "",
                    carry: int = 300, limit: int = 0, out: str = "",
                    restart: bool = False, model: str = DEFAULT_MODEL) -> list[str]:
    args = ["flow", mode, "-m", model]
    if mode == "ask":
        args += ["--path", path, prompt or "Resume este documento"]
    else:
        args.append(path)
        if mode == "classify":
            tags = [tag.strip() for tag in re.split(r"[,\s]+", labels) if tag.strip()]
            args += ["--labels", *(tags or ["general"])]
        else:
            args += ["--prompt", prompt or "Resume este fragmento"]
        if mode == "slide":
            args += ["--carry", str(carry)]
        args += ["--limit", str(limit)]
    if out:
        args += ["--out", out]
    if restart:
        args.append("--restart")
    return build_cli_argv(*args)


def build_rag_ask_argv(question: str, model: str = "nemotron3:gpu",
                       embed_model: str = "qwen:gpu", k: int = 3,
                       min_score: float = 0.0, context_chars: int = 3600,
                       max_tokens: int = 384) -> list[str]:
    args = ["rag", "ask", question, "-m", model,
            "--embed-model", embed_model, "-k", str(k),
            "--min-score", str(min_score), "--context-chars", str(context_chars),
            "--max-tokens", str(max_tokens), "--no-stream"]
    return build_cli_argv(*args)


def build_act_argv(text: str, model: str = "", dry_run: bool = False) -> list[str]:
    """Nunca expone --free, --yes ni --allow-dangerous desde la GUI."""
    args = ["act"]
    if model:
        args += ["-m", model]
    if dry_run:
        args.append("--dry-run")
    args.append(text)
    return build_cli_argv(*args)


def build_run_argv(text: str, intent: str = "", model: str = "",
                   dry_run: bool = False) -> list[str]:
    args = ["run"]
    if intent and intent != "automático":
        args += ["--intent", intent]
    if model:
        args += ["-m", model]
    if dry_run:
        args.append("--dry-run")
    args += ["--no-stream", text]
    return build_cli_argv(*args)


def build_code_argv(action: str, paths: list[str], model: str = "",
                    start: int = 1, lines: int = 120, dry_run: bool = False,
                    no_schema: bool = False, stats: bool = False) -> list[str]:
    args = ["code", action] + list(paths)
    if model:
        args += ["-m", model]
    args += ["--from", str(start), "--lines", str(lines), "--no-stream"]
    if dry_run:
        args.append("--dry-run")
    if no_schema:
        args.append("--no-schema")
    if stats:
        args.append("--stats")
    return build_cli_argv(*args)


def parse_act_choice(text: str) -> str:
    """Extrae el identificador elegido de la salida de `act --dry-run`."""
    match = re.search(r"comando:\s*([^\s|]+)", text)
    return match.group(1).strip() if match else ""


def all_catalog_names() -> list[str]:
    """Todas las claves del catálogo, incluidas las no permitidas en Comandos."""
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    return sorted(key for key in data if not key.startswith("_"))


def build_agent_argv(prompt: str, root: str = "", model: str = "",
                     session: str = "", steps: int = 4,
                     reasoning: bool = False) -> list[str]:
    """Agente de una sola tarea. Nunca expone --yes ni --allow-dangerous."""
    args = ["agent", "--prompt", prompt, "--steps", str(steps)]
    if root:
        args += ["--root", root]
    if model and model != "automático":
        args += ["-m", model]
    if session:
        args += ["--session", session]
    if reasoning:
        args.append("--reasoning")
    return build_cli_argv(*args)


def build_prompt_argv(action: str, name: str = "", text: str = "",
                      desc: str = "", model: str = "",
                      prompt_args: list[str] | None = None,
                      variables: list[str] | None = None) -> list[str]:
    args = ["prompt", action]
    if name:
        args.append(name)
    if prompt_args:
        args += list(prompt_args)
    if action == "add":
        args += ["--text", text]
        if desc:
            args += ["--desc", desc]
    if action == "use":
        args.append("--no-stream")
    if model and model != "automático":
        args += ["-m", model]
    for pair in variables or []:
        if "=" in pair:
            args += ["--var", pair]
    return build_cli_argv(*args)


def load_prompts() -> dict:
    try:
        data = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def bench_rows(limit: int = 15) -> list[dict]:
    try:
        lines = BENCH_HISTORY.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines[-limit:]:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


# ---------------------------------------------------------------------------
# IDE: helpers sin interfaz
# ---------------------------------------------------------------------------

def load_ide_state() -> dict:
    """Estado del IDE. Nunca guarda claves ni credenciales."""
    fallback = {"root": str(HOME), "recent": [], "provider": "local",
                "model": "automático"}
    try:
        data = json.loads(IDE_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    root = data.get("root")
    if not isinstance(root, str) or not Path(root).expanduser().is_dir():
        root = str(HOME)
    recent = [str(item) for item in data.get("recent", [])
              if isinstance(item, str) and Path(item).is_dir()]
    provider = data.get("provider")
    if provider not in IDE_PROVIDERS:
        provider = "local"
    model = data.get("model") if isinstance(data.get("model"), str) else ""
    return {"root": root, "recent": recent[:8], "provider": provider,
            "model": model}


def save_ide_state(state: dict) -> None:
    try:
        IDE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": str(state.get("root", HOME)),
            "recent": list(state.get("recent", []))[:8],
            "provider": state.get("provider", "local"),
            "model": state.get("model", ""),
        }
        tmp = IDE_STATE_PATH.with_suffix(IDE_STATE_PATH.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, IDE_STATE_PATH)
    except OSError:
        # El estado es una comodidad: no debe impedir usar el IDE.
        pass


def read_text_file(path: str | Path, max_bytes: int | None = None) -> str:
    target = Path(path)
    limit = IDE_MAX_EDIT_BYTES if max_bytes is None else max_bytes
    size = target.stat().st_size
    if size > limit:
        raise ValueError(
            f"{target.name} ocupa {size / 1024 / 1024:.1f} MB; "
            f"el límite del editor es {limit / 1024 / 1024:.0f} MB")
    return target.read_text(encoding="utf-8")


def write_text_file(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = None
    if target.exists():
        mode = target.stat().st_mode & 0o777
    tmp = target.with_name(target.name + ".oide-tmp")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, target)


def safe_slug(text: str, limit: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower()).strip("-._")
    return (slug or "herramienta")[:limit]


def looks_dangerous_command(command: str) -> bool:
    return bool(IDE_DANGEROUS.search(command.strip()))


def ide_tools_dir(root: str | Path) -> Path:
    if IDE_TOOLS_DIR is not None:
        return IDE_TOOLS_DIR
    return Path(root).expanduser() / ".oide" / "tools"


def project_kind(root: str | Path) -> str:
    root = Path(root)
    if not root.is_dir():
        return "desconocido"
    if (root / "package.json").is_file():
        return "node"
    if (root / "pyproject.toml").is_file() or (root / "requirements.txt").is_file():
        return "python"
    if any(root.glob("*.py")):
        return "python"
    tests = root / "tests"
    if tests.is_dir() and any(tests.glob("*.py")):
        return "python"
    if (root / "main.sh").is_file() or any(root.glob("*.sh")):
        return "bash"
    if (root / "Makefile").is_file():
        return "make"
    return "desconocido"


def project_run_command(root: str | Path) -> str:
    """Comando de ejecución seguro y predecible para el botón Ejecutar."""
    root = Path(root)
    kind = project_kind(root)
    if kind == "node":
        package = root / "package.json"
        try:
            scripts = json.loads(package.read_text(encoding="utf-8")).get("scripts", {})
        except (OSError, json.JSONDecodeError, AttributeError):
            scripts = {}
        if isinstance(scripts, dict) and scripts.get("start"):
            return "npm start"
        if (root / "index.js").is_file():
            return "node index.js"
        return "npm test"
    if kind == "python":
        if (root / "main.py").is_file():
            return "python3 main.py"
        if (root / "tests").is_dir() or any(root.glob("test_*.py")):
            return "python3 -m unittest discover -v"
        return "python3 -m compileall -q ."
    if kind == "bash":
        if (root / "main.sh").is_file():
            return "bash main.sh"
        first = next(iter(sorted(root.glob("*.sh"))), None)
        return f"bash {shlex.quote(first.name)}" if first else "pwd"
    if kind == "make":
        return "make"
    return "pwd"


def provider_env(provider: str) -> dict:
    """Entorno para una consulta. Solo la nube lleva claves y exige key local."""
    provider = provider if provider in IDE_PROVIDERS else "local"
    if provider == "local":
        return local_env()
    keyfile = IDE_PROVIDER_KEYFILES[provider]
    try:
        key = keyfile.read_text(encoding="utf-8").strip()
    except OSError:
        key = ""
    if not key:
        raise RuntimeError(
            f"Falta {keyfile} con la clave de {IDE_PROVIDER_TITLES[provider]}. "
            "Créalo con chmod 600 o usa el proveedor local.")
    env = os.environ.copy()
    for name in CLEAR_ENV:
        env.pop(name, None)
    env.pop("OLLAMA_KIT_LOCAL", None)
    env.setdefault("OLLAMA_KIT_TASK_MODE", "1")
    if PRECISE_MODE:
        env["OLLAMA_KIT_PRECISE"] = "1"
    if provider == "cloud":
        env["OLLAMA_KIT_PROVIDER"] = "ollama"
        env["OLLAMA_HOST"] = "https://ollama.com"
        env["OLLAMA_API_KEY"] = key
    else:
        env["OLLAMA_KIT_PROVIDER"] = provider
        env[IDE_PROVIDER_KEYS[provider]] = key
    return env


def build_ide_ai_argv(provider: str, model: str, prompt: str,
                      system: str = "") -> list[str]:
    args = ["chat", "--no-stream"]
    if model and model != "automático":
        args += ["-m", model]
    if system:
        args += ["--system", system]
    args.append(prompt)
    return build_cli_argv(*args)


def run_process_env(argv: list[str] | None = None, command: str | None = None,
                    env: dict | None = None, cwd: str | Path | None = None,
                    timeout: int = 300) -> str:
    """Como run_process_text, pero con entorno y directorio explícitos."""
    if argv is None and command is None:
        raise ValueError("Falta argv o command")
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "env": env if env is not None else local_env(),
        "cwd": str(cwd or HOME),
    }
    target: list[str] | str
    if command is not None:
        target = command
        kwargs.update(shell=True, executable="/bin/bash")
    else:
        target = argv or []
    try:
        proc = subprocess.run(target, **kwargs)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        fake = subprocess.CompletedProcess(target, 124, stdout, stderr)
        return format_process(fake, timeout)
    return format_process(proc, timeout)


def strip_code_fence(text: str) -> str:
    """Extrae el primer bloque ```...``` si el modelo lo añadió."""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip() + "\n"


def extract_ai_answer(text: str) -> str:
    """Quita la cabecera RAZONAMIENTO y deja la respuesta final de la CLI."""
    marker = "\nRESPUESTA:"
    if marker in text:
        text = text.split(marker, 1)[1]
    elif text.lstrip().startswith("RESPUESTA:"):
        text = text.lstrip().split("RESPUESTA:", 1)[1]
    return text.strip() + "\n"


def create_project_files(dest: str | Path, kind: str) -> list[str]:
    """Crea un proyecto mínimo sin sobrescribir archivos existentes."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    kind = "vacío" if kind in ("vacio", "empty", "") else kind
    files: dict[str, str] = {
        "README.md": f"# {dest.name}\n\nProyecto creado con el IDE de ollama-local-kit.\n",
    }
    if kind == "python":
        files["main.py"] = (
            '#!/usr/bin/env python3\n'
            '"""Punto de entrada del proyecto."""\n\n\n'
            'def main() -> None:\n'
            '    print("Hola desde ' + dest.name + '")\n\n\n'
            'if __name__ == "__main__":\n'
            '    main()\n'
        )
        files["requirements.txt"] = ""
        files[".gitignore"] = "__pycache__/\n*.pyc\n.venv/\n"
    elif kind == "node":
        files["package.json"] = json.dumps({
            "name": safe_slug(dest.name),
            "version": "0.1.0",
            "private": True,
            "scripts": {"start": "node index.js"},
        }, ensure_ascii=False, indent=2) + "\n"
        files["index.js"] = (
            'console.log("Hola desde ' + dest.name + '");\n')
        files[".gitignore"] = "node_modules/\n"
    elif kind == "bash":
        files["main.sh"] = '#!/usr/bin/env bash\nset -euo pipefail\necho "Hola desde ' + dest.name + '"\n'
        files[".gitignore"] = "*.log\n"
    written = []
    for name, content in files.items():
        path = dest / name
        if path.exists():
            continue
        write_text_file(path, content)
        if name.endswith(".sh"):
            os.chmod(path, 0o755)
        written.append(name)
    return written


def load_tool_manifest(tools_dir: str | Path) -> list[dict]:
    path = Path(tools_dir) / "manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = data.get("tools", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    clean = []
    for item in items:
        if not isinstance(item, dict):
            continue
        file = item.get("file")
        if not isinstance(file, str):
            continue
        clean.append({
            "name": str(item.get("name") or Path(file).stem),
            "description": str(item.get("description") or ""),
            "file": file,
            "created": str(item.get("created") or ""),
            "model": str(item.get("model") or ""),
        })
    return clean


def save_tool_manifest(tools_dir: str | Path, items: list[dict]) -> None:
    path = Path(tools_dir) / "manifest.json"
    write_text_file(path, json.dumps({"tools": items}, ensure_ascii=False,
                                     indent=2) + "\n")


# ---------------------------------------------------------------------------
# Widgets reutilizables
# ---------------------------------------------------------------------------

class OutputView:
    """Área de texto con cabeceras, copia y limpieza."""

    def __init__(self, parent: tk.Widget, height: int = 12):
        self.frame = ttk.Frame(parent)
        self.text = scrolledtext.ScrolledText(
            self.frame, wrap="word", height=height,
            font=("DejaVu Sans Mono", 10), bg="#0e1317", fg="#dfe7ec",
            insertbackground="#dfe7ec", relief="flat", padx=8, pady=6,
        )
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("head", foreground="#7fd1b9",
                                font=("DejaVu Sans Mono", 10, "bold"))
        self.text.tag_configure("error", foreground="#ff9b8f")
        bar = ttk.Frame(self.frame)
        bar.pack(fill="x")
        ttk.Button(bar, text="Copiar", command=self.copy).pack(side="left", padx=(0, 4), pady=4)
        ttk.Button(bar, text="Limpiar", command=self.clear).pack(side="left", pady=4)

    def write(self, text: str, heading: str | None = None, clear: bool = False) -> None:
        self.text.configure(state="normal")
        if clear:
            self.text.delete("1.0", "end")
        if heading:
            self.text.insert("end", f"\n=== {heading} ===\n", "head")
        if text:
            tag = "error" if text.lstrip().lower().startswith(("error", "timeout")) else None
            self.text.insert("end", text if text.endswith("\n") else text + "\n", tag)
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def copy(self) -> None:
        content = self.text.get("1.0", "end-1c")
        if content:
            self.text.master.clipboard_clear()
            self.text.master.clipboard_append(content)


def make_tree(parent: tk.Widget, columns: list[tuple[str, str, int]],
              height: int = 10) -> tuple[ttk.Frame, ttk.Treeview]:
    frame = ttk.Frame(parent)
    names = [name for name, _title, _width in columns]
    tree = ttk.Treeview(frame, columns=names, show="headings", height=height,
                        selectmode="browse")
    for name, title, width in columns:
        tree.heading(name, text=title, anchor="w")
        tree.column(name, width=width, anchor="w", stretch=(name == names[-1]))
    scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    tree.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    tree.tag_configure("odd", background="#151d23")
    return frame, tree


class CodeEditor(ttk.Frame):
    """Editor de texto con números de línea, deshacer y búsqueda."""

    def __init__(self, parent: tk.Widget, path: Path, on_dirty=None):
        super().__init__(parent)
        self.path = Path(path)
        self.on_dirty = on_dirty
        self.dirty = False
        self._loading = False
        self._ignore_modified = False
        self._redraw_pending = False

        self.lines = tk.Canvas(self, width=48, bg="#0b0f13", highlightthickness=0)
        self.lines.pack(side="left", fill="y")
        self.text = tk.Text(
            self, wrap="none", undo=True, maxundo=-1, autoseparators=True,
            font=("DejaVu Sans Mono", 10), bg="#0e1317", fg="#dfe7ec",
            insertbackground="#dfe7ec", selectbackground="#2b6f5e",
            relief="flat", padx=8, pady=6, tabs=("4c",),
        )
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=lambda first, last: self._on_yscroll(
            first, last, scroll))
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.text.tag_configure("find", background="#7a5c1f", foreground="#ffffff")
        self.text.bind("<<Modified>>", self._on_modified)
        self.text.bind("<KeyRelease>", lambda _event: self._schedule_redraw())
        self.text.bind("<ButtonRelease-1>", lambda _event: self._schedule_redraw())
        self.text.bind("<Configure>", lambda _event: self._schedule_redraw())
        self.text.bind("<Tab>", self._insert_tab)

    def _insert_tab(self, _event=None):
        self.text.insert("insert", "    ")
        return "break"

    def _on_yscroll(self, first, last, scrollbar) -> None:
        scrollbar.set(first, last)
        self._schedule_redraw()

    def _schedule_redraw(self) -> None:
        if self._redraw_pending:
            return
        self._redraw_pending = True
        self.after(20, self._redraw)

    def _redraw(self) -> None:
        self._redraw_pending = False
        self.lines.delete("all")
        index = self.text.index("@0,0")
        font = ("DejaVu Sans Mono", 9)
        while True:
            info = self.text.dlineinfo(index)
            if info is None:
                break
            y = info[1]
            self.lines.create_text(42, y, anchor="ne",
                                   text=index.split(".")[0], fill="#5f7480",
                                   font=font)
            index = self.text.index(f"{index}+1line")
            if self.text.compare(index, ">=", "end-1c"):
                break

    def _on_modified(self, _event=None) -> None:
        if self._loading or self._ignore_modified:
            self.text.edit_modified(False)
            return
        if self.text.edit_modified():
            if not self.dirty:
                self.dirty = True
                if self.on_dirty:
                    self.on_dirty(self)
            self.text.edit_modified(False)

    def set_content(self, content: str) -> None:
        self._loading = True
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.text.edit_reset()
        self.text.edit_modified(False)
        self._loading = False
        self.dirty = False
        self._schedule_redraw()

    def get_content(self) -> str:
        return self.text.get("1.0", "end-1c")

    def selection(self) -> str:
        try:
            return self.text.get("sel.first", "sel.last")
        except tk.TclError:
            return ""

    def insert_text(self, content: str) -> None:
        self.text.insert("insert", content)
        self.text.see("insert")
        self.text.focus_set()

    def replace_selection(self, content: str) -> bool:
        try:
            self.text.delete("sel.first", "sel.last")
        except tk.TclError:
            return False
        self.text.insert("insert", content)
        return True

    def find(self, needle: str) -> bool:
        self.text.tag_remove("find", "1.0", "end")
        if not needle:
            return False
        start = self.text.index("insert")
        found = self.text.search(needle, start, nocase=True, stopindex="end")
        if not found:
            found = self.text.search(needle, "1.0", nocase=True, stopindex="end")
        if not found:
            return False
        end = f"{found}+{len(needle)}c"
        self.text.tag_add("find", found, end)
        self.text.mark_set("insert", end)
        self.text.see(found)
        self.text.focus_set()
        return True

    def mark_saved(self) -> None:
        self.dirty = False
        # Un <<Modified>> pendiente del último tecleo no debe volver a marcar
        # el archivo como modificado justo después de guardarlo.
        self._ignore_modified = True
        self.text.edit_modified(False)
        self.after_idle(lambda: setattr(self, "_ignore_modified", False))
        if self.on_dirty:
            self.on_dirty(self)


class TerminalPanel(ttk.Frame):
    """Terminal integrada con salida en vivo y botón de parada."""

    def __init__(self, parent: tk.Widget):
        super().__init__(parent)
        self.text = scrolledtext.ScrolledText(
            self, wrap="word", height=8, font=("DejaVu Sans Mono", 9),
            bg="#0b0f13", fg="#dfe7ec", insertbackground="#dfe7ec",
            relief="flat", padx=6, pady=4, state="disabled",
        )
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("cmd", foreground="#7fd1b9",
                                font=("DejaVu Sans Mono", 9, "bold"))
        self.text.tag_configure("err", foreground="#ff9b8f")
        self.queue: queue.Queue = queue.Queue()
        self.proc: subprocess.Popen | None = None
        self._running = False

    def append(self, text: str, tag: str | None = None) -> None:
        self.text.configure(state="normal")
        self.text.insert("end", text, tag)
        # Limita el crecimiento del widget en sesiones largas.
        if int(self.text.index("end-1c").split(".")[0]) > 6000:
            self.text.delete("1.0", "2000.0")
        self.text.see("end")
        self.text.configure(state="disabled")

    def run(self, command: str, cwd: str | Path, env: dict | None = None) -> bool:
        if self._running:
            messagebox.showinfo("Terminal", "Ya hay un comando en ejecución.",
                                parent=self.winfo_toplevel())
            return False
        self.append(f"\n$ {command}\n", "cmd")
        try:
            proc = subprocess.Popen(
                command, shell=True, executable="/bin/bash",
                cwd=str(cwd), env=env if env is not None else local_env(),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, start_new_session=True,
            )
        except OSError as exc:
            self.append(f"ERROR: {exc}\n", "err")
            return False
        self.proc = proc
        self._running = True
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        self.after(80, self._poll)
        return True

    def _reader(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self.queue.put(line)
        finally:
            self.queue.put(("__OIDE_END__", proc.wait()))

    def _poll(self) -> None:
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple) and item[0] == "__OIDE_END__":
                self._running = False
                self.proc = None
                code = item[1]
                self.append(f"[proceso terminado · código {code}]\n",
                            "err" if code else None)
                continue
            self.append(str(item))
        if self._running:
            self.after(80, self._poll)

    def stop(self) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            self.append("[no hay proceso en ejecución]\n", "err")
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            self.append("[enviado SIGTERM al grupo]\n", "cmd")
        except OSError as exc:
            self.append(f"[no se pudo detener: {exc}]\n", "err")

    def clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")


# ---------------------------------------------------------------------------
# Trabajador en segundo plano
# ---------------------------------------------------------------------------

class Worker:
    def __init__(self, app: "KitGUI"):
        self.app = app
        self.queue: queue.Queue = queue.Queue()
        self.busy = False
        self._scheduled = False

    def submit(self, label: str, fn, sink: OutputView | None = None,
               on_success=None, after=None) -> bool:
        if self.busy:
            messagebox.showinfo("Ocupado", "Hay una tarea en curso. Espera a que termine.",
                                parent=self.app)
            return False
        self.busy = True
        self.app.status_var.set("Trabajando: " + label.splitlines()[0])
        self.app.configure(cursor="watch")
        if sink:
            sink.write("", heading=label)
        thread = threading.Thread(
            target=self._target,
            args=(label, fn, sink, on_success, after),
            daemon=True,
        )
        thread.start()
        self._schedule()
        return True

    def _target(self, label, fn, sink, on_success, after) -> None:
        try:
            result = fn()
        except Exception as exc:  # se muestra en la GUI, no se pierde en un hilo
            result = f"ERROR: {exc}\n"
        self.queue.put((label, result, sink, on_success, after))

    def _schedule(self) -> None:
        if not self._scheduled:
            self._scheduled = True
            self.app.after(80, self._poll)

    def _poll(self) -> None:
        self._scheduled = False
        try:
            label, result, sink, on_success, after = self.queue.get_nowait()
        except queue.Empty:
            if self.busy:
                self._schedule()
            return
        self.busy = False
        self.app.configure(cursor="")
        self.app.status_var.set("Listo · local, perfil tareas")
        if sink:
            sink.write(str(result))
        if on_success:
            self.app.after(0, lambda: on_success(result))
        if after:
            self.app.after(1, after)
        if self.busy:
            self._schedule()


# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------

class BaseTab(ttk.Frame):
    def __init__(self, app: "KitGUI", title: str):
        super().__init__(app.notebook, padding=10)
        self.app = app
        app.notebook.add(self, text=title)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)


class ResumenTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Resumen")
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for text, command in (
            ("Actualizar todo", app.refresh_all),
            ("Estado", lambda: self.run(["status"], "Estado de Ollama")),
            ("Doctor", lambda: self.run(["doctor"], "Diagnóstico")),
            ("Config", lambda: self.run(["config"], "Configuración efectiva")),
            ("RAG", lambda: self.run(["rag", "list"], "Índice RAG")),
            ("Historial bench", lambda: self.run(["bench", "--history"], "Historial de benchmarks")),
        ):
            ttk.Button(top, text=text, command=command).pack(side="left", padx=(0, 6))

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew")
        self.status_out = OutputView(paned, height=24)
        self.config_out = OutputView(paned, height=24)
        paned.add(self.status_out.frame, weight=3)
        paned.add(self.config_out.frame, weight=2)

    def run(self, args: list[str], title: str) -> None:
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit(title + "\n" + cmd,
                               lambda: cli_text(args, timeout=90),
                               self.status_out)

    def refresh(self, after=None) -> None:
        cmd = pretty_command(build_cli_argv("status"))
        self.app.worker.submit("Estado\n" + cmd,
                               lambda: cli_text(["status"], timeout=90),
                               self.status_out,
                               after=after)

    def refresh_config(self, after=None) -> None:
        cmd = pretty_command(build_cli_argv("config"))
        self.app.worker.submit("Configuración\n" + cmd,
                               lambda: cli_text(["config"], timeout=30),
                               self.config_out, after=after)


class ModelosTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Modelos")
        self.rowconfigure(1, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(top, text="Actualizar", command=self.refresh).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Ver detalle", command=self.show).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Ver cargados", command=self.loaded).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Descargar modelo", command=self.stop).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Descargar todos", command=self.stop_all).pack(side="left")

        frame, self.tree = make_tree(self, [
            ("tag", "TAG", 190), ("desc", "DESCRIPCIÓN", 260),
            ("speed", "RENDIMIENTO", 130), ("use", "USO", 430),
        ], height=9)
        frame.grid(row=1, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda _e: self.show())
        self.output = OutputView(self, height=10)
        self.output.frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.rowconfigure(2, weight=1)

    def refresh(self, after=None) -> None:
        cmd = pretty_command(build_cli_argv("list"))
        self.app.worker.submit("Inventario\n" + cmd,
                               lambda: cli_text(["list"], timeout=30),
                               on_success=self._fill, after=after)

    def _fill(self, text: str) -> None:
        rows = parse_model_rows(str(text))
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(rows):
            self.tree.insert("", "end", values=row,
                             tags=("odd",) if index % 2 else ())
        self.app.model_names = [row[0] for row in rows]
        self.app.sync_model_combos()
        self.output.write(f"{len(rows)} modelos detectados.", heading="Inventario")

    def selected(self) -> str:
        item = self.tree.focus()
        if not item:
            messagebox.showinfo("Modelos", "Selecciona un modelo.", parent=self.app)
            return ""
        return str(self.tree.item(item, "values")[0])

    def show(self) -> None:
        model = self.selected()
        if not model:
            return
        args = ["show", model]
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit("Detalle " + model + "\n" + cmd,
                               lambda: cli_text(args, timeout=30), self.output)

    def loaded(self) -> None:
        cmd = "ollama ps"
        self.app.worker.submit("Modelos cargados\n" + cmd,
                               lambda: run_process_text(command="ollama ps", timeout=30),
                               self.output)

    def stop(self) -> None:
        model = self.selected()
        if not model:
            return
        cmd = pretty_command(build_cli_argv("stop", model))
        if not messagebox.askyesno("Confirmar", f"¿Descargar '{model}' de memoria?\n\n{cmd}",
                                   parent=self.app):
            return
        self.app.worker.submit("Descargando " + model + "\n" + cmd,
                               lambda: cli_text(["stop", model], timeout=60), self.output)

    def stop_all(self) -> None:
        cmd = pretty_command(build_cli_argv("stop", "--all"))
        if not messagebox.askyesno("Confirmar", "¿Descargar todos los modelos cargados?\n\n" + cmd,
                                   parent=self.app):
            return
        self.app.worker.submit("Descargando todos\n" + cmd,
                               lambda: cli_text(["stop", "--all"], timeout=60), self.output)


class ChatTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Chat")
        self.rowconfigure(1, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Modelo:").pack(side="left")
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, width=20,
                                        state="readonly")
        self.model_combo.pack(side="left", padx=(4, 12))
        app.model_combos.append(self.model_combo)

        ttk.Label(top, text="Sesión:").pack(side="left")
        self.session_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.session_var, width=18).pack(side="left", padx=(4, 12))
        ttk.Label(top, text="System:").pack(side="left")
        self.system_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.system_var, width=32).pack(side="left", padx=(4, 12))
        self.new_var = tk.BooleanVar()
        self.stats_var = tk.BooleanVar()
        ttk.Checkbutton(top, text="Nueva", variable=self.new_var).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(top, text="Stats", variable=self.stats_var).pack(side="left")

        self.output = OutputView(self, height=20)
        self.output.frame.grid(row=1, column=0, sticky="nsew")

        bottom = ttk.Frame(self)
        bottom.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        bottom.columnconfigure(0, weight=1)
        self.prompt = tk.Text(bottom, height=3, wrap="word", font=("DejaVu Sans", 11),
                              bg="#10181e", fg="#e6eef3", insertbackground="#e6eef3",
                              relief="flat", padx=8, pady=6)
        self.prompt.grid(row=0, column=0, sticky="ew")
        self.prompt.bind("<Control-Return>", lambda _e: self.send())
        actions = ttk.Frame(bottom)
        actions.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        ttk.Button(actions, text="Enviar", command=self.send).pack(fill="x")
        ttk.Button(actions, text="Limpiar", command=self.output.clear).pack(fill="x", pady=(4, 0))
        ttk.Label(bottom, text="Ctrl+Enter para enviar · modelo local, sin streaming",
                  foreground="#7f8c96").grid(row=1, column=0, sticky="w", pady=(4, 0))

    def send(self) -> None:
        text = self.prompt.get("1.0", "end").strip()
        if not text:
            messagebox.showinfo("Chat", "Escribe una pregunta.", parent=self.app)
            return
        model = self.model_var.get() or DEFAULT_MODEL
        cmd = build_chat_argv(model, text, self.session_var.get().strip(),
                              self.new_var.get(), self.system_var.get().strip(),
                              self.stats_var.get())
        shown = pretty_command(cmd)
        self.prompt.delete("1.0", "end")
        self.output.write(f"tú> {text}\n", heading=f"{model} · {pretty_command(cmd[:-1])} …")
        self.app.worker.submit("Chat local\n" + shown,
                               lambda: run_process_text(cmd, timeout=gui_timeout()),
                               self.output,
                               after=self._after_chat)

    def _after_chat(self) -> None:
        if self.session_var.get().strip():
            self.app.after(50, self.app.sessions_tab.refresh)


class SesionesTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Sesiones")
        self.rowconfigure(1, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for text, command in (
            ("Actualizar", self.refresh),
            ("Ver mensajes", self.show),
            ("Última", self.last),
            ("Reanudar", self.resume),
            ("Borrar", self.clear),
        ):
            ttk.Button(top, text=text, command=command).pack(side="left", padx=(0, 6))

        frame, self.tree = make_tree(self, [
            ("name", "SESIÓN", 220), ("msgs", "MSGS", 70),
            ("model", "MODELO", 320), ("updated", "ACTUALIZADA", 200),
        ], height=12)
        frame.grid(row=1, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda _e: self.show())
        self.output = OutputView(self, height=10)
        self.output.frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.rowconfigure(2, weight=1)
        self.refresh()

    def refresh(self, after=None) -> None:
        rows = session_rows()
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(rows):
            self.tree.insert("", "end", values=(
                row["name"], row["msgs"], row["model"], row["updated"]),
                tags=("odd",) if index % 2 else ())
        self.output.write(f"{len(rows)} sesiones en {SESSIONS_DIR}", heading="Sesiones")
        if after:
            self.app.after(1, after)

    def selected(self) -> str:
        item = self.tree.focus()
        if not item:
            messagebox.showinfo("Sesiones", "Selecciona una sesión.", parent=self.app)
            return ""
        return str(self.tree.item(item, "values")[0])

    def show(self) -> None:
        name = self.selected()
        if not name:
            return
        args = ["session", "show", name]
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit("Mensajes de " + name + "\n" + cmd,
                               lambda: cli_text(args, timeout=30), self.output)

    def last(self) -> None:
        args = ["session", "last"]
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit("Última sesión\n" + cmd,
                               lambda: cli_text(args, timeout=30), self.output)

    def resume(self) -> None:
        name = self.selected()
        if not name:
            return
        args = ["session", "resume", name]
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit("Reanudar " + name + "\n" + cmd,
                               lambda: cli_text(args, timeout=30), self.output)

    def clear(self) -> None:
        name = self.selected()
        if not name:
            return
        args = ["session", "clear", name, "--yes"]
        cmd = pretty_command(build_cli_argv(*args))
        if not messagebox.askyesno("Confirmar", f"¿Borrar la sesión '{name}'?\n\n{cmd}",
                                   parent=self.app):
            return
        self.app.worker.submit("Borrando " + name + "\n" + cmd,
                               lambda: cli_text(args, timeout=30), self.output,
                               after=self.refresh)


class FlujosTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Flujos")
        self.rowconfigure(3, weight=1)
        form = ttk.Frame(self)
        form.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Modo:").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value="map")
        ttk.Combobox(form, textvariable=self.mode_var, state="readonly", width=12,
                     values=["map", "slide", "classify", "ask"]).grid(row=0, column=1, sticky="w")
        ttk.Label(form, text="Modelo:").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        combo = ttk.Combobox(form, textvariable=self.model_var, width=20, state="readonly")
        combo.grid(row=0, column=3, sticky="w", padx=(4, 0))
        app.model_combos.append(combo)

        ttk.Label(form, text="Archivo:").grid(row=1, column=0, sticky="w")
        self.path_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.path_var).grid(row=1, column=1, columnspan=3,
                                                         sticky="ew", pady=3)
        ttk.Button(form, text="...", width=4, command=self.pick).grid(row=1, column=3,
                                                                      sticky="e")
        ttk.Label(form, text="Prompt / pregunta:").grid(row=2, column=0, sticky="w")
        self.prompt_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.prompt_var).grid(row=2, column=1, columnspan=3,
                                                           sticky="ew", pady=3)
        ttk.Label(form, text="Etiquetas:").grid(row=3, column=0, sticky="w")
        self.labels_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.labels_var).grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(form, text="Carry:").grid(row=3, column=2, sticky="w", padx=(12, 0))
        self.carry_var = tk.StringVar(value="300")
        ttk.Spinbox(form, from_=0, to=2000, textvariable=self.carry_var,
                    width=7).grid(row=3, column=3, sticky="w", padx=(4, 0))
        ttk.Label(form, text="Límite:").grid(row=4, column=0, sticky="w")
        self.limit_var = tk.StringVar(value="0")
        ttk.Spinbox(form, from_=0, to=1000, textvariable=self.limit_var,
                    width=7).grid(row=4, column=1, sticky="w", pady=3)
        ttk.Label(form, text="Salida:").grid(row=4, column=2, sticky="w", padx=(12, 0))
        self.out_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.out_var, width=20).grid(row=4, column=3,
                                                                  sticky="ew", padx=(4, 0))
        self.restart_var = tk.BooleanVar()
        ttk.Checkbutton(form, text="Reiniciar estado", variable=self.restart_var).grid(
            row=5, column=0, sticky="w", pady=(4, 0))
        actions = ttk.Frame(form)
        actions.grid(row=5, column=1, columnspan=3, sticky="e")
        ttk.Button(actions, text="Actualizar", command=self.refresh).pack(side="left", padx=(0, 6))
        ttk.Button(actions, text="Ver informe", command=self.report).pack(side="left", padx=(0, 6))
        ttk.Button(actions, text="Abrir carpeta", command=self.open_folder).pack(side="left",
                                                                                padx=(0, 6))
        ttk.Button(actions, text="Ejecutar flujo", command=self.run).pack(side="left")

        frame, self.tree = make_tree(self, [
            ("name", "TRABAJO", 260), ("mode", "MODO", 90),
            ("model", "MODELO", 170), ("done", "FRAG.", 70),
            ("prompt", "PROMPT", 500),
        ], height=8)
        frame.grid(row=1, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda _e: self.report())
        self.output = OutputView(self, height=10)
        self.output.frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)
        self.refresh()

    def pick(self) -> None:
        path = filedialog.askopenfilename(initialdir=str(HOME), title="Archivo para el flujo")
        if path:
            self.path_var.set(path)

    def refresh(self, after=None) -> None:
        rows = flow_rows()
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(rows):
            self.tree.insert("", "end", values=(
                row["name"], row["mode"], row["model"], row["done"], row["prompt"]),
                tags=("odd",) if index % 2 else ())
        self.output.write(f"{len(rows)} trabajos en {FLOW_DIR}", heading="Flujos")
        if after:
            self.app.after(1, after)

    def selected(self) -> dict[str, object] | None:
        item = self.tree.focus()
        if not item:
            messagebox.showinfo("Flujos", "Selecciona un trabajo.", parent=self.app)
            return None
        name = str(self.tree.item(item, "values")[0])
        return next((row for row in flow_rows() if row["name"] == name), None)

    def report(self) -> None:
        row = self.selected()
        if not row:
            return
        report = Path(str(row["job"])) / "report.md"
        if not report.is_file():
            self.output.write(f"Sin informe todavía: {report}", heading="Informe")
            return
        self.output.write(report.read_text(encoding="utf-8"), heading=str(report))

    def open_folder(self) -> None:
        row = self.selected()
        if not row:
            return
        subprocess.Popen(["xdg-open", str(row["job"])], env=local_env(),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def run(self) -> None:
        mode = self.mode_var.get()
        path = self.path_var.get().strip()
        if not path or not Path(path).expanduser().is_file():
            messagebox.showerror("Flujos", "Indica un archivo existente.", parent=self.app)
            return
        if mode == "classify" and not self.labels_var.get().strip():
            messagebox.showerror("Flujos", "classify necesita etiquetas.", parent=self.app)
            return
        argv = build_flow_argv(
            mode, str(Path(path).expanduser()), self.prompt_var.get().strip(),
            self.labels_var.get().strip(), int(self.carry_var.get() or 0),
            int(self.limit_var.get() or 0), self.out_var.get().strip(),
            self.restart_var.get(), self.model_var.get() or DEFAULT_MODEL,
        )
        shown = pretty_command(argv)
        if not messagebox.askyesno(
            "Confirmar flujo local",
            "Se ejecutará un flujo local con el modelo seleccionado.\n"
            "Puede tardar varios minutos y no usa créditos.\n\n" + shown,
            parent=self.app,
        ):
            return
        self.app.worker.submit("Flujo " + mode + "\n" + shown,
                               lambda: run_process_text(argv, timeout=1800),
                               self.output, after=self.refresh)


class ComandosTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Comandos")
        self.rowconfigure(1, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Buscar:").pack(side="left")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_a: self._fill())
        ttk.Entry(top, textvariable=self.search_var, width=28).pack(side="left", padx=(4, 12))
        ttk.Button(top, text="Actualizar", command=self.refresh).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Ver comando", command=self.view).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Ejecutar", command=self.run).pack(side="left")
        ttk.Label(top, text="Solo entradas de solo lectura",
                  foreground="#7f8c96").pack(side="right")

        frame, self.tree = make_tree(self, [
            ("key", "CLAVE", 190), ("cmd", "COMANDO", 560), ("desc", "DESCRIPCIÓN", 420),
        ], height=14)
        frame.grid(row=1, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda _e: self.view())
        self.output = OutputView(self, height=9)
        self.output.frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.rowconfigure(2, weight=1)
        self.entries = catalog_entries()
        self._fill()

    def refresh(self, after=None) -> None:
        self.entries = catalog_entries()
        self._fill()
        self.output.write(f"{len(self.entries)} comandos permitidos en {CATALOG_PATH}",
                          heading="Catálogo")
        if after:
            self.app.after(1, after)

    def _fill(self) -> None:
        needle = self.search_var.get().strip().lower()
        self.tree.delete(*self.tree.get_children())
        for index, entry in enumerate(self.entries):
            haystack = " ".join(entry.values()).lower()
            if needle and needle not in haystack:
                continue
            self.tree.insert("", "end", values=(entry["key"], entry["cmd"], entry["desc"]),
                             tags=("odd",) if index % 2 else ())

    def selected(self) -> dict[str, str] | None:
        item = self.tree.focus()
        if not item:
            messagebox.showinfo("Comandos", "Selecciona un comando.", parent=self.app)
            return None
        key = str(self.tree.item(item, "values")[0])
        return next((entry for entry in self.entries if entry["key"] == key), None)

    def view(self) -> None:
        entry = self.selected()
        if not entry:
            return
        self.output.write(f"{entry['key']}: {entry['cmd']}\n{entry['desc']}",
                          heading="Comando")

    def run(self) -> None:
        entry = self.selected()
        if not entry:
            return
        if not messagebox.askyesno(
            "Confirmar comando",
            "¿Ejecutar esta entrada de solo lectura?\n\n" + entry["cmd"],
            parent=self.app,
        ):
            return
        self.app.worker.submit("Comando " + entry["key"] + "\n" + entry["cmd"],
                               lambda: run_process_text(command=entry["cmd"], timeout=180),
                               self.output)


class RegistroTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Registro")
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for text, command in (
            ("Debug 20", lambda: self.run(["debug", "-n", "20"], "Últimos 20 eventos")),
            ("Debug completo", lambda: self.run(["debug", "--full", "-n", "40"], "Debug completo")),
            ("Historial bench", lambda: self.run(["bench", "--history"], "Historial de benchmarks")),
            ("Actualizar", self.refresh),
            ("Limpiar log", self.clear),
        ):
            ttk.Button(top, text=text, command=command).pack(side="left", padx=(0, 6))
        self.output = OutputView(self, height=26)
        self.output.frame.grid(row=1, column=0, sticky="nsew")
        self.output.write(f"Archivo: {DEBUG_LOG}", heading="Registro")

    def run(self, args: list[str], title: str) -> None:
        cmd = pretty_command(build_cli_argv(*args))
        self.app.worker.submit(title + "\n" + cmd,
                               lambda: cli_text(args, timeout=60), self.output)

    def refresh(self, after=None) -> None:
        self.run(["debug", "-n", "20"], "Últimos 20 eventos")
        if after:
            self.app.after(1, after)

    def clear(self) -> None:
        cmd = pretty_command(build_cli_argv("debug", "--clear"))
        if not messagebox.askyesno("Confirmar", "¿Borrar el registro de debug?\n\n" + cmd,
                                   parent=self.app):
            return
        self.app.worker.submit("Borrando registro\n" + cmd,
                               lambda: cli_text(["debug", "--clear"], timeout=30),
                               self.output, after=self.refresh)


class RAGTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "RAG")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        form = ttk.Frame(self)
        form.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Pregunta:").grid(row=0, column=0, sticky="w")
        self.question_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.question_var).grid(
            row=0, column=1, columnspan=4, sticky="ew", padx=(4, 8))
        ttk.Button(form, text="Preguntar", command=self.ask).grid(row=0, column=5)

        ttk.Label(form, text="Modelo:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.model_var = tk.StringVar(value="nemotron3:gpu")
        combo = ttk.Combobox(form, textvariable=self.model_var, width=20, state="readonly")
        combo.grid(row=1, column=1, sticky="w", padx=(4, 8), pady=(6, 0))
        app.model_combos.append(combo)
        ttk.Label(form, text="Embeddings:").grid(row=1, column=2, sticky="w", pady=(6, 0))
        self.embed_var = tk.StringVar(value="qwen:gpu")
        ttk.Combobox(form, textvariable=self.embed_var, state="readonly", width=16,
                     values=["qwen:gpu", "qwen35:embed"]).grid(
            row=1, column=3, sticky="w", padx=(4, 8), pady=(6, 0))
        ttk.Label(form, text="k:").grid(row=1, column=4, sticky="w", pady=(6, 0))
        self.k_var = tk.StringVar(value="3")
        ttk.Spinbox(form, from_=1, to=12, textvariable=self.k_var, width=5).grid(
            row=1, column=5, sticky="w", pady=(6, 0))
        self.min_var = tk.StringVar(value="0.0")
        self.ctx_var = tk.StringVar(value="3600")
        ttk.Label(form, text="Min score:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(form, textvariable=self.min_var, width=8).grid(row=2, column=1, sticky="w", padx=(4, 8))
        ttk.Label(form, text="Contexto:").grid(row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Entry(form, textvariable=self.ctx_var, width=8).grid(row=2, column=3, sticky="w", padx=(4, 8))

        paths_frame = ttk.LabelFrame(self, text="Archivos para el índice", padding=6)
        paths_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        paths_frame.columnconfigure(0, weight=1)
        list_frame = ttk.Frame(paths_frame)
        list_frame.grid(row=0, column=0, sticky="nsew")
        self.paths = tk.Listbox(list_frame, height=4, selectmode="extended",
                                bg="#10181e", fg="#dfe7ec", font=("DejaVu Sans Mono", 10))
        self.paths.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(list_frame, orient="vertical",
                               command=self.paths.yview)
        scroll.pack(side="right", fill="y")
        self.paths.configure(yscrollcommand=scroll.set)
        actions = ttk.Frame(paths_frame)
        actions.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        for text, command in (
            ("Añadir archivo", self.add_files),
            ("Añadir carpeta", self.add_folder),
            ("Quitar", self.remove_paths),
            ("Indexar", self.index),
            ("Ver índice", self.refresh),
            ("Limpiar índice", self.clear),
        ):
            ttk.Button(actions, text=text, command=command).pack(fill="x", pady=1)

        self.output = OutputView(self, height=12)
        self.output.frame.grid(row=2, column=0, sticky="nsew")

    def add_files(self) -> None:
        paths = filedialog.askopenfilename(initialdir=str(HOME), multiple=True,
                                           title="Archivos para indexar")
        for path in (paths or ()):
            if path not in self.paths.get(0, "end"):
                self.paths.insert("end", path)

    def add_folder(self) -> None:
        path = filedialog.askdirectory(initialdir=str(HOME), title="Carpeta para indexar")
        if path and path not in self.paths.get(0, "end"):
            self.paths.insert("end", path)

    def remove_paths(self) -> None:
        for index in reversed(self.paths.curselection()):
            self.paths.delete(index)

    def refresh(self, after=None) -> None:
        cmd = pretty_command(build_cli_argv("rag", "list"))
        self.app.worker.submit("Índice RAG\n" + cmd,
                               lambda: cli_text(["rag", "list"], timeout=30),
                               self.output, after=after)

    def ask(self) -> None:
        question = self.question_var.get().strip()
        if not question:
            messagebox.showinfo("RAG", "Escribe una pregunta.", parent=self.app)
            return
        argv = build_rag_ask_argv(
            question, self.model_var.get() or "nemotron3:gpu",
            self.embed_var.get() or "qwen:gpu", int(self.k_var.get() or 3),
            float(self.min_var.get() or 0), int(self.ctx_var.get() or 3600),
        )
        self.app.worker.submit("Pregunta RAG\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=gui_timeout()),
                               self.output)

    def index(self) -> None:
        paths = list(self.paths.get(0, "end"))
        if not paths:
            messagebox.showinfo("RAG", "Añade al menos un archivo o carpeta.", parent=self.app)
            return
        argv = build_cli_argv("rag", "index", *paths,
                              "--embed-model", self.embed_var.get() or "qwen:gpu")
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar índice",
                                   "¿Reconstruir el índice RAG con estos archivos?\n\n" + shown,
                                   parent=self.app):
            return
        self.app.worker.submit("Indexando\n" + shown,
                               lambda: run_process_text(argv, timeout=1200),
                               self.output, after=self.refresh)

    def clear(self) -> None:
        argv = build_cli_argv("rag", "clear", "--yes")
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar", "¿Borrar el índice RAG actual?\n\n" + shown,
                                   parent=self.app):
            return
        self.app.worker.submit("Borrando índice\n" + shown,
                               lambda: cli_text(["rag", "clear", "--yes"], timeout=30),
                               self.output, after=self.refresh)


class AccionesTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Acciones")
        self.rowconfigure(1, weight=1)
        self.last_action_key = ""
        self.last_action_cmd = ""

        self.inner = ttk.Notebook(self)
        self.inner.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.act_frame = ttk.Frame(self.inner, padding=8)
        self.run_frame = ttk.Frame(self.inner, padding=8)
        self.code_frame = ttk.Frame(self.inner, padding=8)
        self.inner.add(self.act_frame, text="Act")
        self.inner.add(self.run_frame, text="Run")
        self.inner.add(self.code_frame, text="Code")
        self._build_act(app)
        self._build_run(app)
        self._build_code(app)

        self.output = OutputView(self, height=13)
        self.output.frame.grid(row=1, column=0, sticky="nsew")

    @staticmethod
    def _model(frame, app, row: int, column: int) -> ttk.Combobox:
        ttk.Label(frame, text="Modelo:").grid(row=row, column=column, sticky="w")
        combo = ttk.Combobox(frame, width=20, state="readonly",
                             values=["automático", DEFAULT_MODEL, "nemotron3:gpu"])
        combo.set("automático")
        combo.grid(row=row, column=column + 1, sticky="w", padx=(4, 8))
        app.optional_model_combos.append(combo)
        return combo

    def _build_act(self, app) -> None:
        frame = self.act_frame
        ttk.Label(frame, text="Instrucción:").grid(row=0, column=0, sticky="w")
        self.act_text = tk.StringVar(value="muestra la fecha")
        ttk.Entry(frame, textvariable=self.act_text, width=46).grid(
            row=0, column=1, columnspan=3, sticky="ew", padx=(4, 8))
        self.act_model = self._model(frame, app, 1, 0)

        ttk.Label(frame, text="Catálogo:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.act_catalog = ttk.Combobox(frame, state="readonly", width=24,
                                        values=all_catalog_names() or ["date"])
        self.act_catalog.set("date")
        self.act_catalog.grid(row=2, column=1, sticky="w", padx=(4, 8), pady=(6, 0))
        ttk.Button(frame, text="Usar", command=self.act_use_catalog).grid(
            row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Button(frame, text="Ver catálogo", command=self.act_list).grid(
            row=2, column=3, sticky="w", pady=(6, 0))
        ttk.Button(frame, text="Simular", command=self.act_simulate).grid(
            row=3, column=1, sticky="w", pady=(8, 0))
        ttk.Button(frame, text="Ejecutar segura", command=self.act_execute).grid(
            row=3, column=2, sticky="w", pady=(8, 0))
        ttk.Label(frame, text="Simular primero: solo se ejecutan entradas de solo lectura.",
                  foreground="#7f8c96").grid(row=4, column=1, columnspan=3, sticky="w", pady=(6, 0))

    def _build_run(self, app) -> None:
        frame = self.run_frame
        ttk.Label(frame, text="Petición:").grid(row=0, column=0, sticky="w")
        self.run_text = tk.StringVar()
        ttk.Entry(frame, textvariable=self.run_text, width=50).grid(
            row=0, column=1, columnspan=3, sticky="ew", padx=(4, 8))
        ttk.Label(frame, text="Intención:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.run_intent = ttk.Combobox(frame, state="readonly", width=14,
                                       values=["automático", "act", "rag", "chat"])
        self.run_intent.set("automático")
        self.run_intent.grid(row=1, column=1, sticky="w", padx=(4, 8), pady=(6, 0))
        self.run_model = self._model(frame, app, 1, 2)
        ttk.Button(frame, text="Simular", command=self.run_simulate).grid(
            row=2, column=1, sticky="w", pady=(8, 0))
        ttk.Button(frame, text="Ejecutar chat/RAG", command=self.run_execute).grid(
            row=2, column=2, sticky="w", pady=(8, 0))
        ttk.Label(frame, text="act y automático solo se simulan: usa Acciones para elegir una entrada segura.",
                  foreground="#7f8c96").grid(row=3, column=1, columnspan=3, sticky="w", pady=(6, 0))

    def _build_code(self, app) -> None:
        frame = self.code_frame
        ttk.Label(frame, text="Acción:").grid(row=0, column=0, sticky="w")
        self.code_action = ttk.Combobox(frame, state="readonly", width=14,
                                        values=["review", "tests", "explain", "commit"])
        self.code_action.set("review")
        self.code_action.grid(row=0, column=1, sticky="w", padx=(4, 8))
        self.code_model = self._model(frame, app, 0, 2)
        ttk.Label(frame, text="Archivo:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.code_path = tk.StringVar()
        ttk.Entry(frame, textvariable=self.code_path, width=46).grid(
            row=1, column=1, columnspan=2, sticky="ew", padx=(4, 8), pady=(6, 0))
        ttk.Button(frame, text="...", width=4, command=self.code_pick).grid(
            row=1, column=3, sticky="w", pady=(6, 0))
        self.code_start = tk.StringVar(value="1")
        self.code_lines = tk.StringVar(value="120")
        ttk.Label(frame, text="Desde:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Spinbox(frame, from_=1, to=9999, textvariable=self.code_start,
                    width=7).grid(row=2, column=1, sticky="w", padx=(4, 8))
        ttk.Label(frame, text="Líneas:").grid(row=2, column=2, sticky="w")
        ttk.Spinbox(frame, from_=1, to=999, textvariable=self.code_lines,
                    width=7).grid(row=2, column=3, sticky="w", padx=(4, 8))
        self.code_schema_var = tk.BooleanVar()
        self.code_stats_var = tk.BooleanVar()
        ttk.Checkbutton(frame, text="Sin JSON Schema", variable=self.code_schema_var).grid(
            row=3, column=1, sticky="w", pady=(6, 0))
        ttk.Checkbutton(frame, text="Stats", variable=self.code_stats_var).grid(
            row=3, column=2, sticky="w", pady=(6, 0))
        ttk.Button(frame, text="Preparar prompt", command=self.code_prepare).grid(
            row=4, column=1, sticky="w", pady=(8, 0))
        ttk.Button(frame, text="Ejecutar", command=self.code_execute).grid(
            row=4, column=2, sticky="w", pady=(8, 0))

    def act_use_catalog(self) -> None:
        key = self.act_catalog.get()
        if key:
            self.act_text.set(key)

    def act_list(self) -> None:
        self.app.worker.submit("Catálogo de acciones\n" +
                               pretty_command(build_cli_argv("act", "--list")),
                               lambda: cli_text(["act", "--list"], timeout=30),
                               self.output)

    def act_simulate(self) -> None:
        text = self.act_text.get().strip()
        if not text:
            messagebox.showinfo("Act", "Escribe una instrucción.", parent=self.app)
            return
        argv = build_act_argv(text, self.act_model.get(), dry_run=True)
        self.app.worker.submit("Simular acción\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=180),
                               self.output, on_success=self._act_parsed)

    def _act_parsed(self, result) -> None:
        key = parse_act_choice(str(result))
        allowed = {entry["key"]: entry["cmd"] for entry in catalog_entries()}
        self.last_action_key = key if key in allowed else ""
        self.last_action_cmd = allowed.get(key, "")
        if self.last_action_key:
            self.output.write(f"Acción permitida: {key} -> {self.last_action_cmd}\n"
                              "Puedes ejecutarla con 'Ejecutar segura'.",
                              heading="Resultado")
        elif key:
            self.output.write(f"La acción '{key}' no está en la lista blanca de la GUI. "
                              "Ejecútala desde la terminal si procede.", heading="Resultado")

    def act_execute(self) -> None:
        if not self.last_action_key:
            messagebox.showinfo("Act", "Simula primero y elige una acción permitida.",
                                parent=self.app)
            return
        if not messagebox.askyesno("Confirmar acción",
                                   "¿Ejecutar esta entrada de solo lectura?\n\n" +
                                   self.last_action_cmd, parent=self.app):
            return
        self.app.worker.submit("Acción " + self.last_action_key + "\n" + self.last_action_cmd,
                               lambda: run_process_text(command=self.last_action_cmd,
                                                        timeout=180),
                               self.output)

    def run_simulate(self) -> None:
        text = self.run_text.get().strip()
        if not text:
            messagebox.showinfo("Run", "Escribe una petición.", parent=self.app)
            return
        argv = build_run_argv(text, self.run_intent.get(), self.run_model.get(),
                              dry_run=True)
        self.app.worker.submit("Simular enrutador\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=180), self.output)

    def run_execute(self) -> None:
        text = self.run_text.get().strip()
        if not text:
            messagebox.showinfo("Run", "Escribe una petición.", parent=self.app)
            return
        intent = self.run_intent.get()
        if intent in ("act", "automático"):
            messagebox.showinfo(
                "Run", "El enrutador podría elegir act. Simula primero y ejecuta "
                "solo entradas permitidas desde la pestaña Acciones.", parent=self.app)
            return
        argv = build_run_argv(text, intent, self.run_model.get(), dry_run=False)
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar", "¿Ejecutar esta petición local?\n\n" + shown,
                                   parent=self.app):
            return
        self.app.worker.submit("Enrutador " + intent + "\n" + shown,
                               lambda: run_process_text(argv, timeout=gui_timeout()), self.output)

    def code_pick(self) -> None:
        path = filedialog.askopenfilename(initialdir=str(HOME), title="Archivo de código")
        if path:
            self.code_path.set(path)

    def code_argv(self, dry_run: bool) -> list[str]:
        action = self.code_action.get()
        raw = self.code_path.get().strip()
        paths = []
        if raw:
            target = Path(raw).expanduser()
            if action != "commit" and not target.exists():
                raise SystemExit(f"No existe: {target}")
            paths = [str(target)]
        return build_code_argv(
            action, paths, self.code_model.get(),
            int(self.code_start.get() or 1), int(self.code_lines.get() or 120),
            dry_run=dry_run, no_schema=self.code_schema_var.get(),
            stats=self.code_stats_var.get(),
        )

    def code_prepare(self) -> None:
        try:
            argv = self.code_argv(dry_run=True)
        except SystemExit as exc:
            messagebox.showerror("Code", str(exc), parent=self.app)
            return
        self.app.worker.submit("Preparar prompt\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=120), self.output)

    def code_execute(self) -> None:
        try:
            argv = self.code_argv(dry_run=False)
        except SystemExit as exc:
            messagebox.showerror("Code", str(exc), parent=self.app)
            return
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar", "¿Ejecutar esta acción de código?\n\n" + shown,
                                   parent=self.app):
            return
        self.app.worker.submit("Code " + self.code_action.get() + "\n" + shown,
                               lambda: run_process_text(argv, timeout=gui_timeout()), self.output)


class AgenteTab(BaseTab):
    """Agente de una sola tarea: sin REPL, sin --yes y sin --allow-dangerous."""

    def __init__(self, app):
        super().__init__(app, "Agente")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        form = ttk.LabelFrame(self, text="Tarea para el agente", padding=8)
        form.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Petición:").grid(row=0, column=0, sticky="w")
        self.prompt = tk.StringVar()
        ttk.Entry(form, textvariable=self.prompt).grid(
            row=0, column=1, columnspan=3, sticky="ew", padx=(4, 8))
        ttk.Label(form, text="Modelo:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        # El bucle del agente necesita un modelo que siga el JSON Schema; los
        # pequeños (gemma3:q4, gemma3:1b...) se quedan en respuestas vacías.
        self.model_var = tk.StringVar(value=REASONING_MODEL)
        combo = ttk.Combobox(form, textvariable=self.model_var, width=20, state="readonly",
                             values=["automático", REASONING_MODEL])
        combo.grid(row=1, column=1, sticky="w", padx=(4, 8), pady=(6, 0))
        app.agent_model_combos.append(combo)
        ttk.Label(form, text="recomendado: nemotron3:gpu",
                  foreground="#7f8c96").grid(row=1, column=3, sticky="w", pady=(6, 0))
        self.reasoning_var = tk.BooleanVar()
        ttk.Checkbutton(form, text="Usar respaldo (--reasoning)",
                        variable=self.reasoning_var).grid(
            row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Label(form, text="Pasos:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.steps_var = tk.StringVar(value="4")
        ttk.Spinbox(form, from_=1, to=12, textvariable=self.steps_var,
                    width=6).grid(row=2, column=1, sticky="w", padx=(4, 8), pady=(6, 0))
        ttk.Label(form, text="Raíz:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.root_var = tk.StringVar(value=str(HOME))
        ttk.Entry(form, textvariable=self.root_var).grid(
            row=3, column=1, sticky="ew", padx=(4, 8), pady=(6, 0))
        ttk.Button(form, text="...", width=4, command=self.pick_root).grid(
            row=3, column=2, sticky="w", pady=(6, 0))
        ttk.Label(form, text="Sesión (opcional):").grid(row=4, column=0, sticky="w", pady=(6, 0))
        self.session_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.session_var).grid(
            row=4, column=1, sticky="ew", padx=(4, 8), pady=(6, 0))

        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="w", pady=(0, 8))
        ttk.Button(bar, text="Simular", command=self.simulate).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Ejecutar tarea", command=self.execute).pack(side="left")
        ttk.Label(bar, text="  ·  razonamiento visible; escrituras y bash piden confirmación en terminal",
                  foreground="#7f8c96").pack(side="left")

        self.output = OutputView(self, height=13)
        self.output.frame.grid(row=2, column=0, sticky="nsew")

    def argv(self) -> list[str]:
        return build_agent_argv(
            self.prompt.get().strip(), self.root_var.get().strip(),
            self.model_var.get(), self.session_var.get().strip(),
            int(self.steps_var.get() or 4), self.reasoning_var.get(),
        )

    def pick_root(self) -> None:
        path = filedialog.askdirectory(initialdir=self.root_var.get() or str(HOME),
                                       title="Carpeta de trabajo del agente")
        if path:
            self.root_var.set(path)

    def simulate(self) -> None:
        if not self.prompt.get().strip():
            messagebox.showinfo("Agente", "Escribe una petición.", parent=self.app)
            return
        self.output.write(pretty_command(self.argv()), heading="Comando simulado")

    def execute(self) -> None:
        if not self.prompt.get().strip():
            messagebox.showinfo("Agente", "Escribe una petición.", parent=self.app)
            return
        argv = self.argv()
        if not messagebox.askyesno("Confirmar tarea",
                                   "¿Ejecutar esta tarea local?\n\n" + pretty_command(argv),
                                   parent=self.app):
            return
        # El bucle con nemotron3:gpu tarda 3-4 min (medido: ~215 s); el límite
        # genérico de 300 s se quedaba corto en ejecuciones más lentas.
        self.app.worker.submit(
            "Agente · tarea única\n" + pretty_command(argv),
            lambda: run_process_text(argv, timeout=900), self.output,
        )


class IdeTab(BaseTab):
    """IDE ligero: archivos, editor, terminal, IA local/nube y forja de herramientas."""

    def __init__(self, app):
        super().__init__(app, "IDE")
        state = load_ide_state()
        self.root_path = Path(state["root"]).expanduser().resolve()
        self.recent = [p for p in state["recent"] if Path(p).is_dir()]
        self.last_ai = ""
        self._forge_desc = ""
        self._editors: dict[str, CodeEditor] = {}
        self._loaded_dirs: set[str] = set()
        self._tool_files: dict[str, str] = {}
        self._local_models = [DEFAULT_MODEL, REASONING_MODEL]
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_top(state)
        self._build_main()
        self.refresh_tree()
        self.refresh_tools()
        self._provider_changed()
        self.app.bind_all("<Control-s>", self._hotkey_save, add="+")

    # -- construcción -------------------------------------------------------
    def _build_top(self, state: dict) -> None:
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Proyecto:").grid(row=0, column=0, sticky="w")
        self.root_var = tk.StringVar(value=str(self.root_path))
        entry = ttk.Entry(top, textvariable=self.root_var)
        entry.grid(row=0, column=1, sticky="ew", padx=4)
        entry.bind("<Return>", lambda _event: self.set_root(self.root_var.get()))
        ttk.Button(top, text="Abrir", command=self.choose_root).grid(
            row=0, column=2, padx=2)
        ttk.Button(top, text="Nuevo", command=self.new_project).grid(
            row=0, column=3, padx=2)
        ttk.Button(top, text="Refrescar", command=self.refresh_tree).grid(
            row=0, column=4, padx=2)
        self.kind_var = tk.StringVar(value=project_kind(self.root_path))
        ttk.Label(top, textvariable=self.kind_var, foreground="#7fd1b9").grid(
            row=0, column=5, padx=(8, 0))
        self.recent_var = tk.StringVar()
        self.recent_combo = ttk.Combobox(
            top, textvariable=self.recent_var, values=self.recent,
            state="readonly", width=30)
        self.recent_combo.grid(row=0, column=6, padx=(8, 0))
        self.recent_combo.bind("<<ComboboxSelected>>", self._open_recent)
        ttk.Label(top, text="recientes", foreground="#7f8c96").grid(
            row=0, column=7, padx=(4, 0))

    def _build_main(self) -> None:
        main = ttk.PanedWindow(self, orient="horizontal")
        main.grid(row=1, column=0, sticky="nsew")
        left, center, right = ttk.Frame(main), ttk.Frame(main), ttk.Frame(main)
        main.add(left, weight=1)
        main.add(center, weight=3)
        main.add(right, weight=2)
        self._build_explorer(left)
        self._build_editor(center)
        self._build_right(right)

    def _build_explorer(self, parent: tk.Widget) -> None:
        box = ttk.LabelFrame(parent, text="Archivos", padding=4)
        box.pack(fill="both", expand=True)
        bar = ttk.Frame(box)
        bar.pack(fill="x", pady=(0, 3))
        ttk.Button(bar, text="Abrir", command=self.open_selected).pack(side="left")
        ttk.Button(bar, text="Refrescar", command=self.refresh_tree).pack(side="right")
        bar2 = ttk.Frame(box)
        bar2.pack(fill="x", pady=(0, 4))
        ttk.Button(bar2, text="+ Archivo", command=self.new_file).pack(side="left")
        ttk.Button(bar2, text="+ Carpeta", command=self.new_folder).pack(
            side="left", padx=(2, 0))
        ttk.Button(bar2, text="Borrar", command=self.delete_selected).pack(side="right")
        self.tree = ttk.Treeview(box, show="tree", selectmode="browse")
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.tag_configure("dir", foreground="#7fd1b9")
        self.tree.bind("<Double-1>", self._tree_double)
        self.tree.bind("<<TreeviewOpen>>", self._tree_open)

    def _build_editor(self, parent: tk.Widget) -> None:
        paned = ttk.PanedWindow(parent, orient="vertical")
        paned.pack(fill="both", expand=True)
        top = ttk.Frame(paned)
        paned.add(top, weight=3)
        bar = ttk.Frame(top)
        bar.pack(fill="x", pady=(0, 4))
        for text, command in (
            ("Guardar", self.save_current),
            ("Guardar todo", self.save_all),
            ("Deshacer", self.undo),
            ("Rehacer", self.redo),
            ("Buscar", self.find),
            ("Cerrar", self.close_current),
        ):
            ttk.Button(bar, text=text, command=command).pack(
                side="left", padx=(0, 2))
        self.editor_nb = ttk.Notebook(top)
        self.editor_nb.pack(fill="both", expand=True)

        term = ttk.LabelFrame(paned, text="Terminal y ejecución", padding=4)
        paned.add(term, weight=2)
        tbar = ttk.Frame(term)
        tbar.pack(fill="x", pady=(0, 4))
        self.cmd_var = tk.StringVar(value=project_run_command(self.root_path))
        command_entry = ttk.Entry(tbar, textvariable=self.cmd_var)
        command_entry.pack(side="left", fill="x", expand=True)
        command_entry.bind("<Return>", lambda _event: self.run_terminal())
        ttk.Button(tbar, text="Ejecutar", command=self.run_terminal).pack(
            side="left", padx=(4, 0))
        ttk.Button(tbar, text="Proyecto", command=self.run_project).pack(
            side="left", padx=(2, 0))
        ttk.Button(tbar, text="Detener", command=self.stop_terminal).pack(
            side="left", padx=(2, 0))
        ttk.Button(tbar, text="Limpiar", command=lambda: self.terminal.clear()).pack(
            side="left", padx=(2, 0))
        self.terminal = TerminalPanel(term)
        self.terminal.pack(fill="both", expand=True)

    def _build_right(self, parent: tk.Widget) -> None:
        paned = ttk.PanedWindow(parent, orient="vertical")
        paned.pack(fill="both", expand=True)
        ai = ttk.LabelFrame(paned, text="IA local + nube", padding=4)
        paned.add(ai, weight=3)
        ai.columnconfigure(1, weight=1)
        ai.rowconfigure(6, weight=1)

        ttk.Label(ai, text="Proveedor:").grid(row=0, column=0, sticky="w")
        state = load_ide_state()
        self.provider_var = tk.StringVar(value=state["provider"])
        self.provider_combo = ttk.Combobox(
            ai, textvariable=self.provider_var, values=list(IDE_PROVIDERS),
            state="readonly", width=9)
        self.provider_combo.grid(row=0, column=1, sticky="w", padx=4)
        self.provider_combo.bind("<<ComboboxSelected>>", self._provider_changed)
        self.provider_title_var = tk.StringVar()
        ttk.Label(ai, textvariable=self.provider_title_var,
                  foreground="#9fb0bb").grid(row=0, column=2, sticky="w")

        ttk.Label(ai, text="Modelo:").grid(row=1, column=0, sticky="w")
        self.ai_model_var = tk.StringVar(value=state.get("model") or "automático")
        self.ai_model_combo = ttk.Combobox(
            ai, textvariable=self.ai_model_var, values=["automático"],
            width=26)
        self.ai_model_combo.grid(row=1, column=1, columnspan=2, sticky="ew",
                                 padx=4, pady=(2, 0))
        self.cloud_warn = tk.StringVar()
        ttk.Label(ai, textvariable=self.cloud_warn, foreground="#d9b26a",
                  wraplength=390).grid(row=2, column=0, columnspan=3,
                                       sticky="w", pady=(3, 3))

        self.ai_prompt = scrolledtext.ScrolledText(
            ai, height=4, wrap="word", font=("DejaVu Sans Mono", 9),
            bg="#0e1317", fg="#dfe7ec", insertbackground="#dfe7ec",
            relief="flat", padx=6, pady=4,
        )
        self.ai_prompt.grid(row=3, column=0, columnspan=3, sticky="ew")

        buttons = ttk.Frame(ai)
        buttons.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        for text, command in (
            ("Preguntar", lambda: self.ask("ask")),
            ("Explicar", lambda: self.ask("explain")),
            ("Corregir", lambda: self.ask("fix")),
            ("Tests", lambda: self.ask("tests")),
        ):
            ttk.Button(buttons, text=text, command=command).pack(
                side="left", padx=(0, 2))
        actions = ttk.Frame(ai)
        actions.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(3, 3))
        ttk.Button(actions, text="Insertar en el editor",
                   command=self.insert_ai).pack(side="left")
        ttk.Button(actions, text="Reemplazar selección",
                   command=lambda: self.insert_ai(replace=True)).pack(
            side="left", padx=(2, 0))
        ttk.Button(actions, text="Limpiar",
                   command=self.clear_ai).pack(side="right")
        self.ai_output = OutputView(ai, height=11)
        self.ai_output.frame.grid(row=6, column=0, columnspan=3, sticky="nsew")
        ai.rowconfigure(6, weight=1)

        forge = ttk.LabelFrame(paned, text="Forja de herramientas", padding=4)
        paned.add(forge, weight=2)
        forge.columnconfigure(0, weight=1)
        forge.rowconfigure(3, weight=1)
        form = ttk.Frame(forge)
        form.grid(row=0, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        self.tool_desc_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.tool_desc_var).grid(
            row=0, column=0, sticky="ew")
        ttk.Button(form, text="Forjar con IA", command=self.forge_tool).grid(
            row=0, column=1, padx=(4, 0))
        self.tool_status = tk.StringVar(
            value="La IA propone código; nada se guarda ni ejecuta sin confirmar.")
        ttk.Label(forge, textvariable=self.tool_status, foreground="#7f8c96",
                  wraplength=390).grid(row=1, column=0, sticky="w", pady=(2, 0))
        tools_bar = ttk.Frame(forge)
        tools_bar.grid(row=2, column=0, sticky="ew", pady=(3, 3))
        ttk.Button(tools_bar, text="Ver", command=self.view_tool).pack(side="left")
        ttk.Button(tools_bar, text="Ejecutar", command=self.run_tool).pack(
            side="left", padx=(2, 0))
        ttk.Button(tools_bar, text="Refrescar", command=self.refresh_tools).pack(
            side="right")
        frame, self.tools_tree = make_tree(forge, [
            ("name", "HERRAMIENTA", 130), ("desc", "DESCRIPCIÓN", 220),
        ], height=5)
        frame.grid(row=3, column=0, sticky="nsew")

    # -- estado y raíz ------------------------------------------------------
    def _save_state(self) -> None:
        save_ide_state({
            "root": str(self.root_path),
            "recent": self.recent,
            "provider": self.provider_var.get(),
            "model": self.ai_model_var.get(),
        })

    def _inside(self, path: str | Path) -> bool:
        try:
            Path(path).resolve().relative_to(self.root_path.resolve())
            return True
        except ValueError:
            return False

    def choose_root(self) -> None:
        path = filedialog.askdirectory(initialdir=str(self.root_path),
                                       parent=self.app, title="Carpeta del proyecto")
        if path:
            self.set_root(path)

    def set_root(self, path: str | Path) -> None:
        target = Path(path).expanduser()
        if not target.is_dir():
            messagebox.showerror("Proyecto", f"No existe la carpeta:\n{target}",
                                 parent=self.app)
            return
        self.root_path = target.resolve()
        self.root_var.set(str(self.root_path))
        self.kind_var.set(project_kind(self.root_path))
        self.cmd_var.set(project_run_command(self.root_path))
        self.recent = [str(self.root_path)] + [
            item for item in self.recent if Path(item) != self.root_path][:7]
        self.recent_combo.configure(values=self.recent)
        self.refresh_tree()
        self.refresh_tools()
        self._save_state()
        self.app.status_var.set(f"IDE · {self.root_path}")

    def _open_recent(self, _event=None) -> None:
        value = self.recent_var.get()
        if value and Path(value).is_dir():
            self.set_root(value)

    # -- explorador ---------------------------------------------------------
    def refresh_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._loaded_dirs.clear()
        root_iid = str(self.root_path)
        self.tree.insert("", "end", iid=root_iid,
                         text=self.root_path.name or str(self.root_path),
                         open=True, tags=("dir",))
        self._fill_node(root_iid, self.root_path)

    def _fill_node(self, node: str, path: Path) -> None:
        if node in self._loaded_dirs:
            return
        try:
            entries = sorted(path.iterdir(),
                             key=lambda item: (item.is_file(), item.name.lower()))
        except OSError:
            return
        self._loaded_dirs.add(node)
        for entry in entries:
            if entry.name in IDE_IGNORED_DIRS:
                continue
            if entry.name.startswith(".") and entry.name not in (
                    ".oide", ".gitignore", ".env.example"):
                continue
            iid = str(entry)
            if self.tree.exists(iid):
                continue
            is_dir = entry.is_dir()
            self.tree.insert(node, "end", iid=iid, text=entry.name,
                             tags=("dir",) if is_dir else ())
            if is_dir:
                self.tree.insert(iid, "end", iid=iid + "::__oide__", text="…")

    def _tree_open(self, _event=None) -> None:
        node = self.tree.focus()
        if not node or node.endswith("::__oide__"):
            return
        for child in self.tree.get_children(node):
            if child.endswith("::__oide__"):
                self.tree.delete(child)
        path = Path(node)
        if path.is_dir():
            self._fill_node(node, path)

    def _tree_double(self, _event=None) -> None:
        selected = self._selected_path()
        if selected is None:
            return
        if selected.is_dir():
            node = str(selected)
            is_open = bool(self.tree.item(node, "open"))
            self.tree.item(node, open=not is_open)
            if not is_open:
                for child in self.tree.get_children(node):
                    if child.endswith("::__oide__"):
                        self.tree.delete(child)
                self._fill_node(node, selected)
        else:
            self.open_file(selected)

    def _selected_path(self) -> Path | None:
        selection = self.tree.selection()
        if not selection:
            return None
        value = selection[0]
        if value.endswith("::__oide__"):
            return None
        return Path(value)

    def open_selected(self) -> None:
        selected = self._selected_path()
        if selected is None:
            messagebox.showinfo("Archivos", "Selecciona un archivo o carpeta.",
                                parent=self.app)
            return
        if selected.is_dir():
            node = str(selected)
            self.tree.item(node, open=True)
            for child in self.tree.get_children(node):
                if child.endswith("::__oide__"):
                    self.tree.delete(child)
            self._fill_node(node, selected)
        else:
            self.open_file(selected)

    def new_file(self) -> None:
        base = self._selected_path()
        if base is None:
            base = self.root_path
        if base.is_file():
            base = base.parent
        name = simpledialog.askstring(
            "Nuevo archivo", "Nombre (puede incluir subcarpetas):",
            parent=self.app)
        if not name:
            return
        target = (base / name).expanduser()
        if not self._inside(target) and not messagebox.askyesno(
                "Fuera de la raíz",
                f"El archivo quedará fuera del proyecto:\n{target}\n\n¿Crear?",
                parent=self.app):
            return
        if target.exists():
            messagebox.showinfo("Nuevo archivo", "Ya existe.", parent=self.app)
            return
        try:
            write_text_file(target, "")
        except OSError as exc:
            messagebox.showerror("Nuevo archivo", str(exc), parent=self.app)
            return
        self.refresh_tree()
        self.open_file(target)

    def new_folder(self) -> None:
        base = self._selected_path()
        if base is None:
            base = self.root_path
        if base.is_file():
            base = base.parent
        name = simpledialog.askstring("Nueva carpeta", "Nombre:",
                                      parent=self.app)
        if not name:
            return
        target = (base / name).expanduser()
        if not self._inside(target) and not messagebox.askyesno(
                "Fuera de la raíz",
                f"La carpeta quedará fuera del proyecto:\n{target}\n\n¿Crear?",
                parent=self.app):
            return
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Nueva carpeta", str(exc), parent=self.app)
            return
        self.refresh_tree()

    def delete_selected(self) -> None:
        target = self._selected_path()
        if target is None:
            messagebox.showinfo("Borrar", "Selecciona un archivo o carpeta.",
                                parent=self.app)
            return
        if target == self.root_path or not self._inside(target):
            messagebox.showerror("Borrar", "No se puede borrar la raíz ni algo "
                                 "fuera del proyecto.", parent=self.app)
            return
        dirty = [editor for key, editor in self._editors.items()
                 if editor.dirty and (Path(key) == target
                                      or target in Path(key).parents)]
        extra = "\nHay cambios sin guardar en esa ruta." if dirty else ""
        if not messagebox.askyesno(
                "Borrar definitivamente",
                f"¿Borrar {target}?{extra}\n\nEsta acción no se puede deshacer.",
                parent=self.app):
            return
        for key, editor in list(self._editors.items()):
            if Path(key) == target or target in Path(key).parents:
                self._close_editor(editor, force=True)
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            messagebox.showerror("Borrar", str(exc), parent=self.app)
            return
        self.refresh_tree()
        self.app.status_var.set(f"IDE · borrado {target.name}")

    # -- editor -------------------------------------------------------------
    def open_file(self, path: str | Path) -> None:
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            return
        key = str(target)
        if key in self._editors:
            self.editor_nb.select(self._editors[key])
            return
        try:
            content = read_text_file(target)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            messagebox.showerror("Abrir archivo", str(exc), parent=self.app)
            return
        editor = CodeEditor(self.editor_nb, target,
                            on_dirty=self._sync_tab_title)
        editor.set_content(content)
        self._editors[key] = editor
        self.editor_nb.add(editor, text=target.name)
        self.editor_nb.select(editor)
        self.app.status_var.set(f"IDE · {target.name}")

    def current_editor(self) -> CodeEditor | None:
        try:
            selected = self.editor_nb.select()
        except tk.TclError:
            return None
        if not selected:
            return None
        widget = self.editor_nb.nametowidget(selected)
        return widget if isinstance(widget, CodeEditor) else None

    def _sync_tab_title(self, editor: CodeEditor) -> None:
        try:
            index = self.editor_nb.index(editor)
        except tk.TclError:
            return
        self.editor_nb.tab(index, text=editor.path.name
                           + (" *" if editor.dirty else ""))

    def save_current(self) -> None:
        editor = self.current_editor()
        if editor is None:
            messagebox.showinfo("Editor", "No hay ningún archivo abierto.",
                                parent=self.app)
            return
        self._save_editor(editor)

    def _save_editor(self, editor: CodeEditor) -> bool:
        if not self._inside(editor.path) and not messagebox.askyesno(
                "Guardar fuera de la raíz",
                f"{editor.path} está fuera del proyecto.\n\n¿Guardar igualmente?",
                parent=self.app):
            return False
        try:
            write_text_file(editor.path, editor.get_content())
        except OSError as exc:
            messagebox.showerror("Guardar", str(exc), parent=self.app)
            return False
        editor.mark_saved()
        self._sync_tab_title(editor)
        self.app.status_var.set(f"IDE · guardado {editor.path.name}")
        return True

    def save_all(self) -> None:
        for editor in list(self._editors.values()):
            if editor.dirty:
                self._save_editor(editor)

    def undo(self) -> None:
        editor = self.current_editor()
        if editor is not None:
            try:
                editor.text.edit_undo()
            except tk.TclError:
                pass

    def redo(self) -> None:
        editor = self.current_editor()
        if editor is not None:
            try:
                editor.text.edit_redo()
            except tk.TclError:
                pass

    def find(self) -> None:
        editor = self.current_editor()
        if editor is None:
            return
        needle = simpledialog.askstring("Buscar", "Texto:", parent=self.app)
        if needle and not editor.find(needle):
            self.app.status_var.set(f"IDE · no se encontró {needle!r}")

    def close_current(self) -> None:
        editor = self.current_editor()
        if editor is not None:
            self._close_editor(editor)

    def _close_editor(self, editor: CodeEditor, force: bool = False) -> bool:
        if not force and editor.dirty and not messagebox.askyesno(
                "Cambios sin guardar",
                f"{editor.path.name} tiene cambios sin guardar.\n\n¿Cerrar sin guardar?",
                parent=self.app):
            return False
        try:
            self.editor_nb.forget(editor)
        except tk.TclError:
            pass
        self._editors.pop(str(editor.path), None)
        editor.destroy()
        return True

    def _hotkey_save(self, _event=None):
        try:
            active = self.app.notebook.select()
        except tk.TclError:
            return None
        if active != str(self):
            return None
        self.save_current()
        return "break"

    # -- terminal -----------------------------------------------------------
    def run_terminal(self) -> None:
        command = self.cmd_var.get().strip()
        if not command:
            messagebox.showinfo("Terminal", "Escribe un comando.", parent=self.app)
            return
        if looks_dangerous_command(command) and not messagebox.askyesno(
                "Comando destructivo",
                "El comando parece destructivo:\n\n" + command
                + "\n\n¿Ejecutarlo igualmente?", parent=self.app):
            return
        self.terminal.run(command, self.root_path, local_env())

    def run_project(self) -> None:
        command = project_run_command(self.root_path)
        if command == "pwd":
            messagebox.showinfo(
                "Ejecutar proyecto",
                "No se detectó un tipo de proyecto. Ajusta el comando a mano.",
                parent=self.app)
            return
        self.cmd_var.set(command)
        self.run_terminal()

    def stop_terminal(self) -> None:
        self.terminal.stop()

    # -- IA -----------------------------------------------------------------
    def sync_models(self, values: list[str]) -> None:
        models = [value for value in values if ":dgpu" not in value]
        self._local_models = models or [DEFAULT_MODEL]
        if self.provider_var.get() == "local":
            self.ai_model_combo.configure(
                values=["automático"] + self._local_models)

    def _provider_changed(self, _event=None) -> None:
        provider = self.provider_var.get()
        if provider not in IDE_PROVIDERS:
            provider = "local"
            self.provider_var.set(provider)
        self.provider_title_var.set(IDE_PROVIDER_TITLES[provider])
        if provider == "local":
            values = ["automático"] + self._local_models
            self.cloud_warn.set("Local: sin créditos y sin enviar código fuera.")
        else:
            suggestions = {
                "nvidia": ["nvidia/nemotron-3.5-lightning-30b-a3b"],
                "gemini": ["gemini-4-hydrogen"],
                "cloud": ["glm-5.3", "kimi-k2.7-code"],
            }.get(provider, [])
            values = ["automático"] + suggestions
            self.cloud_warn.set(
                f"{IDE_PROVIDER_TITLES[provider]}: el código se enviará a la "
                "nube y puede consumir créditos. Se pedirá confirmación.")
        current = self.ai_model_var.get().strip()
        if current not in values:
            self.ai_model_var.set("automático")
        self.ai_model_combo.configure(values=values)
        self._save_state()

    def ask(self, mode: str = "ask") -> None:
        provider = self.provider_var.get()
        editor = self.current_editor()
        extra = self.ai_prompt.get("1.0", "end-1c").strip()
        if mode == "ask":
            if not extra and not (editor and editor.selection()):
                messagebox.showinfo(
                    "IA", "Escribe una petición o selecciona código en el editor.",
                    parent=self.app)
                return
            prompt = extra or "Explica esta selección y señala posibles mejoras."
            if editor:
                selection = editor.selection()
                if selection:
                    prompt += (f"\n\nSelección de {editor.path.name}:\n```\n"
                               f"{selection}\n```")
        else:
            if editor is None:
                messagebox.showinfo("IA", "Abre un archivo en el editor.",
                                    parent=self.app)
                return
            content = editor.selection() or editor.get_content()
            if not content.strip():
                messagebox.showinfo("IA", "El archivo está vacío.",
                                    parent=self.app)
                return
            instructions = {
                "explain": "Explica en español este archivo ({name}). Señala "
                           "qué hace, riesgos y mejoras concretas.",
                "fix": "Revisa y corrige este archivo ({name}). Devuelve primero "
                       "los problemas y después el código completo corregido.",
                "tests": "Escribe tests para este archivo ({name}). Devuelve el "
                         "código de los tests y cómo ejecutarlos.",
            }
            prompt = instructions[mode].format(name=editor.path.name)
            prompt += f"\n\n```\n{content}\n```"
            if extra:
                prompt += "\n\nPetición adicional: " + extra
        if provider != "local" and not messagebox.askyesno(
                "Consultar a la nube",
                f"Se enviará el prompt (y el código mostrado) a "
                f"{IDE_PROVIDER_TITLES[provider]}.\n\n"
                "Puede consumir créditos. ¿Continuar?", parent=self.app):
            return
        try:
            env = provider_env(provider)
        except RuntimeError as exc:
            messagebox.showerror("IA", str(exc), parent=self.app)
            return
        model = self.ai_model_var.get().strip()
        if model == "automático":
            model = ""
        argv = build_ide_ai_argv(provider, model, prompt)
        timeout = 900 if PRECISE_MODE else (600 if provider == "local" else 300)
        self.last_ai = ""
        self._save_state()
        self.app.worker.submit(
            f"IA {IDE_PROVIDER_TITLES[provider]} · {model or 'automático'}\n"
            + pretty_command(argv),
            lambda: run_process_env(argv, env=env, cwd=self.root_path,
                                    timeout=timeout),
            self.ai_output, on_success=self._ai_done)

    def _ai_done(self, result) -> None:
        text = str(result)
        if text.strip().lower().startswith(("error", "timeout")):
            self.last_ai = ""
            return
        answer = extract_ai_answer(text)
        self.last_ai = answer if answer.strip() else ""

    def insert_ai(self, replace: bool = False) -> None:
        editor = self.current_editor()
        if editor is None:
            messagebox.showinfo("IA", "Abre un archivo en el editor.",
                                parent=self.app)
            return
        if not self.last_ai.strip():
            messagebox.showinfo("IA", "Todavía no hay una respuesta para insertar.",
                                parent=self.app)
            return
        if replace:
            if not editor.selection():
                messagebox.showinfo("IA", "Selecciona el texto que quieres "
                                    "reemplazar.", parent=self.app)
                return
            if not messagebox.askyesno("Reemplazar selección",
                                       "¿Sustituir la selección por la respuesta?",
                                       parent=self.app):
                return
            editor.replace_selection(self.last_ai)
        else:
            editor.insert_text(self.last_ai)
        self.app.status_var.set("IDE · respuesta insertada (sin guardar)")

    def clear_ai(self) -> None:
        self.ai_prompt.delete("1.0", "end")
        self.ai_output.clear()
        self.last_ai = ""

    # -- forja de herramientas ---------------------------------------------
    def forge_tool(self) -> None:
        description = self.tool_desc_var.get().strip()
        if not description:
            messagebox.showinfo("Forja", "Describe la herramienta que necesitas.",
                                parent=self.app)
            return
        self._forge_desc = description
        prompt = (
            "Eres un ingeniero de herramientas para un proyecto local. "
            "Escribe una herramienta en Python 3, autocontenida y sin "
            "dependencias externas salvo la biblioteca estándar. Debe leer "
            "argumentos con sys.argv, imprimir resultados claros y salir con "
            "código 0. Incluye shebang y docstring. Devuelve SOLO el código "
            "Python, sin explicaciones ni texto fuera del bloque.\n\n"
            f"Herramienta necesaria: {description}"
        )
        self.tool_status.set("Generando propuesta con el modelo local...")
        self.app.worker.submit(
            "Forja de herramientas · modelo local\n"
            + pretty_command(build_ide_ai_argv("local", DEFAULT_MODEL, prompt)),
            lambda: run_process_env(
                build_ide_ai_argv("local", DEFAULT_MODEL, prompt),
                env=local_env(), cwd=self.root_path, timeout=900),
            self.ai_output, on_success=self._tool_preview)

    def _tool_preview(self, result) -> None:
        text = str(result)
        if text.strip().lower().startswith(("error", "timeout")):
            self.tool_status.set("La generación falló; revisa la salida de IA.")
            return
        code = strip_code_fence(extract_ai_answer(text))
        if not code.strip():
            self.tool_status.set("El modelo no devolvió código.")
            return
        self.tool_status.set("Propuesta lista: revísala antes de guardar.")
        window = tk.Toplevel(self.app)
        window.title("Forja de herramientas · revisar y guardar")
        window.geometry("900x700")
        window.transient(self.app)
        window.columnconfigure(0, weight=1)
        window.rowconfigure(2, weight=1)

        form = ttk.Frame(window, padding=8)
        form.grid(row=0, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Nombre:").grid(row=0, column=0, sticky="w")
        name_var = tk.StringVar(value=safe_slug(self._forge_desc))
        ttk.Entry(form, textvariable=name_var).grid(row=0, column=1, sticky="ew",
                                                    padx=4)
        ttk.Label(form, text="Descripción:").grid(row=1, column=0, sticky="nw",
                                                  pady=(4, 0))
        desc_var = tk.StringVar(value=self._forge_desc)
        ttk.Entry(form, textvariable=desc_var).grid(row=1, column=1, sticky="ew",
                                                    padx=4, pady=(4, 0))
        ttk.Label(window, text="Código propuesto (editable):",
                  foreground="#9fb0bb").grid(row=1, column=0, sticky="w", padx=8)
        code_box = scrolledtext.ScrolledText(
            window, wrap="none", font=("DejaVu Sans Mono", 10),
            bg="#0e1317", fg="#dfe7ec", insertbackground="#dfe7ec",
            relief="flat", padx=6, pady=4,
        )
        code_box.insert("1.0", code)
        code_box.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)

        bar = ttk.Frame(window, padding=8)
        bar.grid(row=3, column=0, sticky="ew")
        ttk.Button(bar, text="Guardar herramienta", command=lambda: self.save_tool(
            name_var.get(), code_box.get("1.0", "end-1c"), desc_var.get(),
            window)).pack(side="left")
        ttk.Button(bar, text="Cancelar", command=window.destroy).pack(
            side="left", padx=4)
        ttk.Label(bar, text="No se ejecutará nada automáticamente.",
                  foreground="#7f8c96").pack(side="right")

    def save_tool(self, name: str, code: str, description: str,
                  window: tk.Toplevel | None = None) -> None:
        slug = safe_slug(name or description)
        tools = ide_tools_dir(self.root_path)
        path = tools / f"{slug}.py"
        if path.exists() and not messagebox.askyesno(
                "Forja", f"Ya existe {path.name}. ¿Sobrescribir?",
                parent=self.app):
            return
        if not messagebox.askyesno(
                "Guardar herramienta",
                f"Se guardará en:\n{path}\n\ny se registrará en el manifiesto."
                "\n\nNo se ejecutará automáticamente. ¿Guardar?",
                parent=self.app):
            return
        if not code.strip():
            messagebox.showerror("Forja", "El código está vacío.", parent=self.app)
            return
        try:
            tools.mkdir(parents=True, exist_ok=True)
            write_text_file(path, code if code.endswith("\n") else code + "\n")
            os.chmod(path, 0o755)
            items = load_tool_manifest(tools)
            items = [item for item in items if item.get("name") != slug]
            items.append({
                "name": slug,
                "description": description,
                "file": path.name,
                "created": datetime.now().isoformat(timespec="seconds"),
                "model": DEFAULT_MODEL,
            })
            items.sort(key=lambda item: item.get("name", ""))
            save_tool_manifest(tools, items)
        except OSError as exc:
            messagebox.showerror("Forja", str(exc), parent=self.app)
            return
        self.tool_status.set(f"Guardada {slug}.py en {tools}")
        self.refresh_tools()
        if window is not None:
            window.destroy()
        self.open_file(path)

    def refresh_tools(self) -> None:
        self.tools_tree.delete(*self.tools_tree.get_children())
        self._tool_files.clear()
        tools = ide_tools_dir(self.root_path)
        for item in load_tool_manifest(tools):
            path = Path(item["file"])
            if not path.is_absolute():
                path = tools / path
            if not path.is_file():
                continue
            self._tool_files[str(path)] = str(path)
            self.tools_tree.insert("", "end", iid=str(path), values=(
                item["name"], item["description"][:80]))

    def _selected_tool(self) -> Path | None:
        selection = self.tools_tree.selection()
        if not selection:
            messagebox.showinfo("Forja", "Selecciona una herramienta.",
                                parent=self.app)
            return None
        path = Path(selection[0])
        if not path.is_file():
            messagebox.showerror("Forja", "El archivo ya no existe.",
                                 parent=self.app)
            return None
        return path

    def view_tool(self) -> None:
        path = self._selected_tool()
        if path is not None:
            self.open_file(path)

    def run_tool(self) -> None:
        path = self._selected_tool()
        if path is None:
            return
        args = simpledialog.askstring(
            "Ejecutar herramienta",
            f"Argumentos para {path.name} (opcional):", parent=self.app)
        if args is None:
            return
        parts = [sys.executable, str(path)] + (
            shlex.split(args) if args.strip() else [])
        command = shlex.join(parts)
        if not messagebox.askyesno(
                "Ejecutar herramienta",
                "Se ejecutará:\n\n" + command + "\n\n¿Continuar?",
                parent=self.app):
            return
        self.terminal.run(command, self.root_path, local_env())

    # -- proyectos ----------------------------------------------------------
    def new_project(self) -> None:
        parent = filedialog.askdirectory(initialdir=str(self.root_path),
                                         parent=self.app,
                                         title="Dónde crear el proyecto")
        if not parent:
            return
        name = simpledialog.askstring("Nuevo proyecto", "Nombre del proyecto:",
                                      parent=self.app)
        if not name:
            return
        kind = simpledialog.askstring(
            "Nuevo proyecto",
            f"Plantilla {IDE_TEMPLATES} (python/node/bash/vacío):",
            initialvalue="python", parent=self.app)
        if kind is None:
            return
        kind = kind.strip().lower()
        if kind not in IDE_TEMPLATES and kind not in ("vacio", "empty"):
            messagebox.showerror("Nuevo proyecto",
                                 f"Plantilla no válida: {kind}", parent=self.app)
            return
        dest = Path(parent) / safe_slug(name)
        if dest.exists() and dest.is_dir() and any(dest.iterdir()) and not \
                messagebox.askyesno(
                    "Nuevo proyecto",
                    f"{dest} ya tiene archivos. ¿Añadir la plantilla sin "
                    "sobrescribir?", parent=self.app):
            return
        try:
            written = create_project_files(dest, kind)
        except OSError as exc:
            messagebox.showerror("Nuevo proyecto", str(exc), parent=self.app)
            return
        self.set_root(dest)
        messagebox.showinfo(
            "Nuevo proyecto",
            f"Creado en {dest}\nArchivos nuevos: {', '.join(written) or 'ninguno'}",
            parent=self.app)


class PromptsTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Prompts")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.columnconfigure(0, weight=1)
        top.rowconfigure(0, weight=1)
        frame, self.tree = make_tree(top, [
            ("name", "NOMBRE", 140), ("model", "MODELO", 140), ("desc", "DESCRIPCIÓN", 320),
        ], height=7)
        frame.grid(row=0, column=0, sticky="nsew")
        actions = ttk.Frame(top)
        actions.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        for text, command in (
            ("Actualizar", self.refresh),
            ("Ver", self.show),
            ("Borrar", self.remove),
        ):
            ttk.Button(actions, text=text, command=command).pack(fill="x", pady=1)

        form = ttk.LabelFrame(self, text="Añadir o usar prompt", padding=8)
        form.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Nombre:").grid(row=0, column=0, sticky="w")
        self.name_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.name_var, width=20).grid(
            row=0, column=1, sticky="w", padx=(4, 8))
        ttk.Label(form, text="Modelo:").grid(row=0, column=2, sticky="w")
        self.model_var = tk.StringVar(value="automático")
        combo = ttk.Combobox(form, textvariable=self.model_var, width=18, state="readonly",
                             values=["automático", DEFAULT_MODEL, REASONING_MODEL])
        combo.grid(row=0, column=3, sticky="w", padx=(4, 8))
        app.optional_model_combos.append(combo)
        ttk.Label(form, text="Texto:").grid(row=1, column=0, sticky="nw", pady=(6, 0))
        self.text = scrolledtext.ScrolledText(form, height=3, wrap="word",
                                              font=("DejaVu Sans Mono", 10),
                                              bg="#10181e", fg="#dfe7ec", relief="flat")
        self.text.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(4, 8), pady=(6, 0))
        ttk.Label(form, text="Descripción:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.desc_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.desc_var).grid(
            row=2, column=1, sticky="ew", padx=(4, 8), pady=(6, 0))
        ttk.Label(form, text="Args / variables:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.args_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.args_var).grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=(4, 8), pady=(6, 0))
        ttk.Button(form, text="Guardar", command=self.add).grid(row=4, column=1, sticky="w", pady=(8, 0))
        ttk.Button(form, text="Usar", command=self.use).grid(row=4, column=2, sticky="w", pady=(8, 0))

        self.output = OutputView(self, height=9)
        self.output.frame.grid(row=2, column=0, sticky="nsew")

    def refresh(self, after=None) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, (name, item) in enumerate(sorted(load_prompts().items())):
            self.tree.insert("", "end", iid=name, values=(
                name, item.get("model") or "default", item.get("desc", "")),
                tags=("odd",) if index % 2 else ())
        if after:
            after()

    def selected(self) -> str:
        selection = self.tree.selection()
        return selection[0] if selection else ""

    def show(self) -> None:
        name = self.selected()
        if not name:
            messagebox.showinfo("Prompts", "Selecciona un prompt.", parent=self.app)
            return
        item = load_prompts().get(name, {})
        self.output.write(f"Modelo: {item.get('model') or 'default'}\n\n{item.get('text', '')}",
                          heading=name)

    def add(self) -> None:
        name = self.name_var.get().strip()
        text = self.text.get("1.0", "end-1c").strip()
        if not name or not text:
            messagebox.showinfo("Prompts", "Indica nombre y texto.", parent=self.app)
            return
        argv = build_prompt_argv("add", name, text, self.desc_var.get().strip(),
                                 self.model_var.get())
        self.app.worker.submit("Guardar prompt\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=30),
                               self.output, after=self.refresh)

    def remove(self) -> None:
        name = self.selected()
        if not name:
            messagebox.showinfo("Prompts", "Selecciona un prompt.", parent=self.app)
            return
        argv = build_prompt_argv("rm", name)
        if not messagebox.askyesno("Confirmar", f"¿Borrar el prompt '{name}'?\n\n" +
                                   pretty_command(argv), parent=self.app):
            return
        self.app.worker.submit("Borrar prompt\n" + pretty_command(argv),
                               lambda: run_process_text(argv, timeout=30),
                               self.output, after=self.refresh)

    def use(self) -> None:
        name = self.name_var.get().strip() or self.selected()
        if not name:
            messagebox.showinfo("Prompts", "Indica qué prompt usar.", parent=self.app)
            return
        raw = self.args_var.get().split()
        prompt_args = [part for part in raw if "=" not in part]
        variables = [part for part in raw if "=" in part]
        argv = build_prompt_argv("use", name, model=self.model_var.get(),
                                 prompt_args=prompt_args, variables=variables)
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar", "¿Ejecutar este prompt local?\n\n" + shown,
                                   parent=self.app):
            return
        self.app.worker.submit("Usar prompt\n" + shown,
                               lambda: run_process_text(argv, timeout=gui_timeout()), self.output)


class BenchTab(BaseTab):
    def __init__(self, app):
        super().__init__(app, "Bench")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Modelos:").pack(side="left")
        self.models_var = tk.StringVar(value="gemma3:gpu nemotron3:gpu")
        ttk.Entry(top, textvariable=self.models_var, width=42).pack(
            side="left", padx=(4, 8))
        ttk.Button(top, text="Medir", command=self.measure).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Actualizar historial", command=self.refresh).pack(side="left")

        frame, self.tree = make_tree(self, [
            ("time", "FECHA", 140), ("model", "MODELO", 150),
            ("tokens", "TOKENS", 80), ("seconds", "SEG", 80),
            ("tps", "TOK/S", 80), ("vram", "VRAM", 80),
        ], height=7)
        frame.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        chart = ttk.LabelFrame(self, text="Rendimiento (tok/s)", padding=4)
        chart.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.canvas = tk.Canvas(chart, height=140, bg="#0e1317", highlightthickness=0)
        self.canvas.pack(fill="x", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.app.after_idle(self.draw_bars))

        self.output = OutputView(self, height=6)
        self.output.frame.grid(row=3, column=0, sticky="nsew")

    def refresh(self, after=None) -> None:
        rows = bench_rows(30)
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(rows):
            self.tree.insert("", "end", values=(
                row.get("time", "?"), row.get("model", "?"), row.get("tokens", 0),
                row.get("seconds", 0), row.get("tps", 0), row.get("vram", 0)),
                tags=("odd",) if index % 2 else ())
        self.rows = rows
        self.draw_bars()
        self.output.write(f"{len(rows)} medición(es) en {BENCH_HISTORY}",
                          heading="Historial")
        if after:
            after()

    def draw_bars(self) -> None:
        rows = getattr(self, "rows", [])
        canvas = self.canvas
        canvas.delete("all")
        if not rows:
            canvas.create_text(10, 16, text="Sin mediciones guardadas", anchor="w",
                               fill="#7f8c96")
            return
        width = max(canvas.winfo_width(), 420)
        top = max(float(row.get("tps") or 0) for row in rows[:10]) or 1
        for index, row in enumerate(rows[:10]):
            y = 12 + index * 13
            tps = float(row.get("tps") or 0)
            model = str(row.get("model") or "?")[:22]
            canvas.create_text(6, y, text=model, anchor="w", fill="#dfe7ec",
                               font=("DejaVu Sans Mono", 9))
            bar = (width - 190) * tps / top
            canvas.create_rectangle(170, y - 5, 170 + max(bar, 1), y + 5,
                                    fill="#2b6f5e", outline="")
            canvas.create_text(178 + max(bar, 1), y, text=f"{tps:.2f}", anchor="w",
                               fill="#7fd1b9", font=("DejaVu Sans Mono", 9))

    def measure(self) -> None:
        models = self.models_var.get().split()
        if not models:
            messagebox.showinfo("Bench", "Indica al menos un modelo.", parent=self.app)
            return
        argv = build_cli_argv("bench", *models)
        shown = pretty_command(argv)
        if not messagebox.askyesno("Confirmar",
                                   "¿Medir modelos locales?\n\n" + shown, parent=self.app):
            return
        self.app.worker.submit("Medir modelos\n" + shown,
                               lambda: run_process_text(argv, timeout=600),
                               self.output, after=self.refresh)


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------

class KitGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Kit Ollama local · ver, ejecutar y chatear")
        self.geometry("1400x860")
        self.minsize(1050, 680)
        self.configure(bg="#101418")
        self.status_var = tk.StringVar(value="Listo · local, perfil tareas")
        self.profile_var = tk.StringVar(
            value="  ·  local, perfil tareas, razonamiento visible")
        self.precise_var = tk.BooleanVar(value=PRECISE_MODE)
        self.model_names: list[str] = []
        self.model_combos: list[ttk.Combobox] = []
        self.optional_model_combos: list[ttk.Combobox] = []
        self.agent_model_combos: list[ttk.Combobox] = []
        self._chain: list = []
        self._chain_index = 0

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#101418")
        style.configure("TLabel", background="#101418", foreground="#dfe7ec")
        style.configure("TButton", padding=5)
        style.configure("TNotebook", background="#101418", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 6), background="#1c252c",
                        foreground="#dfe7ec")
        style.map("TNotebook.Tab", background=[("selected", "#2b6f5e")],
                  foreground=[("selected", "#ffffff")])
        style.configure("Treeview", background="#111920", fieldbackground="#111920",
                        foreground="#dfe7ec", rowheight=25)
        style.configure("Treeview.Heading", background="#1c252c", foreground="#dfe7ec")

        head = ttk.Frame(self, padding=(10, 8))
        head.pack(fill="x")
        ttk.Label(head, text="KIT OLLAMA LOCAL",
                  font=("DejaVu Sans", 16, "bold")).pack(side="left")
        ttk.Label(head, textvariable=self.profile_var,
                  foreground="#7fd1b9").pack(side="left")
        ttk.Checkbutton(head, text="Máxima precisión", variable=self.precise_var,
                        command=self.toggle_precise).pack(side="right", padx=(0, 10))
        ttk.Button(head, text="Actualizar todo", command=self.refresh_all).pack(side="right")
        ttk.Label(head, textvariable=self.status_var, foreground="#9fb0bb").pack(
            side="right", padx=(0, 12))

        self.worker = Worker(self)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.resumen_tab = ResumenTab(self)
        self.modelos_tab = ModelosTab(self)
        self.chat_tab = ChatTab(self)
        self.ide_tab = IdeTab(self)
        self.rag_tab = RAGTab(self)
        self.acciones_tab = AccionesTab(self)
        self.agente_tab = AgenteTab(self)
        self.prompts_tab = PromptsTab(self)
        self.bench_tab = BenchTab(self)
        self.sesiones_tab = SesionesTab(self)
        self.flujos_tab = FlujosTab(self)
        self.comandos_tab = ComandosTab(self)
        self.registro_tab = RegistroTab(self)

        self.after(250, self.refresh_all)

    def toggle_precise(self) -> None:
        """Activa el perfil preciso para todas las pestañas y subprocess."""
        global PRECISE_MODE
        PRECISE_MODE = bool(self.precise_var.get())
        perfil = "perfil preciso" if PRECISE_MODE else "perfil tareas"
        self.status_var.set(f"Listo · local, {perfil}")
        self.profile_var.set(f"  ·  local, {perfil}, razonamiento visible")

    def sync_model_combos(self) -> None:
        values = self.model_names or [DEFAULT_MODEL]
        for combo in self.model_combos:
            current = combo.get()
            combo.configure(values=values)
            if current not in values:
                combo.set(DEFAULT_MODEL if DEFAULT_MODEL in values else values[0])
        # Los tags :dgpu son para la instancia aislada de la R7 260X; en el
        # servicio principal (iGPU) se quedan sin memoria, así que no se ofrecen.
        optional = ["automático"] + [v for v in values if ":dgpu" not in v]
        for combo in self.optional_model_combos:
            current = combo.get()
            combo.configure(values=optional)
            if current not in optional:
                combo.set("automático")
        # El bucle del agente solo funciona de forma fiable con los modelos
        # Nemotron de 4B; los de 1B devuelven JSON vacío o piden instrucciones.
        agent_values = [v for v in values
                        if v.startswith("nemotron3:") and ":dgpu" not in v]
        agent_values = ["automático"] + (agent_values or [REASONING_MODEL])
        for combo in self.agent_model_combos:
            current = combo.get()
            combo.configure(values=agent_values)
            if current not in agent_values:
                combo.set(REASONING_MODEL)
        if hasattr(self, "ide_tab"):
            self.ide_tab.sync_models(values)

    def refresh_all(self) -> None:
        if self.worker.busy:
            return
        self._chain = [
            self.resumen_tab.refresh,
            self.resumen_tab.refresh_config,
            self.modelos_tab.refresh,
            self.rag_tab.refresh,
            self.prompts_tab.refresh,
            self.bench_tab.refresh,
            self.sesiones_tab.refresh,
            self.flujos_tab.refresh,
            self.comandos_tab.refresh,
        ]
        self._chain_index = 0
        self._chain_next()

    def _chain_next(self) -> None:
        if self._chain_index >= len(self._chain):
            perfil = "perfil preciso" if PRECISE_MODE else "perfil tareas"
            self.status_var.set(f"Listo · local, {perfil}")
            return
        step = self._chain[self._chain_index]
        self._chain_index += 1
        step(after=self._chain_next)


def main() -> None:
    app = KitGUI()
    args = sys.argv[1:]
    if "--ide" in args:
        app.notebook.select(app.ide_tab)
    if "--project" in args:
        index = args.index("--project")
        if index + 1 < len(args):
            app.ide_tab.set_root(args[index + 1])
            app.notebook.select(app.ide_tab)
    app.mainloop()


if __name__ == "__main__":
    main()
