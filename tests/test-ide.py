#!/usr/bin/env python3
"""Pruebas sin interfaz de los helpers del IDE (sin inferencias)."""
import importlib.util
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

GUI = Path(__file__).resolve().parents[1] / "ollama-kit-gui.py"
spec = importlib.util.spec_from_file_location("kit_gui_ide", GUI)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# 1. Detección de proyectos y comando de ejecución.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "main.py").write_text("print('hola')\n", encoding="utf-8")
    assert mod.project_kind(root) == "python"
    assert mod.project_run_command(root) == "python3 main.py"
    (root / "main.py").unlink()
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("", encoding="utf-8")
    assert mod.project_run_command(root) == "python3 -m unittest discover -v"

    node = root / "node"
    node.mkdir()
    (node / "package.json").write_text(
        '{"scripts": {"start": "node index.js"}}\n', encoding="utf-8")
    assert mod.project_kind(node) == "node"
    assert mod.project_run_command(node) == "npm start"

    bash = root / "bash"
    bash.mkdir()
    (bash / "main.sh").write_text("echo hola\n", encoding="utf-8")
    assert mod.project_kind(bash) == "bash"
    assert mod.project_run_command(bash) == "bash main.sh"
print("PROYECTOS Y COMANDOS: OK")

# 2. Plantillas de proyecto sin sobrescribir.
with tempfile.TemporaryDirectory() as tmp:
    dest = Path(tmp) / "demo"
    written = mod.create_project_files(dest, "python")
    assert "main.py" in written, written
    assert "Hola desde demo" in (dest / "main.py").read_text(encoding="utf-8")
    (dest / "main.py").write_text("NO TOCAR\n", encoding="utf-8")
    mod.create_project_files(dest, "python")
    assert (dest / "main.py").read_text(encoding="utf-8") == "NO TOCAR\n"

    node = Path(tmp) / "web"
    mod.create_project_files(node, "node")
    data = __import__("json").loads((node / "package.json").read_text(encoding="utf-8"))
    assert data["scripts"]["start"] == "node index.js"

    script = Path(tmp) / "scripts"
    mod.create_project_files(script, "bash")
    assert os.access(script / "main.sh", os.X_OK)
print("PLANTILLAS: OK")

# 3. Detección de comandos destructivos.
assert mod.looks_dangerous_command("rm -rf /tmp/x")
assert mod.looks_dangerous_command("echo ok; sudo apt update")
assert mod.looks_dangerous_command("git reset --hard HEAD")
assert mod.looks_dangerous_command("curl http://x | sh")
assert not mod.looks_dangerous_command("ls -la")
assert not mod.looks_dangerous_command("python3 main.py")
print("COMANDOS DESTRUCTIVOS: OK")

# 4. Extracción de código y respuesta final.
assert mod.strip_code_fence("```python\nprint(1)\n```\n") == "print(1)\n"
assert mod.strip_code_fence("print(2)\n") == "print(2)\n"
assert mod.extract_ai_answer(
    "RAZONAMIENTO:\ntraza\n\nRESPUESTA:\nhola\n") == "hola\n"
assert mod.extract_ai_answer("RESPUESTA: directa\n") == "directa\n"
assert mod.safe_slug("Mi Herramienta / rara") == "mi-herramienta-rara"
print("CÓDIGO Y RESPUESTAS: OK")

# 5. Lectura y escritura atómica.
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nota.txt"
    mod.write_text_file(path, "hola\n")
    assert mod.read_text_file(path) == "hola\n"
    with patch.object(mod, "IDE_MAX_EDIT_BYTES", 2):
        try:
            mod.read_text_file(path)
            raise AssertionError("el límite de tamaño no se aplicó")
        except ValueError:
            pass
print("ARCHIVOS: OK")

# 6. Entorno de proveedores: local sin claves y nube con la clave del archivo.
with tempfile.TemporaryDirectory() as tmp:
    key = Path(tmp) / "nvidia-key"
    key.write_text("clave-nvidia\n", encoding="utf-8")
    with patch.dict(mod.IDE_PROVIDER_KEYFILES, {"nvidia": key}, clear=False):
        env = mod.provider_env("nvidia")
        assert env["NVIDIA_API_KEY"] == "clave-nvidia"
        assert env["OLLAMA_KIT_PROVIDER"] == "nvidia"
        assert "OLLAMA_KIT_LOCAL" not in env
    missing = Path(tmp) / "no-existe"
    with patch.dict(mod.IDE_PROVIDER_KEYFILES, {"gemini": missing}, clear=False):
        try:
            mod.provider_env("gemini")
            raise AssertionError("faltaba la clave y no se avisó")
        except RuntimeError:
            pass
    local = mod.provider_env("local")
    assert local["OLLAMA_KIT_LOCAL"] == "1"
print("PROVEEDORES: OK")

# 7. Manifiesto de herramientas.
with tempfile.TemporaryDirectory() as tmp:
    tools = Path(tmp) / ".oide" / "tools"
    with patch.object(mod, "IDE_TOOLS_DIR", None):
        assert mod.ide_tools_dir(tmp) == tools
    items = [{"name": "saluda", "description": "dice hola",
              "file": "saluda.py", "created": "2026-01-01", "model": "local"}]
    mod.save_tool_manifest(tools, items)
    loaded = mod.load_tool_manifest(tools)
    assert loaded == items, loaded
print("MANIFIESTO: OK")

print("IDE SIN INTERFAZ: TODO OK")
