"""Streamlit entry point for the original TrueSky AI V4.0.1 release archive."""
from pathlib import Path, PurePosixPath
import hashlib
import os
import runpy
import sys
import tempfile
import zipfile

root = Path(__file__).resolve().parent
archive = root / "TrueSky_AI_GitHub_Ready.zip"
if not archive.is_file():
    raise FileNotFoundError(f"Release archive missing: {archive}")
digest = hashlib.sha256(archive.read_bytes()).hexdigest()[:16]
target = Path(tempfile.gettempdir()) / ("truesky-release-" + digest)
with zipfile.ZipFile(archive) as package:
    entries = package.infolist()
    if sum(e.file_size for e in entries) > 500 * 1024**2:
        raise ValueError("Unexpected expanded release size")
    for entry in entries:
        path = PurePosixPath(entry.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in entry.filename or (path.parts and ":" in path.parts[0]):
            raise ValueError("Unsafe archive path")
    if not (target / ".extracted").exists():
        target.mkdir(parents=True, exist_ok=True)
        package.extractall(target)
        (target / ".extracted").touch()
apps = sorted(target.rglob("app.py"))
apps = [p for p in apps if (p.parent / "engine.py").is_file()]
if len(apps) != 1:
    raise RuntimeError(f"Expected one application beside engine.py; found {len(apps)}")
entry = apps[0]
sys.path.insert(0, str(entry.parent))
os.chdir(entry.parent)
runpy.run_path(str(entry), run_name="__main__")
