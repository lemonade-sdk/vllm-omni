#!/usr/bin/env python3
"""Package an exact AMD portable vLLM bundle plus the Omni Python layer.

No system/active Python environment is modified. No GPU runtime is rebuilt.
Resolution is wheel-only; publication checks the archive and qualification status.
"""
from __future__ import annotations

import argparse
import email.parser
import base64
import csv
import hashlib
import html.parser
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPI = "https://pypi.org"
AMD_HOSTS = {"rocm.frameworks-nightlies.amd.com", "rocm.frameworks.amd.com", "repo.amd.com", "stable.repo.amd.com"}
WHEEL_HOSTS = AMD_HOSTS | {"files.pythonhosted.org", "pypi.org", "wheels.vllm.ai"}
SHA_RE = re.compile(r"[a-f0-9]{64}\Z")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*\Z")


def fail(message):
    raise RuntimeError(message)


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_hash(value):
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        fail(f"Invalid SHA-256: {value!r}")
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_url(url, hosts):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in hosts or parsed.username or parsed.password or parsed.port not in (None, 443):
        fail(f"Unexpected download origin: {url}")
    return url


def filename(url):
    name = urllib.parse.unquote(Path(urllib.parse.urlsplit(url).path).name)
    if not NAME_RE.fullmatch(name) or name in (".", ".."):
        fail(f"Unsafe asset name: {name!r}")
    return name


def run(cmd, *, env=None, capture=False, cwd=None):
    cmd = [str(x) for x in cmd]
    print("+", " ".join(cmd), flush=True, file=sys.stderr)
    return subprocess.run(cmd, check=True, env=env, cwd=cwd, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def fetch_json(url):
    with urllib.request.urlopen(safe_url(url, {"pypi.org"}), timeout=90) as f:
        safe_url(f.geturl(), {"pypi.org"})
        return json.load(f)


def fetch(url, digest, cache, hosts=WHEEL_HOSTS):
    safe_url(url, hosts)
    require_hash(digest)
    # Content-addressed: identical file names from different releases cannot collide.
    dest = Path(cache) / digest / filename(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(dest) == digest:
            return dest
        fail(f"Corrupt cached asset: {dest}; remove that file and retry")
    # Unique partial file; no concurrent writers to the final name until verified.
    fd, part = tempfile.mkstemp(prefix=".download-", dir=dest.parent)
    os.close(fd)
    part = Path(part)
    try:
        run(["curl", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
             "--retry", "4", "--retry-all-errors", "--connect-timeout", "30", "--output", part, url])
        actual = sha256(part)
        if actual != digest:
            fail(f"SHA-256 mismatch for {url}: expected {digest}, got {actual}")
        os.replace(part, dest)
        return dest
    finally:
        part.unlink(missing_ok=True)


def pypi_asset(project, version, name, expected=None):
    data = fetch_json(f"{PYPI}/pypi/{project}/{version}/json")
    matches = [f for f in data["urls"] if f["filename"] == name and not f.get("yanked")]
    if len(matches) != 1:
        fail(f"Expected a single non-yanked PyPI asset: {name}")
    f = matches[0]
    digest = require_hash(f["digests"]["sha256"])
    if expected and digest != expected:
        fail(f"PyPI metadata disagrees with pinned digest for {name}")
    return {"name": norm(project), "version": version, "url": safe_url(f["url"], WHEEL_HOSTS), "sha256": digest}


def validate_pins(p):
    if p.get("schema") != 1 or not isinstance(p.get("revision"), int) or p["revision"] < 1:
        fail("Invalid pins schema/revision")
    a, o = p["amd"], p["omni"]
    require_hash(a["sha256"]); require_hash(o["sha256"])
    safe_url(a["url"], AMD_HOSTS)
    if filename(a["url"]) != a["stem"] + ".tar.gz" or not a["stem"].startswith("vllm-portable-rocm-device-all-") or "latest" in a["stem"]:
        fail("AMD pin must be a dated, device-all archive")
    if not re.fullmatch(r"[0-9a-f]{7,40}", a["vllm_commit_prefix"]) or f"_g{a['vllm_commit_prefix']}" not in a["stem"]:
        fail("AMD pin lacks the expected vLLM source commit")
    if not re.fullmatch(r"[0-9a-f]{40}", o["source_commit"]):
        fail("Omni source commit must be immutable")
    if o["wheel"] != f"vllm_omni-{o['version']}-py3-none-any.whl":
        fail("Only a pinned upstream pure-Python Omni wheel is supported")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:rc\d+)?", o["version"]):
        fail("Invalid Omni version")
    if not re.fullmatch(r"3\.\d+", a["python"]):
        fail("Invalid bundled Python version")
    safe_url(p["torch_index"], AMD_HOSTS)
    for key, reason in o["omitted_requirements"].items():
        if norm(key) != key or not isinstance(reason, str) or not reason.strip() or protected(key):
            fail("Each omitted requirement needs a normalized name and specific reason; core packages cannot be omitted")


def release_tag(p):
    validate_pins(p)
    return f"vllm-omni{o_version(p)}-{p['amd']['stem'].removeprefix('vllm-portable-')}-r{p['revision']}"


def o_version(p):
    return p["omni"]["version"]


def extract_bundle(archive, dest):
    if not hasattr(tarfile, "data_filter"):
        fail("Host Python needs tarfile.data_filter (Python 3.12 or security-backported equivalent)")
    dest.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        # Only the hash-pinned upstream archive is extracted; reject unsafe paths,
        # links and device nodes. Never extract into an existing installation.
        tar.extractall(dest, filter="data")
    launchers = [f for f in dest.rglob("vllm-server") if f.parent.name == "bin" and f.is_file()]
    if len(launchers) != 1:
        fail(f"Expected one bin/vllm-server in AMD bundle, got {launchers}")
    return launchers[0].parent.parent


def protected(name):
    n = norm(name)
    # This pure-Python x-transformers helper is not part of the GPU stack.
    if n == "torch-einops-utils":
        return False
    return (n in {"rocm", "opencv-python-headless", "vllm", "torch", "torchvision", "torchaudio", "numpy", "triton", "pytorch-triton-rocm", "amd-aiter", "aiter", "flash-attn", "flash-attn-rocm", "amdsmi", "amd-smi", "amd-quark", "hip-python", "hip-python-as-cuda", "pytorch-triton", "pytorch-triton-amd"}
            or n.startswith(("rocm-", "amd-rocm-", "therock-", "triton-", "pytorch-triton-", "nvidia-", "cuda-", "cupy-cuda", "torch-")))


def env_for(root, sp, pip_dir=None):
    env = {k: v for k, v in os.environ.items() if not (k.startswith(("PYTHON", "PIP_")) or k in {"VIRTUAL_ENV", "CONDA_PREFIX", "LD_LIBRARY_PATH", "LD_PRELOAD", "VLLM_TARGET_DEVICE", "VLLM_OMNI_TARGET_DEVICE"})}
    libdirs = [root / "lib", sp / "torch/lib", sp / "_rocm_sdk_core/lib/llvm/lib"]
    libdirs.extend(sorted(sp.glob("_rocm_sdk_*/lib")))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in libdirs if p.is_dir())
    pythonpaths = [sp / "_rocm_sdk_core/share/amd_smi"]
    if pip_dir:
        pythonpaths.insert(0, pip_dir)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pythonpaths if p.is_dir())
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull
    env["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    clang = sp / "_rocm_sdk_core/lib/llvm/bin/clang"
    if clang.is_file():
        env["CC"] = str(clang)
    env["PATH"] = str(root / "bin") + os.pathsep + env.get("PATH", os.defpath)
    return env


def inventory(py, env):
    return json.loads(run([py, "-c", '''import importlib.metadata as m, json, re, sys, sysconfig
out = {}
for d in m.distributions():
    if not d.metadata.get("Name"): continue
    n = re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower()
    if n in out: raise RuntimeError("Duplicate distribution: " + n)
    out[n] = {"version": d.version, "location": str(d.locate_file("").resolve()), "files": [str(d.locate_file(f)) for f in (d.files or [])]}
print(json.dumps({"prefix": sys.prefix, "python": f"{sys.version_info.major}.{sys.version_info.minor}", "purelib": sysconfig.get_path("purelib"), "packages": out}))'''], env=env, capture=True))


def core_snapshot(root, info):
    files = {root / "bin/vllm-server", root / "bin/python3"}
    for n, d in info["packages"].items():
        if protected(n):
            if not d["files"]:
                fail(f"No file inventory for protected package {n}")
            for f in d["files"]:
                path = Path(f)
                if path.suffix == ".pyc" or not path.is_file():
                    continue
                if not path.resolve().is_relative_to(root.resolve()):
                    fail(f"Protected package file outside staging bundle: {path}")
                files.add(path)
    result = {}
    for path in sorted(files):
        if path.is_file():
            result[str(path.relative_to(root))] = sha256(path)
    return result


def verify_core(root, snapshot):
    for name, digest in snapshot.items():
        path = root / name
        if not path.is_file() or sha256(path) != digest:
            fail(f"AMD core file was changed: {name}")


def wheel_meta(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            fail(f"Expected one METADATA in {path}")
        return email.parser.BytesParser().parsebytes(z.read(names[0]))


def parse_requirements(py, env, specs, python_req, packages, p):
    # Use pip's packaging implementation under the *bundled* interpreter, so
    # environment markers and wheel compatibility reflect Python 3.14, not host Python.
    code = '''import json, sys
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.version import Version
q=json.load(sys.stdin)
print(json.dumps({"python_ok":SpecifierSet(q["python_req"]).contains(".".join(map(str, sys.version_info[:3])), prereleases=True), "requirements":[{"name":r.name,"spec":str(r),"satisfied":r.specifier.contains(q["packages"][canonicalize_name(r.name)],prereleases=True) if canonicalize_name(r.name) in q["packages"] else False} for r in map(Requirement,q["specs"]) if r.marker is None or r.marker.evaluate({"extra":""})]}))'''
    data = {"specs": specs, "python_req": python_req or "", "packages": {n: d["version"] for n,d in packages.items()}}
    result = json.loads(subprocess.run([str(py), "-c", code], input=json.dumps(data), text=True, env=env, check=True, stdout=subprocess.PIPE).stdout)
    if not result["python_ok"] and not p["omni"]["allow_unsupported_python"]:
        fail("Omni wheel excludes bundled Python; explicit reviewed opt-in required")
    if not result["python_ok"]:
        print("WARNING: ignoring Requires-Python for ONLY the verified Omni wheel; experimental", file=sys.stderr)
    return result


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.hrefs = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href: self.hrefs.append(href)


def select_torchaudio(py, env, index, torch_version):
    # Match the entire AMD local build stamp, not merely the public version or
    # ROCm major/minor. No PyPI CPU/CUDA fallback.
    url = index.rstrip("/") + "/torchaudio/"
    safe_url(url, AMD_HOSTS)
    try:
        with urllib.request.urlopen(url, timeout=90) as f:
            safe_url(f.geturl(), AMD_HOSTS)
            parser = Links(); parser.feed(f.read().decode("utf-8"))
    except Exception as e:
        fail(f"Cannot inspect AMD torchaudio index {url}: {e}; supply --torch-index or --torchaudio-url")
    candidates = [urllib.parse.urljoin(url, h) for h in parser.hrefs if urllib.parse.urlsplit(h).path.endswith(".whl")]
    code = '''import json, sys
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.version import Version
from urllib.parse import urlsplit,unquote
q=json.load(sys.stdin); stamp=Version(q["torch"]).local; tags=set(sys_tags()); out=[]
if stamp is None: raise RuntimeError("Torch has no AMD build stamp")
for u in q["urls"]:
    try: n,v,_,t=parse_wheel_filename(unquote(urlsplit(u).path.rsplit("/",1)[-1]))
    except Exception: continue
    if n=="torchaudio" and v.local==stamp and tags.intersection(t): out.append((v,u))
print(json.dumps([u for _,u in sorted(out,reverse=True)]))'''
    matches = json.loads(subprocess.run([str(py), "-c", code], input=json.dumps({"torch": torch_version, "urls": candidates}), text=True, env=env, check=True, stdout=subprocess.PIPE).stdout)
    if not matches:
        fail(f"No ABI candidate for torch {torch_version} at {url}; supply --torchaudio-url from AMD")
    return safe_url(matches[0], AMD_HOSTS)


def validate_audio_wheel(py, env, url, torch_version):
    safe_url(url, AMD_HOSTS)
    code = '''import sys
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.version import Version
n,v,_,tags=parse_wheel_filename(sys.argv[1]); stamp=Version(sys.argv[2]).local
if n!="torchaudio" or not stamp or v.local!=stamp or not tags.intersection(sys_tags()): raise RuntimeError("torchaudio wheel does not match AMD torch build stamp and interpreter")'''
    run([py, "-c", code, filename(url), torch_version], env=env)


def pip_run(py, env, *args):
    return run([py, "-m", "pip", "--disable-pip-version-check", "--no-input", "--no-cache-dir", *args], env=env)


def resolved_assets(report, packages, audio_url):
    result = []
    names = set()
    for item in report.get("install", []):
        metadata = item["metadata"]
        name = norm(metadata["name"])
        url = safe_url(item["download_info"]["url"], WHEEL_HOSTS)
        digest = require_hash(item["download_info"].get("archive_info", {}).get("hashes", {}).get("sha256"))
        if not filename(url).endswith(".whl") or item.get("is_yanked") or name in names:
            fail(f"Non-wheel, yanked or duplicate resolver result: {name}")
        if protected(name) and not (name == "torchaudio" and name not in packages and audio_url and urllib.parse.urldefrag(url)[0] == urllib.parse.urldefrag(audio_url)[0]):
            fail(f"Resolver attempted to install/replace protected GPU package {name}")
        names.add(name)
        result.append({"name": name, "version": metadata["version"], "url": url, "sha256": digest})
    return sorted(result, key=lambda a: a["name"])


def opencv_substitution(assets, packages):
    """Use the identical-version AMD headless provider, never co-install cv2 wheels.

    Keep the resolver's GUI wheel in the lock as evidence of the resolved version;
    it is never downloaded or installed. NVIDIA documents headless substitution
    for cosmos-guardrail; the actual guardrail package remains installed.
    """
    gui = [a for a in assets if a["name"] == "opencv-python"]
    variants = {"opencv-python", "opencv-python-headless",
                "opencv-contrib-python", "opencv-contrib-python-headless"}
    installed = variants.intersection(packages)
    planned = variants.intersection(a["name"] for a in assets)
    if len(installed) > 1 or (installed | planned) - {"opencv-python", "opencv-python-headless"}:
        fail("Unexpected or conflicting OpenCV distributions in AMD bundle/lock")
    if not gui:
        if len(installed | planned) > 1:
            fail("Multiple OpenCV distributions would share cv2")
        return None
    if installed != {"opencv-python-headless"} or planned != {"opencv-python"} or len(gui) != 1:
        fail("GUI OpenCV cannot be installed; need exactly one existing headless provider")
    provider = packages["opencv-python-headless"]["version"]
    if gui[0]["version"] != provider:
        fail(f"Cannot substitute OpenCV {gui[0]['version']} with AMD headless {provider}")
    return {"requirement": "opencv-python", "provider": "opencv-python-headless",
            "version": provider,
            "reason": "Identical-version headless cv2 provider; do not overwrite AMD files or disable guardrails"}


def opencv_alias_consumers(py, env, version):
    # Check installed METADATA under the bundled interpreter, not a blanket
    # pip-check exception. Each active specifier must accept the provider.
    code = '''import importlib.metadata as m, json, sys
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name
version = sys.argv[1]
assert m.version("opencv-python-headless") == version
try:
    m.version("opencv-python")
except m.PackageNotFoundError:
    pass
else:
    raise RuntimeError("Both OpenCV distributions are installed")
consumers = set()
for d in m.distributions():
    for spec in d.requires or []:
        r = Requirement(spec)
        if canonicalize_name(r.name) != "opencv-python": continue
        if r.marker and not r.marker.evaluate({"extra": ""}): continue
        if r.url or r.extras or not r.specifier.contains(version, prereleases=True):
            raise RuntimeError(f"Headless OpenCV {version} cannot satisfy {d.metadata['Name']}: {spec}")
        consumers.add(canonicalize_name(d.metadata["Name"]))
print(json.dumps(sorted(consumers)))'''
    return set(json.loads(run([py, "-c", code, version], env=env, capture=True)))


def allowed_opencv_check(line, consumers):
    match = re.fullmatch(r"(\S+) \S+ requires opencv-python, which is not installed\.", line.lower())
    return bool(match and norm(match[1]) in consumers)


def pin_identity(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def launcher_text(python_name, python_version):
    # Derived from the existing portable launcher contract, with relocation-safe
    # paths. No system Python and no write/chmod against ROCm libraries at runtime.
    return f'''#!/usr/bin/env bash
set -euo pipefail
BIN="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd -P)"
ROOT="$(dirname -- "$BIN")"
SP="$ROOT/lib/python{python_version}/site-packages"
export PATH="$BIN:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONPATH="$SP/_rocm_sdk_core/share/amd_smi"
LIBS="$ROOT/lib:$SP/torch/lib:$SP/_rocm_sdk_core/lib/llvm/lib"
for d in "$SP"/_rocm_sdk_*/lib; do
  if [[ -d "$d" ]]; then LIBS="$LIBS:$d"; fi
done
export LD_LIBRARY_PATH="$LIBS${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
if [[ -x "$SP/_rocm_sdk_core/lib/llvm/bin/clang" ]]; then
  export CC="$SP/_rocm_sdk_core/lib/llvm/bin/clang"
fi
exec "$BIN/{python_name}" -m vllm_omni.entrypoints.cli.main "$@"
'''


def fix_entrypoints(root, sp, py, final, base_packages, snapshot):
    """Repair staged-wheel console scripts without touching AMD core files."""
    changed = {}
    for name, pkg in final["packages"].items():
        if protected(name) and name in base_packages:
            continue
        if name in base_packages and pkg["version"] == base_packages[name]["version"]:
            continue
        for f in pkg["files"]:
            original = Path(f)
            if original.is_symlink():
                continue
            path = original.resolve()
            if path.parent != (root / "bin").resolve() or not path.is_file():
                continue
            if str(path.relative_to(root)) in snapshot:
                fail(f"Wheel script overlaps protected AMD file: {path}")
            data = path.read_bytes()
            lines = data.splitlines(keepends=True)
            if not lines or not lines[0].startswith(b"#!"):
                continue
            prefix = str(root).encode()
            if prefix not in b"".join(lines[:3]):
                continue
            if lines[0].startswith(b"#!" + prefix):
                rest = b"".join(lines[1:])
            elif len(lines) >= 3 and lines[0] == b"#!/bin/sh\n" and lines[1].startswith(b"'''exec'"):
                rest = b"".join(lines[3:])
            else:
                fail(f"Unknown absolute shebang form: {path}")
            shim = ("#!/bin/sh\n" + "'''exec' \"$(dirname -- \"$0\")/" + py.name + "\" \"$0\" \"$@\"\n' '''\n").encode()
            new = shim + rest
            path.write_bytes(new)
            changed[path] = ("sha256=" + base64.urlsafe_b64encode(hashlib.sha256(new).digest()).decode().rstrip("="), str(len(new)))
    for record in sp.glob("*.dist-info/RECORD"):
        with record.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        dirty = False
        for row in rows:
            if len(row) == 3 and (sp / row[0]).resolve() in changed:
                row[1:] = changed[(sp / row[0]).resolve()]; dirty = True
        if dirty:
            with record.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
    return sorted(str(p.relative_to(root)) for p in changed)


def packaging_source():
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True))
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": True}


def make_archive(root, out):
    compressor = ["pigz", "-n", "-1"] if shutil.which("pigz") else ["gzip", "-n", "-1"]
    cmd = ["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "--mtime=@0", "-cf", "-", "-C", str(root), "."]
    with out.open("wb") as f:
        tar = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        try:
            zipproc = subprocess.Popen(compressor, stdin=tar.stdout, stdout=f)
            tar.stdout.close()
            zrc = zipproc.wait(); trc = tar.wait()
            if zrc or trc: fail(f"Archive generation failed: tar={trc}, compressor={zrc}")
        finally:
            if tar.poll() is None: tar.kill(); tar.wait()


def split_archive(archive, limit):
    size = archive.stat().st_size
    if size <= limit:
        return [archive]
    total = math.ceil(size / limit)
    if total > 99:
        fail("Too many parts for Lemonade's two-digit part naming")
    stem = archive.name.removesuffix(".tar.gz")
    parts = []
    with archive.open("rb") as source:
        for i in range(1, total+1):
            path = archive.parent / f"{stem}.part{i:02d}-of-{total:02d}.tar.gz"
            remaining = limit
            with path.open("xb") as f:
                while remaining:
                    block = source.read(min(8*1024*1024, remaining))
                    if not block: break
                    f.write(block); remaining -= len(block)
            parts.append(path)
    if sum(f.stat().st_size for f in parts) != size:
        fail("Split byte count mismatch")
    archive.unlink()
    count = archive.parent / f"{stem}.partcount"
    count.write_text(f"{total}\n", encoding="ascii")
    return parts + [count]


def smoke_bundle(root, python_name, version, *, hosted=False):
    sp = root / "lib" / f"python{version}" / "site-packages"
    env = env_for(root, sp)
    py = root / "bin" / python_name
    if hosted:
        # Do not initialize vLLM's GPU/platform selection on a CPU-only host.
        # Still check the relocated interpreter, native library imports, package
        # discovery and launcher syntax; failures remain fatal.
        for name in ("vllm-server", "vllm-omni-server"):
            launcher = root / "bin" / name
            if not launcher.is_file() or not os.access(launcher, os.X_OK):
                fail(f"Missing executable launcher: {launcher}")
        run(["bash", "-n", root / "bin/vllm-omni-server"])
        code = """import cv2, torch, torchaudio, importlib.metadata as m, importlib.util, sys
from pathlib import Path
assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve()
assert torch.version.hip, 'Not a ROCm PyTorch build'
for name in ('vllm', 'vllm_omni'):
    spec = importlib.util.find_spec(name)
    assert spec and spec.origin and Path(spec.origin).resolve().is_relative_to(Path(sys.prefix).resolve()), name
print(torch.__version__, torchaudio.__version__, m.version('vllm'), m.version('vllm-omni'))"""
        run([py, "-c", code, root], env=env)
        print("Hosted CPU relocation checks passed; GPU-dependent launcher checks deferred", flush=True)
    else:
        run([root / "bin/vllm-server", "--help"], env=env)
        run([root / "bin/vllm-omni-server", "serve", "--help"], env=env)
        run([py, "-c", "import cv2, torch, torchaudio, vllm, vllm_omni; assert torch.version.hip; print(torch.__version__, torchaudio.__version__, vllm.__version__)"], env=env)


def build(args):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        fail("Building this AMD x64 bundle requires Linux x86_64")
    p = read_json(args.pins); validate_pins(p)
    a, o = p["amd"], p["omni"]
    cache = args.cache.resolve(); work = args.work_dir.resolve(); out = args.output.resolve()
    cache.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    if not args.resolve_only and (out / release_tag(p)).exists():
        fail(f"Output already exists: {out / release_tag(p)}; bump revision or choose another output")
    # ~10 GB download, ~25 GB extraction, archive + split and extra wheels.
    if not args.hosted_build and not args.resolve_only and work.stat().st_dev == out.stat().st_dev and shutil.disk_usage(work).free < 70 * 1024**3:
        fail("At least 70 GiB free when work and output share a filesystem")
    if shutil.disk_usage(work).free < 45 * 1024**3:
        fail("At least 45 GiB free in --work-dir is required before extracting AMD bundle")
    if not args.resolve_only and shutil.disk_usage(out).free < 25 * 1024**3:
        fail("At least 25 GiB free in --output is required for archive and split parts")
    locked = read_json(args.lock) if args.lock else None
    if locked and (locked.get("schema") != 1 or locked.get("pins_sha256") != pin_identity(p)):
        fail("Lock does not match pins.json; resolve and review a new lock")
    with tempfile.TemporaryDirectory(prefix="omni-", dir=work) as t:
        tmp = Path(t)
        if args.bundle:
            base = args.bundle.resolve()
            if sha256(base) != a["sha256"]: fail("Local AMD archive digest does not match pins.json")
        else:
            # On an ephemeral hosted runner, keep the large base download in
            # this build's private staging directory, not the reusable cache.
            base = fetch(a["url"], a["sha256"], tmp / "amd-download" if args.hosted_build else cache, AMD_HOSTS)
        root = extract_bundle(base, tmp / "extracted")
        if args.hosted_build and not args.bundle:
            base.unlink()  # only this build's private, already verified download
        py = root / "bin" / f"python{a['python']}"
        if not py.is_file(): py = root / "bin/python3"
        sp = root / "lib" / f"python{a['python']}" / "site-packages"
        if not py.is_file() or not sp.is_dir(): fail("Unexpected AMD portable Python layout; inspect archive")
        base_env = env_for(root, sp)
        info = inventory(py, base_env)
        if Path(info["prefix"]).resolve() != root.resolve() or Path(info["purelib"]).resolve() != sp.resolve() or info["python"] != a["python"]:
            fail("Bundled interpreter points outside expected staging prefix")
        packages = info["packages"]
        for n in ("vllm", "torch", "numpy"):
            if n not in packages: fail(f"Missing AMD package {n}")
        if "vllm-omni" in packages: fail("AMD base already contains Omni; review packaging policy")
        version = packages["vllm"]["version"]
        if version.split(".")[:2] != o["version"].split(".")[:2]:
            fail(f"vLLM/Omni major.minor mismatch: {version} vs {o['version']}")
        for n,d in packages.items():
            if not Path(d["location"]).resolve().is_relative_to(root.resolve()): fail(f"Unexpected host distribution {n}: {d['location']}")
        pip_name = f"pip-{p['pip_version']}-py3-none-any.whl"
        pip_asset = locked["pip"] if locked else pypi_asset("pip", p["pip_version"], pip_name)
        omni_asset = locked["omni"] if locked else pypi_asset("vllm-omni", o["version"], o["wheel"], o["sha256"])
        if pip_asset["name"] != "pip" or pip_asset["version"] != p["pip_version"] or filename(pip_asset["url"]) != pip_name:
            fail("Lock contains unexpected pip tool")
        if omni_asset["name"] != "vllm-omni" or omni_asset["version"] != o["version"] or omni_asset["sha256"] != o["sha256"] or filename(omni_asset["url"]) != o["wheel"]:
            fail("Lock contains unexpected Omni wheel")
        pip_wheel = fetch(pip_asset["url"], pip_asset["sha256"], cache)
        omni_wheel = fetch(omni_asset["url"], omni_asset["sha256"], cache)
        pip_dir = tmp / "pip-tool"
        with zipfile.ZipFile(pip_wheel) as z: z.extractall(pip_dir)
        env = env_for(root, sp, pip_dir)
        meta = wheel_meta(omni_wheel)
        parsed = parse_requirements(py, env, meta.get_all("Requires-Dist", []), meta.get("Requires-Python"), packages, p)
        required = []
        omitted = dict(o["omitted_requirements"])
        deviations = []
        for req in parsed["requirements"]:
            name = norm(req["name"])
            if name in omitted: continue
            if name == "vllm" and not req["satisfied"]:
                # Explicitly pinned, same-minor AMD development build based on the
                # matching upstream commit. Record the metadata mismatch; never replace it.
                deviations.append({"requirement": req["spec"], "bundled": version, "reason": "pinned AMD vLLM build, same major/minor; GPU validation required"})
                continue
            required.append(req["spec"])
        required.extend(o["additional_requirements"])
        constraints = tmp / "constraints.txt"
        constraints.write_text("\n".join(f"{n}=={d['version']}" for n,d in sorted(packages.items()) if protected(n)) + "\n")
        # Force pip to resolve the GUI dependency to the existing headless
        # version, so all transitive version bounds are checked before aliasing.
        if "opencv-python-headless" in packages:
            with constraints.open("a", encoding="utf-8") as f:
                f.write(f"opencv-python=={packages['opencv-python-headless']['version']}\n")
        audio_url = None
        if "torchaudio" not in packages:
            audio_url = (locked.get("torchaudio_url") if locked else args.torchaudio_url or select_torchaudio(py, env, args.torch_index or p["torch_index"], packages["torch"]["version"]))
            if not audio_url: fail("No ABI-matched torchaudio wheel in lock")
            validate_audio_wheel(py, env, audio_url, packages["torch"]["version"])
            required.append(f"torchaudio @ {audio_url}")
        if locked:
            assets = locked["dependencies"]
            # Revalidate locked identities and core protection before any install.
            seen = set()
            for asset in assets:
                n = asset["name"]
                if n != norm(n) or n in seen or not filename(asset["url"]).endswith(".whl") or (protected(n) and not (n == "torchaudio" and audio_url and urllib.parse.urldefrag(asset["url"])[0] == urllib.parse.urldefrag(audio_url)[0])):
                    fail(f"Invalid locked dependency: {asset}")
                safe_url(asset["url"], WHEEL_HOSTS); require_hash(asset["sha256"]); seen.add(n)
            if audio_url and "torchaudio" not in seen: fail("Lock omits required AMD torchaudio")
        else:
            report = tmp / "resolver.json"
            pip_run(py, env, "install", "--dry-run", "--report", report, "--only-binary=:all:", "--index-url", PYPI + "/simple/", "--constraint", constraints, *required)
            assets = resolved_assets(read_json(report), packages, audio_url)
        cv2_alias = opencv_substitution(assets, packages)
        lock = {"schema": 1, "pins_sha256": pin_identity(p), "pip": pip_asset, "omni": omni_asset,
                "torchaudio_url": audio_url, "dependencies": assets, "metadata_deviations": deviations,
                "unsupported_python": not parsed["python_ok"], "omitted_requirements": omitted,
                "opencv_substitution": cv2_alias,
                "base_versions": {n:d["version"] for n,d in sorted(packages.items()) if protected(n)}}
        if locked and lock != locked: fail("Reconstructed lock differs from reviewed lock or base metadata")
        if args.resolve_only:
            write_json(args.write_lock, lock)
            print(f"Resolved wheel lock: {args.write_lock}; review and commit before publishing")
            return
        snapshot = core_snapshot(root, info)
        # Use a reviewed, hash-verified wheel set, no network resolution in install.
        paths = []
        install_assets = [asset for asset in assets if not (cv2_alias and asset["name"] == "opencv-python")]
        for asset in install_assets:
            wheel = fetch(asset["url"], asset["sha256"], cache)
            wm = wheel_meta(wheel)
            if norm(wm["Name"]) != asset["name"] or wm["Version"] != asset["version"]:
                fail(f"Wheel metadata disagrees with lock: {wheel}")
            paths.append(wheel)
        if paths: pip_run(py, env, "install", "--no-index", "--no-deps", "--no-compile", "--prefix", root, *paths)
        cmd = ["install", "--no-index", "--no-deps", "--no-compile", "--prefix", root]
        if not parsed["python_ok"]: cmd.append("--ignore-requires-python")
        pip_run(py, env, *cmd, omni_wheel)
        verify_core(root, snapshot)
        final = inventory(py, base_env)
        for n,d in packages.items():
            if protected(n) and final["packages"].get(n, {}).get("version") != d["version"]:
                fail(f"AMD core distribution changed: {n}")
        if final["packages"].get("vllm-omni", {}).get("version") != o["version"]:
            fail("Omni did not install into the bundle")
        for asset in install_assets:
            if final["packages"].get(asset["name"], {}).get("version") != asset["version"]:
                fail(f"Locked dependency missing or incorrect: {asset['name']}")
        # Re-evaluate declared requirements (including transitive dependencies)
        # with pip check; permit only an explicitly recorded metadata deviation.
        consumers = opencv_alias_consumers(py, env, cv2_alias["version"]) if cv2_alias else set()
        checked = subprocess.run([str(py), "-m", "pip", "check"], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        allowed = []
        for line in checked.stdout.splitlines():
            low = line.lower()
            if (low.startswith("vllm-omni ") and (any(re.search(r"\bvllm\b", d["requirement"]) and "has requirement vllm" in low for d in deviations) or any(f"requires {n}, which is not installed" in low for n in omitted))):
                allowed.append(line)
            elif allowed_opencv_check(line, consumers):
                allowed.append(line)
            elif line != "No broken requirements found.":
                fail(f"Dependency check failed: {checked.stdout}")
        if checked.returncode and not allowed: fail(f"pip check failed: {checked.stdout}")
        rewritten = fix_entrypoints(root, sp, py, final, packages, snapshot)
        verify_core(root, snapshot)
        launcher = root / "bin/vllm-omni-server"
        if launcher.exists(): fail("Refusing to overwrite an AMD launcher")
        launcher.write_text(launcher_text(py.name, a["python"]), encoding="utf-8"); launcher.chmod(0o755)
        manifest = {"schema": 1, "tag": release_tag(p), "pins": p, "lock": lock,
                    "amd_core_files_verified": len(snapshot), "dependency_check_exceptions": allowed,
                    "rewritten_entrypoints": rewritten, "packaging_source": packaging_source(),
                    "build_smoke": "hosted-cpu" if args.hosted_build else "launcher-and-import",
                    "qualification": "experimental; see separate qualification report; not AMD-qualified Omni"}
        write_json(root / "lemonade-omni-manifest.json", manifest)
        # Relocate before running the launchers to catch absolute build paths.
        relocated = tmp / "relocated portable bundle"
        root.rename(relocated); root = relocated
        smoke_bundle(root, py.name, a["python"], hosted=args.hosted_build)
        with tempfile.TemporaryDirectory(prefix=".package-", dir=out) as d:
            staged = Path(d) / release_tag(p); staged.mkdir()
            archive = staged / (release_tag(p) + "-x64.tar.gz")
            make_archive(root, archive)
            whole_hash = sha256(archive)
            if args.hosted_build:
                # The archive is complete; do not keep the extracted runtime
                # while writing a second copy of the compressed data as parts.
                shutil.rmtree(root)
            assets_out = split_archive(archive, 1900 * 1024**2)
            write_json(staged / "manifest.json", {**manifest, "archive_sha256": whole_hash, "assets": {x.name:sha256(x) for x in assets_out}})
            write_json(staged / "wheel-lock.json", lock)
            to_hash = sorted(staged.iterdir())
            (staged / "SHA256SUMS").write_text("".join(f"{sha256(x)}  {x.name}\n" for x in to_hash), encoding="ascii")
            target = out / release_tag(p)
            staged.rename(target)
        print(f"Built candidate: {target}; GPU inference qualification not yet performed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pins", type=Path, default=ROOT / "pins.json")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--work-dir", type=Path, default=ROOT / ".work")
    ap.add_argument("--output", type=Path, default=ROOT / "dist")
    ap.add_argument("--bundle", type=Path, help="existing original AMD tar.gz (hash still checked)")
    ap.add_argument("--torch-index", help="AMD wheel simple index (if the default moved)")
    ap.add_argument("--torchaudio-url", help="exact AMD torchaudio wheel URL; ABI stamp and tags checked")
    ap.add_argument("--lock", type=Path, help="reviewed wheel lock; no online dependency resolution")
    ap.add_argument("--resolve-only", action="store_true", help="resolve dependencies without modifying bundle or packaging")
    ap.add_argument("--write-lock", type=Path, default=ROOT / "locks/current.json")
    ap.add_argument("--print-tag", action="store_true")
    ap.add_argument("--hosted-build", action="store_true", help="low-disk packaging and CPU-only relocation checks on a GitHub-hosted runner")
    args = ap.parse_args()
    if args.print_tag:
        print(release_tag(read_json(args.pins))); return
    if args.resolve_only and args.lock: ap.error("--resolve-only and --lock are mutually exclusive")
    if args.hosted_build and not args.lock: ap.error("--hosted-build requires a reviewed --lock")
    if args.lock and (args.torch_index or args.torchaudio_url): ap.error("AMD dependency URLs are taken only from the lock")
    build(args)


if __name__ == "__main__":
    try: main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError, tarfile.TarError) as e:
        print(f"ERROR: {e}", file=sys.stderr); sys.exit(1)
