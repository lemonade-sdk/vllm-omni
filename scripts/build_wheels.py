"""Build one Linux ROCm wheel profile. Resolution happens only on the builder."""
import argparse
import base64
import csv
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote, urldefrag
from urllib.request import Request, urlopen

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import Version

from build_bundle import (
    AMD_HOSTS, ROOT, fail, fetch, filename, norm, pin_identity, read_json,
    require_hash, run, safe_url, sha256, validate_pins, write_json,
)

TARGETS = ("gfx1151", "gfx942", "gfx950")
PLUGIN = "497542d12327a67f806345438238ea702cadd824"
STACK = {"torch", "torchvision", "torchaudio", "triton", "vllm", "amd-aiter",
         "flash-attn", "rocm", "rocm-bootstrap", "rocm-sdk-core", "rocm-sdk-libraries"}
DEVICES = ("rocm-sdk-device-", "amd-torch-device-", "amd-torchvision-device-")
NIGHTLY = "https://nightly.repo.amd.com/rocm/whl-next/"
AMD = AMD_HOSTS | {"nightly.repo.amd.com"}
PYPI = {"files.pythonhosted.org"}
TAGS = set(sys_tags())


def build_rocm_meta(out, version):
    # TheRock publishes rocm as an sdist. Only this package may build from
    # source on CI. Do not reuse a wheel configured for a different build host.
    run([sys.executable, "-m", "pip", "--isolated", "wheel", "--no-cache-dir",
         "--no-deps", "--no-build-isolation", "--no-binary=rocm", "--index-url",
         NIGHTLY, "--wheel-dir", out, f"rocm==={version}"])
    wheel, = out.glob("rocm-*.whl")
    pkg = local(wheel)
    if pkg["name"] != "rocm" or Version(pkg["version"]) != Version(version):
        fail(f"Unexpected ROCm meta wheel: {wheel.name}")
    return wheel


def amd_roots(versions, target):
    # PEP 440 ==2.8.3 also selects 2.8.3+rocm10.2... from the general
    # framework index. Match the complete version, including any local label.
    names = (STACK - {"rocm", "triton"}) | {"rocm-sdk-device-" + target}
    return [f"{name}==={versions[name]}" for name in sorted(names)]


TORCH_TRITON = "3.9.0+git0a6e13e6.rocm10.3.0a20261124"
VLLM_TRITON = "3.8.0+git669b31ac"
TORCH_SHA = "12e01a1b2aa24a8b919bbd7bdd9a1a885168621aaa045027ef307db6d578c82d"


def torch_needs_repack(versions, amd):
    torch, = [i for i in amd if norm(i["metadata"]["name"]) == "torch"]
    meta = torch["metadata"]
    requirements = [r for r in map(Requirement, meta.get("requires_dist", []))
                    if norm(r.name) == "triton" and (not r.marker or r.marker.evaluate())]
    if all(versions["triton"] in r.specifier for r in requirements):
        return False
    if (meta["version"] != "2.14.0+rocm10.3.0a20261124"
            or versions["rocm"] != "10.3.0a20261124"
            or versions["vllm"] != "0.32.1.dev0+g5df63a720.d20261124.rocm103"
            or versions["triton"] != VLLM_TRITON
            or len(requirements) != 1
            or str(requirements[0].specifier) != "==" + TORCH_TRITON
            or remote(torch)[2] != TORCH_SHA):
        fail(f"Review Torch requirements against Triton pin: {requirements}")
    return True


def repack_torch(path, out):
    # Keep the distribution version intact: device wheels pin it exactly.
    # A distinct wheel build tag identifies the metadata-only adaptation.
    name, version, build_tag, _ = parse_wheel_filename(path.name)
    if (name != "torch" or str(version) != "2.14.0+rocm10.3.0a20261124"
            or build_tag or sha256(path) != TORCH_SHA):
        fail("Unexpected Torch wheel for Triton adaptation")
    with tempfile.TemporaryDirectory() as work:
        # AMD's reviewed archive has stale internal RECORD hashes. The outer
        # SHA256 above authenticates the exact input; never relax this for other
        # wheels. Preserve all payload bytes and regenerate RECORD with wheel pack.
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)):
                fail("Duplicate Torch archive member")
            for entry in entries:
                parts = entry.filename.rstrip("/").split("/")
                if (any(part in ("", ".", "..") for part in parts)
                        or "\\" in entry.filename or ":" in entry.filename
                        or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                    fail(f"Unsafe Torch archive member: {entry.filename}")
            record_name, = [n for n in names if n.endswith(".dist-info/RECORD")]
            for row in csv.reader(io.StringIO(archive.read(record_name).decode("utf-8"))):
                member, digest, size = row
                if not digest:
                    continue
                algorithm, expected = digest.split("=", 1)
                data = archive.read(member)
                actual = base64.urlsafe_b64encode(hashlib.new(algorithm, data).digest()).decode().rstrip("=")
                if actual != expected or (size and int(size) != len(data)):
                    print(f"Reviewed AMD Torch RECORD mismatch: {member}", flush=True)
            archive.extractall(work)
        # wheel pack regenerates RECORD; the old signatures cannot remain valid.
        info = Path(work) / record_name
        for suffix in (".jws", ".p7s"):
            info.with_name(info.name + suffix).unlink(missing_ok=True)

        metadata, = Path(work).glob("*.dist-info/METADATA")
        headers, sep, body = metadata.read_text().partition("\n\n")
        lines = []
        changed = 0
        for line in headers.splitlines():
            if line.startswith("Requires-Dist:"):
                req = Requirement(line.split(":", 1)[1].strip())
                if (norm(req.name) == "triton" and str(req.specifier) == "==" + TORCH_TRITON
                        and (not req.marker or req.marker.evaluate())):
                    req.specifier = Requirement("triton==" + VLLM_TRITON).specifier
                    line = f"Requires-Dist: {req}"
                    changed += 1
            lines.append(line)
        if changed != 1:
            fail("Expected exactly one reviewed Torch Triton requirement")
        metadata.write_text("\n".join(lines) + sep + body)
        run([sys.executable, "-m", "wheel", "pack", metadata.parent.parent,
             "--build-number", "1lemonade", "-d", out],
            env=dict(os.environ, SOURCE_DATE_EPOCH="1700000000"))
        result, = out.glob("torch-*-1lemonade-*.whl")
        with tempfile.TemporaryDirectory() as verify:
            run([sys.executable, "-m", "wheel", "unpack", result, "-d", verify])
        return result


QUARK_VERSION = "0.12.post1"
QUARK_URL = ("https://files.pythonhosted.org/packages/f5/39/"
             "6cd824701dbe02d9bba809cab86a821f9b3b2bed071623b19b102c0659c2/"
             "amd_quark-0.12.post1-py3-none-any.whl")
QUARK_SHA = "00a786f59259ce4412d3183b861cbc4eb8535b152bf0f1dc7080adfd9e6b5ad6"


def repack_quark(path, out):
    from packaging.specifiers import SpecifierSet

    name, version, build_tag, _ = parse_wheel_filename(path.name)
    if (name != "amd-quark" or str(version) != QUARK_VERSION or build_tag
            or sha256(path) != QUARK_SHA):
        fail("Unexpected Quark wheel for Python adaptation")
    with tempfile.TemporaryDirectory() as work:
        run([sys.executable, "-m", "wheel", "unpack", path, "-d", work])
        metadata, = Path(work).glob("*/*.dist-info/METADATA")
        headers, sep, body = metadata.read_text().partition("\n\n")
        lines = headers.splitlines()
        matches = [i for i, line in enumerate(lines) if line.startswith("Requires-Python:")]
        if len(matches) != 1 or SpecifierSet(lines[matches[0]].split(":", 1)[1].strip()) != SpecifierSet(">=3.11,<3.14"):
            fail("Review Quark Python compatibility metadata")
        lines[matches[0]] = "Requires-Python: >=3.11,<3.15"
        metadata.write_text("\n".join(lines) + sep + body)
        run([sys.executable, "-m", "wheel", "pack", metadata.parent.parent,
             "--build-number", "1lemonade", "-d", out],
            env=dict(os.environ, SOURCE_DATE_EPOCH="1700000000"))
        result, = out.glob("amd_quark-*-1lemonade-*.whl")
        with tempfile.TemporaryDirectory() as verify:
            run([sys.executable, "-m", "wheel", "unpack", result, "-d", verify])
        return result


def resolve(tmp, index, specs, *, amd_only=False):
    report = tmp / "report.json"
    args = ["--index-url", NIGHTLY, "--extra-index-url", index.rstrip("/") + "/vllm/",
            "--extra-index-url", index]
    if amd_only:
        args += ["--no-deps"]
    else:
        args += ["--extra-index-url", "https://pypi.org/simple"]
    run([sys.executable, "-m", "pip", "--isolated", "install", "--dry-run",
         "--ignore-installed", "--only-binary=:all:", "--report", report, *args, *specs])
    return read_json(report)["install"]


def remote(item):
    info = item["download_info"]
    name = norm(item["metadata"]["name"])
    url = urldefrag(info["url"]).url
    amd = name in STACK or name.startswith(("amd-", "rocm-", "pytorch-triton"))
    safe_url(url, AMD if amd else AMD | PYPI)
    if not re.fullmatch(r"https://[A-Za-z0-9._%+/-]+\.whl", url):
        fail(f"Not a direct wheel URL: {url}")
    digest = require_hash(info["archive_info"]["hashes"]["sha256"])
    return name, url, digest


def record(location, digest, size):
    name, version, _, tags = parse_wheel_filename(filename(location))
    if not tags.intersection(TAGS) or size <= 0:
        fail(f"Invalid wheel size or tags: {location}")
    return dict(name=str(name), version=str(version), url=location,
                sha256=require_hash(digest), size=size)


def local(path):
    path = Path(path)
    return record(path.name, sha256(path), path.stat().st_size)


def size_of(url):
    try:
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            if response.headers.get("Content-Length"):
                return int(response.headers["Content-Length"])
    except OSError:
        pass
    with urlopen(url, timeout=180) as response:
        return sum(len(b) for b in iter(lambda: response.read(1 << 20), b""))


def adapt(path, out, *, omni=False):
    """Repack only metadata, retaining upstream code and licenses. Regenerate RECORD."""
    name, version, _, _ = parse_wheel_filename(path.name)
    if version.local or (name == "vllm-omni") != omni:
        fail(f"Unexpected input to metadata adaptation: {path}")
    with tempfile.TemporaryDirectory() as work:
        run([sys.executable, "-m", "wheel", "unpack", path, "-d", work])
        metadata, = Path(work).glob("*/*.dist-info/METADATA")
        info = metadata.parent
        new = f"{version}+lemonade.1"
        headers, sep, body = metadata.read_text().partition("\n\n")
        lines = []
        changed = set()
        for line in headers.splitlines():
            if line == f"Version: {version}":
                line = f"Version: {new}"
                changed.add("version")
            elif omni and line.startswith("Requires-Python:"):
                line = "Requires-Python: >=3.14,<3.15"
                changed.add("python")
            elif line.startswith("Requires-Dist:"):
                req = Requirement(line.split(":", 1)[1].strip())
                if not req.marker or req.marker.evaluate({"extra": ""}):
                    if omni and norm(req.name) == "openai-whisper":
                        changed.add("whisper")
                        continue
                    if norm(req.name) == "opencv-python":
                        req.name = "opencv-python-headless"
                        line = f"Requires-Dist: {req}"
                        changed.add("opencv")
            lines.append(line)
        expected = {"version", "python", "whisper"} if omni else {"version", "opencv"}
        if not expected <= changed:
            fail(f"Review upstream METADATA for {name}: {changed}")
        metadata.write_text("\n".join(lines) + sep + body)
        stem = name.replace("-", "_") + "-" + new
        info.rename(info.with_name(stem + ".dist-info"))
        for data in info.parent.glob("*.data"):
            data.rename(data.with_name(stem + ".data"))
        run([sys.executable, "-m", "wheel", "pack", info.parent, "-d", out])
        result, = out.glob(stem + "-*.whl")
        return result


def collect(items, tmp, out, omni_path, rocm_path=None, torch_path=None, quark_path=None):
    built = {"rocm": rocm_path, "vllm-omni": omni_path}
    if torch_path is not None:
        built["torch"] = torch_path
    if quark_path is not None:
        built["amd-quark"] = quark_path
    packages = []
    for item in items:
        meta = item["metadata"]
        name = norm(meta["name"])
        if name in built:
            path = built[name]
            info = item["download_info"]
            if not path or urldefrag(info["url"]).url != path.resolve().as_uri():
                fail(f"Unexpected local wheel source for {name}")
            pkg = local(path)
            if pkg["sha256"] != info["archive_info"]["hashes"]["sha256"]:
                fail(f"Resolver changed {name}")
        else:
            name, url, digest = remote(item)
            if name == "opencv-python":
                # All active consumers below are rewritten to the pinned headless provider.
                continue
            requirements = map(Requirement, meta.get("requires_dist", []))
            if name == "vllm":
                pkg = local(shutil.copy2(fetch(url, digest, tmp, AMD), out))
            elif any(norm(r.name) == "opencv-python" and
                   (not r.marker or r.marker.evaluate({"extra": ""})) for r in requirements):
                pkg = local(adapt(fetch(url, digest, tmp, AMD | PYPI), out))
            else:
                pkg = record(url, digest, 1)  # fill remote sizes concurrently below
        actual = Version(pkg["version"])
        expected = Version(meta["version"])
        if actual.local == "lemonade.1" and "://" not in pkg["url"] and name != "vllm":
            actual = Version(actual.public)
            expected = Version(expected.public)
        if pkg["name"] != name or actual != expected:
            fail(f"Wheel disagrees with report: {name}")
        packages.append(pkg)
    remote_packages = [p for p in packages if p["url"].startswith("https://")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for pkg, size in zip(remote_packages, pool.map(size_of, [p["url"] for p in remote_packages])):
            if size <= 0:
                fail(f"Invalid size for {pkg['url']}")
            pkg["size"] = size
    return packages


def validate(packages, target, versions, omni, gguf):
    by_name = {p["name"]: p["version"] for p in packages}
    devices = {prefix + target for prefix in DEVICES}
    required = STACK | devices
    if len(by_name) != len(packages) or required - by_name.keys():
        fail(f"Duplicate or missing wheels: {required - by_name.keys()}")
    for name, version in by_name.items():
        if name.startswith(("cuda-", "nvidia-", "cupy-cuda", "pytorch-triton")) or name in (
                "rocm-sdk-devel", "opencv-python"):
            fail(f"Unexpected runtime dependency: {name}")
        if "-device-" in name:
            # Torch can require both the exact target and its shared kernel
            # pack (e.g. gfx1151 and gfx115x). SDK packs must be target-only.
            family = "amd-torch-device-" + target[:-1] + "x"
            if name not in devices and name != family:
                fail(f"Foreign device: {name}")
            if name.startswith(("amd-torch-device-", "amd-torchvision-device-")):
                parent = "torchvision" if name.startswith("amd-torchvision-") else "torch"
                if Version(version) != Version(versions[parent]):
                    fail(f"Device pin mismatch: {name}")
        if name in required and name in versions and Version(version) != Version(versions[name]):
            fail(f"Stack pin mismatch: {name} {version}, expected {versions[name]}")
    for name, enabled in (("vllm-omni", omni), ("vllm-gguf-plugin", gguf)):
        if (name in by_name) != enabled:
            fail(f"Unexpected feature selection: {name}")


def requirements(packages, directory=None):
    lines = []
    for p in sorted(packages, key=lambda x: x["name"]):
        url = p["url"]
        if directory and "://" not in url:
            url = (directory / url).resolve().as_uri()
        spec = f"{p['name']} @ {url}" if "://" in url else "./" + url
        lines.append(f"{spec} --hash=sha256:{p['sha256']}\n")
    return "".join(lines)


def install(tmp, out, packages):
    env = tmp / "env"
    run(["uv", "venv", "--clear", "--python", sys.executable, env])
    py = env / "bin/python"
    lock = tmp / "install.txt"
    lock.write_text(requirements(packages, out))
    run(["uv", "pip", "install", "--python", py, "--no-deps", "--require-hashes",
         "--no-index", "--no-build", "--link-mode", "hardlink", "-r", lock])
    run(["uv", "pip", "check", "--python", py])
    return py


def plugin(tmp, out, py, target):
    src = tmp / "plugin"
    run(["git", "init", "-q", src])
    run(["git", "fetch", "--depth=1", "https://github.com/vllm-project/vllm-gguf-plugin.git",
         PLUGIN], cwd=src)
    run(["git", "checkout", "--detach", PLUGIN], cwd=src)
    run(["uv", "pip", "install", "--python", py, "--no-deps",
         "setuptools==80.9.0", "wheel==0.45.1", "ninja", "packaging"])
    run([py, "-c", "import torch; assert torch.version.hip"])
    env = dict(os.environ, PYTORCH_ROCM_ARCH=target,
               VLLM_GGUF_PLUGIN_LOCAL_VERSION_SUFFIX=f"{target}.g{PLUGIN[:10]}",
               PATH=str(py.parent) + os.pathsep + os.environ["PATH"])
    run([py, "setup.py", "bdist_wheel", "--dist-dir", out], cwd=src, env=env)
    wheel, = out.glob("vllm_gguf_plugin-*.whl")
    return local(wheel)


SMOKE = """
import importlib.metadata as md
import importlib.util
import sys
import torch, torchaudio, torchvision
assert torch.version.hip and importlib.util.find_spec("vllm")
if "omni" in sys.argv:
    import cv2
    assert importlib.util.find_spec("vllm_omni")
if "gguf" in sys.argv:
    import ctypes
    ep, = md.entry_points(group="vllm.general_plugins", name="gguf")
    assert ep.value == "vllm_gguf_plugin:register"
    dist = md.distribution("vllm-gguf-plugin")
    so, = [f for f in dist.files if str(f).startswith("vllm_gguf_plugin/_C_gguf")
           and str(f).endswith(".so")]
    ctypes.CDLL(str(dist.locate_file(so)))
"""


def build(args, tmp, out):
    pins = read_json(ROOT / "pins.json")
    validate_pins(pins)
    lock = read_json(ROOT / "locks/current.json")
    if pin_identity(pins) != lock["pins_sha256"]:
        fail("Refresh locks/current.json first")
    versions = lock["base_versions"]
    target = args.target
    index = pins["torch_index"]
    rocm = build_rocm_meta(out, versions["rocm"])
    amd = resolve(tmp, index, amd_roots(versions, target), amd_only=True)
    repack = torch_needs_repack(versions, amd)
    torch_path = None
    amd.extend(resolve(tmp, index, ["triton===" + versions["triton"]], amd_only=True))
    specs = [f"rocm[libraries,device-{target}] @ {rocm.resolve().as_uri()}"]
    for item in amd:
        name, url, digest = remote(item)
        if Version(item["metadata"]["version"]) != Version(versions[name]):
            fail(f"Unexpected AMD build for {name}: {url}")
        extra = f"[device-{target}]" if name in ("torch", "torchvision") else ""
        if name == "torch" and repack:
            torch_path = repack_torch(fetch(url, digest, tmp, AMD), out)
            specs.append(f"torch{extra} @ {torch_path.resolve().as_uri()}")
        else:
            specs.append(f"{name}{extra} @ {url}#sha256={digest}")
    if versions.get("amd-quark") != QUARK_VERSION:
        fail("Review Quark adaptation for changed AMD lock")
    quark = repack_quark(fetch(QUARK_URL, QUARK_SHA, tmp, PYPI), out)
    specs.append(f"amd-quark @ {quark.resolve().as_uri()}")
    omni = None
    if args.omni:
        asset = lock["omni"]
        if not pins["omni"]["allow_unsupported_python"] or set(pins["omni"]["omitted_requirements"]) != {"openai-whisper"}:
            fail("Review Omni compatibility policy")
        if filename(asset["url"]) != pins["omni"]["wheel"] or asset["sha256"] != pins["omni"]["sha256"]:
            fail("Omni lock mismatch")
        omni = adapt(fetch(asset["url"], asset["sha256"], tmp, PYPI), out, omni=True)
        specs += [str(omni), *pins["omni"]["additional_requirements"],
                  "opencv-python-headless==" + versions["opencv-python-headless"]]
    if args.gguf:
        gguf, = [p for p in lock["dependencies"] if p["name"] == "gguf"]
        specs += [safe_url(gguf["url"], PYPI) + "#sha256=" + require_hash(gguf["sha256"]),
                  "huggingface-hub>=1.26.0"]
    packages = collect(resolve(tmp, index, specs), tmp, out, omni, rocm, torch_path, quark)
    validate(packages, target, versions, args.omni, False)
    py = install(tmp, out, packages)
    if args.gguf:
        packages.append(plugin(tmp, out, py, target))
        validate(packages, target, versions, args.omni, True)
        py = install(tmp, out, packages)  # discard build tools
    features = [f for f in ("omni", "gguf") if getattr(args, f)]
    site = py.parent.parent / "lib/python3.14/site-packages"
    libs = [site / "torch/lib", site / "_rocm_sdk_core/lib/llvm/lib",
            *sorted(site.glob("_rocm_sdk_*/lib"))]
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
               FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE")
    run([py, "-I", "-c", SMOKE, *features], env=env)
    write_profile(args, out, packages, features)


def write_profile(args, out, packages, features):
    target = args.target
    if args.release_tag:
        base = "https://github.com/lemonade-sdk/vllm-omni/releases/download/"
        for p in packages:
            if "://" not in p["url"]:
                p["url"] = base + args.release_tag + "/" + quote(p["url"])
    packages.sort(key=lambda p: p["name"])
    data = dict(schema_version=1, backend="vllm", target=target, features=features,
                python=platform.python_version(), min_glibc=platform.libc_ver()[1],
                hardware_tested=False, packages=packages,
                expect={n: p["version"] for p in packages if (n := p["name"]) in
                        {"torch", "vllm", "vllm-omni", "vllm-gguf-plugin"}})
    if "gguf" in features:
        data["gguf_source"] = PLUGIN
    data["id"] = "-".join(["vllm", target, *features, pin_identity(data)[:16]])
    write_json(out / "lemonade-profile.json", data)
    (out / "requirements.lock").write_text(requirements(packages))
    (out / "SHA256SUMS").write_text("".join(
        f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--omni", action="store_true")
    parser.add_argument("--gguf", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/wheels")
    parser.add_argument("--release-tag", help="Replace local names with final release URLs")
    args = parser.parse_args()
    if args.release_tag is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.release_tag):
        parser.error("Invalid release tag")
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 14)):
        fail("Use Linux x86_64 CPython 3.14")
    dest = args.out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        fail(f"Output already exists: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        staging = Path(work) / "wheels"
        staging.mkdir()
        build(args, Path(work), staging)
        staging.rename(dest)
