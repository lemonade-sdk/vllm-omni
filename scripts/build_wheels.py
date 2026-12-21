"""Build one Linux ROCm wheel profile. Resolution happens only on the builder."""
import argparse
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
         "flash-attn", "rocm", "rocm-sdk-core", "rocm-sdk-libraries"}
DEVICES = ("rocm-sdk-device-", "amd-torch-device-", "amd-torchvision-device-")
AMD = AMD_HOSTS | {"rocm.nightlies.amd.com"}
PYPI = {"files.pythonhosted.org"}
TAGS = set(sys_tags())


def resolve(tmp, index, specs, *, amd_only=False):
    report = tmp / "report.json"
    args = ["--index-url", index, "--extra-index-url", index.rstrip("/") + "/vllm/"]
    for suffix in ("whl-multi-arch", "whl-multi-arch-staging"):
        args += ["--extra-index-url", f"https://rocm.nightlies.amd.com/{suffix}/"]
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


def collect(items, tmp, out, omni_path):
    packages = []
    for item in items:
        meta = item["metadata"]
        name = norm(meta["name"])
        if name == "vllm-omni" and omni_path:
            pkg = local(omni_path)
            if pkg["sha256"] != item["download_info"]["archive_info"]["hashes"]["sha256"]:
                fail("Resolver changed Omni")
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
    required = STACK | {prefix + target for prefix in DEVICES}
    if len(by_name) != len(packages) or required - by_name.keys():
        fail(f"Duplicate or missing wheels: {required - by_name.keys()}")
    for name, version in by_name.items():
        if name.startswith(("cuda-", "nvidia-", "cupy-cuda", "pytorch-triton")) or name in (
                "rocm-sdk-devel", "opencv-python"):
            fail(f"Unexpected runtime dependency: {name}")
        if "-device-" in name and not name.endswith("-device-" + target):
            fail(f"Foreign device: {name}")
        if name in required and name in versions and Version(version) != Version(versions[name]):
            fail(f"Stack pin mismatch: {name}")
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
    roots = [f"{n}=={versions[n]}" for n in sorted(STACK | {"rocm-sdk-device-" + target})]
    amd = resolve(tmp, index, roots, amd_only=True)
    specs = []
    for item in amd:
        name, url, digest = remote(item)
        extra = f"[device-{target}]" if name in ("torch", "torchvision") else ""
        specs.append(f"{name}{extra} @ {url}#sha256={digest}")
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
    packages = collect(resolve(tmp, index, specs), tmp, out, omni)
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
