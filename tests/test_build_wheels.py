import importlib.util
import shutil
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path
from subprocess import CalledProcessError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
if not importlib.util.find_spec("packaging"):
    raise unittest.SkipTest("Wheel builder tests require packaging")
import build_wheels as w


class WheelTests(unittest.TestCase):
    def setUp(self):
        self.target = "gfx1151"
        self.versions = w.read_json(w.ROOT / "locks/current.json")["base_versions"]
        self.versions["amd-torch-device-gfx1151"] = self.versions["torch"]
        self.versions["amd-torchvision-device-gfx1151"] = self.versions["torchvision"]
        self.packages = [dict(name=n, version=self.versions[n])
                         for n in w.STACK | {d + self.target for d in w.DEVICES}]

    def check(self, extra=(), omni=False, gguf=False):
        w.validate(self.packages + [dict(name=n, version="1") for n in extra],
                   self.target, self.versions, omni, gguf)

    def test_exact_pins(self):
        for target in w.TARGETS:
            roots = w.amd_roots(self.versions, target)
            self.assertIn(f"rocm-sdk-device-{target}===" + self.versions["rocm"], roots)
            self.assertFalse(any(spec.startswith("rocm=") for spec in roots))
            for spec in roots:
                req = w.Requirement(spec)
                self.assertIn(self.versions[req.name], req.specifier)
            flash = next(w.Requirement(s) for s in roots if s.startswith("flash-attn="))
            self.assertNotIn("2.8.3+rocm10.2.0a20261019.0e60e39", flash.specifier)

    def test_torch_family(self):
        family = dict(name="amd-torch-device-gfx115x", version=self.versions["torch"])
        self.packages.append(family)
        self.check()
        for name in ("amd-torch-device-gfx110x", "rocm-sdk-device-gfx115x"):
            with self.assertRaises(RuntimeError):
                self.check([name])
        family["version"] = "2.14.0+rocm10.2"
        with self.assertRaises(RuntimeError):
            self.check()

    def test_triton_conflict_is_exactly_scoped(self):
        torch = dict(name="torch", version=self.versions["torch"])
        amd = [{"metadata": torch}]
        self.assertFalse(w.torch_needs_repack(self.versions, amd))
        torch["requires_dist"] = ["triton==" + w.TORCH_TRITON]
        with patch.object(w, "remote", return_value=("torch", "unused", w.TORCH_SHA)):
            self.assertTrue(w.torch_needs_repack(self.versions, amd))
            for spec in ("triton>=3.9", "triton==" + w.TORCH_TRITON.replace("10.3", "10.2")):
                torch["requires_dist"] = [spec]
                with self.assertRaises(RuntimeError):
                    w.torch_needs_repack(self.versions, amd)
        torch["requires_dist"] = ["triton==" + w.TORCH_TRITON]
        with patch.object(w, "remote", return_value=("torch", "unused", "0" * 64)):
            with self.assertRaises(RuntimeError):
                w.torch_needs_repack(self.versions, amd)

    def test_features(self):
        self.check()
        self.check(["vllm-omni"], True)
        self.check(["vllm-gguf-plugin"], False, True)
        self.check(["vllm-omni", "vllm-gguf-plugin"], True, True)
        with self.assertRaises(RuntimeError):
            self.check(["vllm-omni"])
        with self.assertRaises(RuntimeError):
            self.check(gguf=True)

    def test_wrong_stack(self):
        for name in ("torch", "nvidia-cudnn", "cuda-python", "rocm-sdk-devel",
                     "amd-torch-device-gfx950", "rocm-sdk-device-all"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                self.check([name])
        next(p for p in self.packages if p["name"] == "torch")["version"] = "0"
        with self.assertRaises(RuntimeError):
            self.check()
        next(p for p in self.packages if p["name"] == "torch")["version"] = self.versions["torch"]
        self.packages.pop()
        with self.assertRaises(RuntimeError):
            self.check()

    def test_origin(self):
        info = dict(url="https://files.pythonhosted.org/torch.whl",
                    archive_info={"hashes": {"sha256": "a" * 64}})
        item = dict(metadata={"name": "torch"}, download_info=info)
        with self.assertRaises(RuntimeError):
            w.remote(item)
        info["url"] = "https://stable.repo.amd.com/torch.whl"
        self.assertEqual(w.remote(item)[0], "torch")
        info["archive_info"]["hashes"]["sha256"] = "a"
        with self.assertRaises(RuntimeError):
            w.remote(item)

    def test_collect(self):
        wheel = "torch-2.14.0%2Brocm10.3.0a20261124-py3-none-any.whl"
        url = "https://rocm.frameworks-nightlies.amd.com/" + wheel
        info = dict(url=url, archive_info={"hashes": {"sha256": "b" * 64}})
        meta = dict(name="torch", version=self.versions["torch"])
        item = dict(metadata=meta, download_info=info)
        with patch.object(w, "size_of", return_value=12345):
            pkg, = w.collect([item], None, None, None)
            self.assertEqual(pkg["size"], 12345)
            self.assertEqual(pkg["url"], url)
            meta["version"] = "2.14.0+cu130"
            with self.assertRaises(RuntimeError):
                w.collect([item], None, None, None)

    def test_collect_vllm_copy_returns_string(self):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            out = tmp / "out"
            out.mkdir()
            version = self.versions["vllm"]
            wheel = tmp / f"vllm-{version}-cp314-cp314-linux_x86_64.whl"
            wheel.write_bytes(b"fixture")
            digest = w.sha256(wheel)
            url = "https://rocm.frameworks-nightlies.amd.com/" + wheel.name
            item = {"metadata": {"name": "vllm", "version": version},
                    "download_info": {"url": url, "archive_info": {
                        "hashes": {"sha256": digest}}}}
            with patch.object(w, "fetch", return_value=wheel):
                packages = w.collect([item], tmp, out, None)
            self.assertEqual(packages, [w.local(out / wheel.name)])
            self.assertEqual(packages[0]["sha256"], digest)
            self.assertEqual((out / wheel.name).read_bytes(), b"fixture")

    def test_lock(self):
        pkg = w.record("demo-1-py3-none-any.whl", "a" * 64, 15)
        self.assertEqual(w.requirements([pkg], Path("/tmp")),
                         "demo @ file:///tmp/demo-1-py3-none-any.whl --hash=sha256:" + "a"*64 + "\n")
        with self.assertRaises(RuntimeError):
            w.record("demo-1-cp39-cp39-win32.whl", "a"*64, 15)


@unittest.skipUnless(importlib.util.find_spec("wheel"), "requires wheel")
class MetadataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fixture(self, name, headers, version="1"):
        src = self.root / f"{name}-{version}"
        info = src / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.2\nName: {name}\nVersion: {version}\n{headers}\n\nDescription\n")
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        (src / (name + ".py")).write_text("value = 1\n")
        w.run([sys.executable, "-m", "wheel", "pack", src, "-d", self.root])
        return self.root / f"{name}-{version}-py3-none-any.whl"

    @unittest.skipUnless(importlib.util.find_spec("setuptools") and
                         importlib.util.find_spec("pip"), "requires builder tools")
    def test_rocm_sdist_to_locked_wheel(self):
        # Exercise real pip against an offline simple index containing only an sdist.
        version = "10.3.0a20261124"
        src = self.root / ("rocm-" + version)
        src.mkdir()
        (src / "setup.py").write_text(
            f"from setuptools import setup\nsetup(name='rocm', version='{version}')\n")
        index = self.root / "simple"
        project = index / "rocm"
        project.mkdir(parents=True)
        archive = shutil.make_archive(str(project / src.name), "gztar", self.root, src.name)
        (project / "index.html").write_text(f'<a href="{Path(archive).name}">sdist</a>')
        with patch.object(w, "NIGHTLY", index.as_uri() + "/"):
            wheel = w.build_rocm_meta(self.root, version)
            items = w.resolve(self.root, index.as_uri(), [str(wheel)], amd_only=True)
        packages = w.collect(items, self.root, self.root, None, wheel)
        self.assertEqual(packages, [w.local(wheel)])
        if shutil.which("uv"):
            w.install(self.root, self.root, packages)
        items[0]["download_info"]["archive_info"]["hashes"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "Resolver changed rocm"):
            w.collect(items, self.root, self.root, None, wheel)

    @unittest.skipUnless(importlib.util.find_spec("pip"), "requires pip")
    def test_pip_rejects_mixed_flash_build(self):
        versions = w.read_json(w.ROOT / "locks/current.json")["base_versions"]
        spec, = [r for r in w.amd_roots(versions, "gfx1151") if r.startswith("flash-attn=")]
        index = self.root / "simple"
        for root, version in ((index, "2.8.3+rocm10.2.0a20261019.0e60e39"),
                              (index / "vllm", "2.8.3")):
            wheel = self.fixture("flash_attn", "", version)
            project = root / "flash-attn"
            project.mkdir(parents=True)
            (project / "index.html").write_text(f'<a href="{wheel.as_uri()}">wheel</a>')
        with patch.object(w, "NIGHTLY", index.as_uri() + "/"):
            item, = w.resolve(self.root, index.as_uri(), [spec], amd_only=True)
        self.assertEqual(item["metadata"]["version"], "2.8.3")

    def test_torch_repack_preserves_version_and_payload(self):
        version = "2.14.0+rocm10.3.0a20261124"
        source = self.fixture("torch", "Requires-Dist: triton==" + w.TORCH_TRITON
                              + "\nRequires-Dist: filelock", version)
        with patch.object(w, "TORCH_SHA", w.sha256(source)):
            result = w.repack_torch(source, self.root)
        self.assertEqual(w.local(result)["version"], version)
        self.assertIn("-1lemonade-", result.name)
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(result) as rebuilt:
            self.assertEqual(original.read("torch.py"), rebuilt.read("torch.py"))
            meta = rebuilt.read(f"torch-{version}.dist-info/METADATA").decode()
            self.assertIn("Requires-Dist: triton==" + w.VLLM_TRITON, meta)
            self.assertIn("Requires-Dist: filelock", meta)
            self.assertNotIn(w.TORCH_TRITON, meta)
        item = {"metadata": {"name": "torch", "version": version},
                "download_info": {"url": result.as_uri(), "archive_info": {
                    "hashes": {"sha256": w.sha256(result)}}}}
        self.assertEqual(w.collect([item], self.root, self.root, None,
                                   torch_path=result), [w.local(result)])

    def test_torch_repack_repairs_stale_record_only_for_pinned_archive(self):
        version = "2.14.0+rocm10.3.0a20261124"
        source = self.fixture("torch", "Requires-Dist: triton==" + w.TORCH_TRITON, version)
        modified = self.root / "modified"
        modified.mkdir()
        bad = modified / source.name
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(bad, "w") as archive:
            for entry in original.infolist():
                archive.writestr(entry, b"value = 2\n" if entry.filename == "torch.py"
                                 else original.read(entry))
        with self.assertRaises(RuntimeError):
            w.repack_torch(bad, self.root)
        with patch.object(w, "TORCH_SHA", w.sha256(bad)):
            result = w.repack_torch(bad, self.root)
        with zipfile.ZipFile(result) as archive:
            self.assertEqual(archive.read("torch.py"), b"value = 2\n")
        w.run([sys.executable, "-m", "wheel", "unpack", result, "-d", modified])

    def test_quark_repack(self):
        version = w.QUARK_VERSION
        source = self.fixture("amd_quark", "Requires-Python: <3.14,>=3.11\n"
                              "Requires-Dist: numpy", version)
        with self.assertRaises(RuntimeError):
            w.repack_quark(source, self.root)
        with patch.object(w, "QUARK_SHA", w.sha256(source)):
            result = w.repack_quark(source, self.root)
        self.assertEqual(w.local(result)["version"], version)
        self.assertIn("-1lemonade-", result.name)
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(result) as rebuilt:
            self.assertEqual(original.read("amd_quark.py"), rebuilt.read("amd_quark.py"))
            meta = rebuilt.read(f"amd_quark-{version}.dist-info/METADATA").decode()
            self.assertIn("Requires-Python: >=3.11,<3.15", meta)
            self.assertIn("Requires-Dist: numpy", meta)
        item = {"metadata": {"name": "amd-quark", "version": version},
                "download_info": {"url": result.as_uri(), "archive_info": {
                    "hashes": {"sha256": w.sha256(result)}}}}
        self.assertEqual(w.collect([item], self.root, self.root, None,
                                   quark_path=result), [w.local(result)])

    def test_omni(self):
        source = self.fixture("vllm_omni", "Requires-Python: <3.14,>=3.11\n"
                              "Requires-Dist: openai-whisper>=1\nRequires-Dist: soundfile")
        wheel = w.adapt(source, self.root, omni=True)
        with zipfile.ZipFile(wheel) as z:
            meta = z.read("vllm_omni-1+lemonade.1.dist-info/METADATA").decode()
            self.assertIn("Requires-Python: >=3.14,<3.15", meta)
            self.assertIn("Requires-Dist: soundfile", meta)
            self.assertNotIn("openai-whisper", meta)
            self.assertIn("Description", meta)

    @unittest.skipUnless(shutil.which("uv"), "requires uv")
    def test_clean_install(self):
        src = self.fixture("demo", "Requires-Dist: opencv-python>=1")
        consumer = w.adapt(src, self.root)
        provider = self.fixture("opencv_python_headless", "Requires-Python: >=3")
        packages = [w.local(consumer), w.local(provider)]
        py = w.install(self.root, self.root, packages)
        w.run([py, "-I", "-c", "import demo; assert demo.value == 1"])
        packages[0]["sha256"] = "0" * 64
        with self.assertRaises(CalledProcessError):
            w.install(self.root, self.root, packages)


class ProfileTests(unittest.TestCase):
    def test_release(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            args = Namespace(target="gfx950", release_tag="wheels-gfx950-12-1")
            local = w.record("demo-1+rocm-py3-none-any.whl", "a" * 64, 15)
            remote = w.record("https://files.pythonhosted.org/pkg-1-py3-none-any.whl",
                              "b" * 64, 10)
            w.write_profile(args, out, [remote, local], ["gguf"])
            profile = w.read_json(out / "lemonade-profile.json")
            self.assertFalse(profile["hardware_tested"])
            self.assertEqual(profile["packages"][1], remote)
            self.assertEqual(profile["packages"][0]["url"],
                             "https://github.com/lemonade-sdk/vllm-omni/releases/download/"
                             "wheels-gfx950-12-1/demo-1%2Brocm-py3-none-any.whl")
            self.assertEqual((out / "requirements.lock").read_text(),
                             w.requirements(profile["packages"]))
            w.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out)
