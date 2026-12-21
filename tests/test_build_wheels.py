import importlib.util
import shutil
import sys
import tempfile
import unittest
import zipfile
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
        self.packages = [dict(name=n, version=self.versions.get(n, "1"))
                         for n in w.STACK | {d + self.target for d in w.DEVICES}]

    def check(self, extra=(), omni=False, gguf=False):
        w.validate(self.packages + [dict(name=n, version="1") for n in extra],
                   self.target, self.versions, omni, gguf)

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
        from unittest.mock import patch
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

    def fixture(self, name, headers):
        src = self.root / (name + "-1")
        info = src / (name + "-1.dist-info")
        info.mkdir(parents=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.2\nName: {name}\nVersion: 1\n{headers}\n\nDescription\n")
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        (src / (name + ".py")).write_text("value = 1\n")
        w.run([sys.executable, "-m", "wheel", "pack", src, "-d", self.root])
        return self.root / (name + "-1-py3-none-any.whl")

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
