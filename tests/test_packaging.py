import copy
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
import build_bundle as b
import validate_bundle as v
import publish_release as pub


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.pins = b.read_json(ROOT / "pins.json")

    def test_pins_and_tag(self):
        b.validate_pins(self.pins)
        self.assertIn(self.pins["omni"]["version"], b.release_tag(self.pins))
        self.assertNotIn("latest", b.release_tag(self.pins))
        q = copy.deepcopy(self.pins)
        q["amd"]["sha256"] = "bad"
        with self.assertRaises(RuntimeError): b.validate_pins(q)

    def test_protected(self):
        for p in ("torch", "vllm", "numpy", "rocm", "ROCm_SDK_Core", "nvidia-cublas", "pytorch-triton-rocm", "torch-unknown-extension", "opencv-python-headless"):
            self.assertTrue(b.protected(p))
        self.assertFalse(b.protected("vllm-omni"))
        self.assertFalse(b.protected("torch-einops-utils"))
        self.assertFalse(b.protected("Torch_Einops_Utils"))

    def test_reject_untrusted_url_and_filename(self):
        for url in ("http://pypi.org/file", "https://pypi.org.evil.example/a", "https://user@pypi.org/a"):
            with self.assertRaises(RuntimeError): b.safe_url(url,b.WHEEL_HOSTS)
        with self.assertRaises(RuntimeError): b.filename("https://pypi.org/a%2fb")

    def test_resolver_protection(self):
        item = {"metadata":{"name":"torch","version":"2.13"},"download_info":{"url":"https://files.pythonhosted.org/torch-2.13-py3-none-any.whl","archive_info":{"hashes":{"sha256":"a"*64}}}}
        with self.assertRaises(RuntimeError): b.resolved_assets({"install":[item]}, {}, None)
        item["metadata"]["name"]="timm"
        self.assertEqual(b.resolved_assets({"install":[item]}, {}, None)[0]["name"],"timm")

    def test_einops_resolver_exception(self):
        item = {"metadata":{"name":"torch-einops-utils","version":"0.2.10"},
                "download_info":{"url":"https://files.pythonhosted.org/torch_einops_utils-0.2.10-py3-none-any.whl",
                                 "archive_info":{"hashes":{"sha256":"a"*64}}}}
        self.assertEqual(b.resolved_assets({"install":[item]}, {}, None)[0]["name"], "torch-einops-utils")
        item["metadata"]["name"] = "torch-unknown-extension"
        with self.assertRaises(RuntimeError): b.resolved_assets({"install":[item]}, {}, None)

    def test_opencv_substitution(self):
        packages = {"opencv-python-headless":{"version":"5.1.0.95"}}
        assets = [{"name":"opencv-python","version":"5.1.0.95"},
                  {"name":"cosmos-guardrail","version":"0.3.2"}]
        alias = b.opencv_substitution(assets, packages)
        self.assertEqual(alias["version"], "5.1.0.95")
        self.assertEqual(alias["provider"], "opencv-python-headless")
        self.assertIsNone(b.opencv_substitution(assets[1:], packages))
        with self.assertRaises(RuntimeError): b.opencv_substitution(assets, {})
        with self.assertRaises(RuntimeError): b.opencv_substitution(assets, {"opencv-python-headless":{"version":"4.0"}})
        with self.assertRaises(RuntimeError): b.opencv_substitution(assets, {**packages, "opencv-python":{"version":"5.1.0.95"}})
        with self.assertRaises(RuntimeError): b.opencv_substitution([*assets, {"name":"opencv-contrib-python","version":"5.1.0.95"}], packages)

    def test_opencv_pip_check_exception(self):
        consumers = {"cosmos-guardrail"}
        self.assertTrue(b.allowed_opencv_check("cosmos-guardrail 0.3.2 requires opencv-python, which is not installed.", consumers))
        self.assertFalse(b.allowed_opencv_check("cosmos-guardrail 0.3.2 requires torch, which is not installed.", consumers))
        self.assertFalse(b.allowed_opencv_check("other 1.0 requires opencv-python, which is not installed.", consumers))
        self.assertFalse(b.allowed_opencv_check("cosmos-guardrail 0.3.2 has requirement opencv-python>=6, but you have opencv-python 5.1.0.95.", consumers))

    def test_safe_extraction(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t); archive=t/"bad.tar.gz"
            with tarfile.open(archive,"w:gz") as f:
                i=tarfile.TarInfo("../escape"); i.size=1; f.addfile(i,io.BytesIO(b"x"))
            with self.assertRaises(tarfile.TarError): b.extract_bundle(archive,t/"dest")
            self.assertFalse((t/"escape").exists())

    def test_split_reassemble_and_hash(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t); temp=d/"work";temp.mkdir(); tag="vllm-omni-test"
            a=d/(tag+"-x64.tar.gz"); data=b"0123456789"*100; a.write_bytes(data); digest=b.sha256(a)
            files=b.split_archive(a,256)
            self.assertEqual((d/(tag+"-x64.partcount")).read_text(),"4\n")
            self.assertEqual(files[0].name,tag+"-x64.part01-of-04.tar.gz")
            b.write_json(d/"manifest.json",{"tag":tag,"archive_sha256":digest,"assets":{f.name:b.sha256(f) for f in files}})
            _,reassembled=v.verify_assets(d,temp)
            self.assertEqual(reassembled.read_bytes(),data)
            files[0].write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError): v.verify_assets(d,temp)

    def test_skip_qualification_report(self):
        import subprocess
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tag = "vllm-omni-test"
            archive = d / (tag + "-x64.tar.gz")
            archive.write_bytes(b"mock archive" * 100)
            digest = b.sha256(archive)
            files = b.split_archive(archive, 256)
            manifest = {"tag": tag, "archive_sha256": digest,
                        "assets": {f.name: b.sha256(f) for f in files}}
            b.write_json(d / "manifest.json", manifest)
            cmd = [sys.executable, str(ROOT / "scripts/validate_bundle.py"), str(d),
                   "--work-dir", str(d / "work"), "--skip-qualification"]
            subprocess.run(cmd, check=True, capture_output=True)
            report = b.read_json(d / "qualification-report.json")
            self.assertEqual(report["status"], "skipped")
            self.assertIn("NOT GPU-qualified", pub.qualification_notes(report, manifest, tag, skip_qualification=True))
            with self.assertRaises(RuntimeError):
                pub.qualification_notes(report, manifest, tag)
            for status in ("fail", "pass"):
                with self.assertRaises(RuntimeError):
                    pub.qualification_notes({**report, "status": status}, manifest, tag, skip_qualification=True)
            with self.assertRaises(RuntimeError):
                pub.qualification_notes({**report, "archive_sha256": "0" * 64}, manifest, tag, skip_qualification=True)
            files[0].write_bytes(b"corrupt")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse((d / "qualification-report.json").exists())

    def test_passed_qualification_report(self):
        tag = "vllm-omni-test"
        manifest = {"archive_sha256": "a" * 64}
        report = {"schema": 1, "status": "pass", "tag": tag,
                  "archive_sha256": manifest["archive_sha256"],
                  "gpu": {"arch": "gfx1151:sramecc-"},
                  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "revision": "b" * 40}
        self.assertIn("smoke test passed", pub.qualification_notes(report, manifest, tag))
        for changed in ({"revision": None}, {"gpu": {"arch": "gfx1100"}}, {"tag": "other"}):
            with self.assertRaises(RuntimeError):
                pub.qualification_notes({**report, **changed}, manifest, tag)

    def test_core_mutation_detection(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/"bin").mkdir();f=root/"bin/vllm-server";f.write_bytes(b"base")
            snapshot=b.core_snapshot(root,{"packages":{}});b.verify_core(root,snapshot)
            f.write_bytes(b"changed")
            with self.assertRaises(RuntimeError):b.verify_core(root,snapshot)

    def test_wav_validation(self):
        stream=io.BytesIO()
        with wave.open(stream,"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b"\x01\x00\x02\x00"*2000)
        self.assertEqual(v.validate_wav(stream.getvalue())["frames"],4000)
        with self.assertRaises(RuntimeError):v.validate_wav(b"not audio")

    def test_new_console_script_relocates(self):
        import subprocess
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"staging"; sp=root/"lib/python3.14/site-packages"; sp.mkdir(parents=True)
            (root/"bin").mkdir(); py=root/"bin/python3.14"; py.symlink_to(sys.executable)
            exe=root/"bin/example"; exe.write_text(f"#!{py}\nprint('relocated')\n"); exe.chmod(0o755)
            meta=sp/"example-1.dist-info"; meta.mkdir(); (meta/"RECORD").write_text("../../../bin/example,,\n")
            info={"packages":{"example":{"version":"1","files":[str(exe)]}}}
            self.assertEqual(b.fix_entrypoints(root,sp,py,info,{},{}),["bin/example"])
            self.assertIn("sha256=",(meta/"RECORD").read_text())
            moved=Path(t)/"new path"; root.rename(moved)
            self.assertEqual(subprocess.check_output([moved/"bin/example"],text=True).strip(),"relocated")

    def test_launcher_relative(self):
        launch=b.launcher_text("python3.14","3.14")
        self.assertIn('exec "$BIN/python3.14"',launch)
        self.assertIn('vllm_omni.entrypoints.cli.main',launch)
        self.assertNotIn('/opt/',launch)

if __name__=="__main__": unittest.main()
