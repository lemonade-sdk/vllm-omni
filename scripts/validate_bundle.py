#!/usr/bin/env python3
"""Verify release assets and optionally run a real ROCm TTS smoke test."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from build_bundle import (extract_bundle, env_for, fail, read_json, require_hash,
                          sha256, write_json)


def verify_assets(directory, temp):
    m = read_json(directory / "manifest.json")
    tag = m["tag"]
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", tag): fail("Unsafe tag")
    stem = tag + "-x64"
    names = m["assets"]
    if not isinstance(names, dict) or not names: fail("Missing assets")
    for name, digest in names.items():
        if Path(name).name != name or name in (".", "..") or sha256(directory / name) != require_hash(digest):
            fail(f"Asset hash mismatch: {name}")
    if f"{stem}.tar.gz" in names:
        if len(names) != 1: fail("Unexpected extra assets")
        archive = directory / f"{stem}.tar.gz"
    else:
        count_name = f"{stem}.partcount"
        if count_name not in names: fail("Missing partcount")
        count = int((directory / count_name).read_text())
        if not 2 <= count <= 99: fail("Invalid partcount")
        parts = [f"{stem}.part{i:02d}-of-{count:02d}.tar.gz" for i in range(1, count+1)]
        if set(names) != set(parts + [count_name]): fail("Part set does not match manifest")
        archive = temp / f"{stem}.tar.gz"
        with archive.open("xb") as out:
            for name in parts:
                with (directory / name).open("rb") as f:
                    while chunk := f.read(8 * 1024 * 1024): out.write(chunk)
    if sha256(archive) != require_hash(m["archive_sha256"]): fail("Whole archive SHA-256 mismatch")
    return m, archive


def stop_process(p):
    # Own process group only; never kill unrelated vLLM processes.
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try: p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
    # Workers may outlive their parent; terminate remaining group members.
    try: os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError: pass


def request(url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read(), response.headers.get("Content-Type", "")


def validate_wav(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate, frames, channels, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(frames)
    except (wave.Error, EOFError) as e:
        fail(f"Invalid PCM WAV from Omni: {e}; response starts {data[:160]!r}")
    if not 8000 <= rate <= 192000 or channels < 1 or frames < rate // 10 or len(raw) != frames*channels*width or raw == raw[:channels*width] * frames:
        fail("Invalid, too short, or constant audio output")
    return {"sample_rate":rate,"frames":frames,"channels":channels,"duration_seconds":round(frames/rate,3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path, help="directory containing manifest and split archive")
    ap.add_argument("--work-dir", type=Path, default=Path(".work"))
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", help="HF checkpoint or local snapshot")
    ap.add_argument("--revision", help="immutable HF commit, recommended for release qualification")
    ap.add_argument("--deploy-config", type=Path, help="custom single-GPU config; default: bundled qwen3_tts.yaml")
    ap.add_argument("--stage-overrides", default='{"0":{"gpu_memory_utilization":0.45,"max_num_seqs":1},"1":{"gpu_memory_utilization":0.25,"max_num_seqs":1}}')
    ap.add_argument("--trust-remote-code", action="store_true", help="explicit opt-in for trusted model code")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--gpu-arch", default="gfx1151", help="expected actual ROCm device architecture")
    ap.add_argument("--skip-qualification", action="store_true", help="verify release assets without GPU inference and record skipped status")
    args = ap.parse_args()
    directory = args.bundle.resolve(); work = args.work_dir.resolve(); work.mkdir(parents=True, exist_ok=True)
    # A failed rerun must never leave an old passing report behind.
    report_path = directory / "qualification-report.json"
    report_path.unlink(missing_ok=True)
    log_path = directory / "qualification.log"
    if args.skip_qualification and args.revision: ap.error("--revision is only used for GPU qualification")
    if args.revision and not re.fullmatch(r"[0-9a-f]{40}", args.revision): ap.error("--revision must be a full HF commit SHA")
    overrides = json.loads(args.stage_overrides)
    if not isinstance(overrides, dict): ap.error("--stage-overrides must be a JSON object")
    with tempfile.TemporaryDirectory(prefix="qualify-", dir=work) as t:
        temp = Path(t)
        manifest, archive = verify_assets(directory, temp)
        if args.skip_qualification:
            write_json(report_path, {"schema": 1, "status": "skipped", "tag": manifest["tag"],
                                     "archive_sha256": manifest["archive_sha256"],
                                     "reason": "GPU qualification explicitly skipped",
                                     "scope": "Release asset integrity verified; no GPU inference or AMD qualification"})
            print(f"GPU qualification skipped; archive integrity verified: {report_path}")
            return
        root = extract_bundle(archive, temp / "fresh extraction")
        version = manifest["pins"]["amd"]["python"]
        sp = root / "lib" / f"python{version}" / "site-packages"
        py = root / "bin" / f"python{version}"
        if not py.is_file(): py = root / "bin/python3"
        env = env_for(root, sp)
        gpu_code = '''import torch,json
assert torch.version.hip, "Not a ROCm PyTorch build"
assert torch.cuda.is_available(), "No ROCm GPU visible"
p=torch.cuda.get_device_properties(0)
a=torch.ones(1024,device="cuda"); assert (a*2).sum().item()==2048
print(json.dumps({"torch":torch.__version__,"hip":torch.version.hip,"gpu":p.name,"arch":getattr(p,"gcnArchName", ""),"visible_devices":torch.cuda.device_count()}))'''
        gpu = json.loads(subprocess.check_output([str(py), "-c", gpu_code], env=env, text=True).splitlines()[-1])
        if gpu["arch"].split(":")[0] != args.gpu_arch:
            fail(f"Expected {args.gpu_arch}, got {gpu['arch']}")
        if gpu["visible_devices"] != 1:
            fail("Smoke test expects one visible GPU; set HIP_VISIBLE_DEVICES before running")
        deploy = args.deploy_config.resolve() if args.deploy_config else sp / "vllm_omni/deploy/qwen3_tts.yaml"
        if not deploy.is_file(): fail(f"Missing Qwen3 TTS deploy YAML: {deploy}; supply --deploy-config")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
        cmd = [str(root / "bin/vllm-omni-server"), "serve", args.model, "--omni", "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", "lemonade-omni-smoke", "--deploy-config", str(deploy), "--stage-overrides", json.dumps(overrides), "--enforce-eager"]
        if args.revision: cmd += ["--revision",args.revision]
        if args.trust_remote_code: cmd += ["--trust-remote-code"]
        print("+", " ".join(cmd), flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                endpoint = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + args.timeout
                while time.monotonic() < deadline:
                    if p.poll() is not None: fail(f"Omni exited {p.returncode}; see {log_path}")
                    try:
                        data,_ = request(endpoint+"/v1/models",timeout=5)
                        if any(m.get("id")=="lemonade-omni-smoke" for m in json.loads(data).get("data",[])): break
                    except (OSError, ValueError, urllib.error.URLError): pass
                    time.sleep(2)
                else: fail(f"Omni startup timeout; see {log_path}")
                audio, mime = request(endpoint+"/v1/audio/speech", {"model":"lemonade-omni-smoke", "input":"This is a Lemonade ROCm speech synthesis test.", "task_type":"VoiceDesign", "instructions":"A clear, natural English speaking voice.", "response_format":"wav"},timeout=args.timeout)
                result = validate_wav(audio)
                if p.poll() is not None: fail("Omni process exited during inference")
            finally: stop_process(p)
        write_json(report_path, {"schema":1,"status":"pass","archive_sha256":manifest["archive_sha256"],"tag":manifest["tag"],
                                 "gpu":gpu,"test":"Qwen3-TTS VoiceDesign HTTP WAV smoke","model":args.model,"revision":args.revision,
                                 "deploy_sha256":sha256(deploy),"stage_overrides":overrides,"response_content_type":mime,"audio":result,
                                 "scope":"Lemonade packaging smoke only, not AMD qualification or validation of other models/GPUs"})
        print(f"PASS: {result}; {report_path}")

if __name__ == "__main__":
    try: main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"ERROR: {e}",file=sys.stderr); sys.exit(1)
