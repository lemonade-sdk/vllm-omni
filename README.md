# vLLM-Omni for Lemonade

Portable ROCm bundles based on AMD's device-all vLLM archive, with vLLM-Omni
and its dependencies added. No rebuild of vLLM, PyTorch, Triton or ROCm.

Experimental: Qwen3-TTS tested on Strix Halo (gfx1151), not AMD-qualified.
Python 3.14 support is experimental; `openai-whisper` is currently excluded.
See [pins.json](pins.json) for versions and packaging exceptions.

## ROCm wheel profiles for Lemonade (experimental)

Use **Actions → ROCm wheel profile** for a single Linux x86_64 environment.
Choose gfx1151, gfx942 or gfx950 and independently enable Omni and GGUF.
Start with gfx1151 and both options off. The portable workflow below is independent.
The archive's GPU qualification does not carry over to wheels.

The builder selects AMD's existing vLLM binary and uses the stack pins in
`locks/current.json`. If the pinned Torch wheel explicitly requires Triton
`3.9.0+git0a6e13e6.rocm10.3.0a20261124`, the wheel profile uses that exact
build instead of the archive's Triton 3.8. This combination needs GPU testing.
Conflicting requirements fail the build. Only the pinned `rocm` meta package
is built from AMD's [nightly source distribution](https://nightly.repo.amd.com/rocm/whl-next/rocm/).
Its wheel ships in the artifact. Runtime installs remain wheel-only.
Torch, torchvision and ROCm device wheels must match one GPU, including
any shared Torch family kernels. The vLLM wheel itself can contain code for
multiple GPUs. No portable archive is extracted. Missing nightly wheels or
an inconsistent dependency graph stop the build. Check the AMD indexes and
refresh the reviewed pins and lock together if an old build is unavailable.

### Local build

Use a fresh uv-managed CPython 3.14 environment, curl and sufficient space for
both the pip and uv caches. For CI set VLLM_WHEEL_RUNNER to a large Linux
runner label if necessary. GGUF requires Git, a matching ROCm development
toolchain including hipcc, and a C++ compiler. Use a separate output directory
for each invocation.

```sh
uv venv --managed-python --python 3.14 .builder
source .builder/bin/activate
uv pip install pip==26.0.1 wheel==0.46.3 packaging==26.0 setuptools==80.9.0
python -m unittest discover -s tests -p test_build_wheels.py -v
python scripts/build_wheels.py gfx1151 --out dist/halo
python scripts/build_wheels.py gfx950 --omni --gguf --out dist/mi350-omni-gguf
```

* Omni uses the hash-pinned upstream wheel. The local +lemonade.1 variant
  explicitly targets experimental Python 3.14 and omits the source-only
  openai-whisper dependency. Whisper pipelines remain unsupported. Active
  opencv-python consumers are repacked with their version constraints applied
  to opencv-python-headless to avoid competing cv2 installations.
* GGUF builds the pinned vllm-project/vllm-gguf-plugin against the resolved
  HIP Torch with PYTORCH_ROCM_ARCH set to the selected GPU. The builder
  removes the build environment and checks a fresh runtime, plugin entry
  point and shared library. The Python gguf package alone is not the plugin.

### Install and release contract

The artifact contains the unmodified AMD vLLM wheel, any adapted wheels,
optional plugin, lemonade-profile.json, requirements.lock and SHA256SUMS.
Other wheels remain at their original URLs for reuse in Lemonade's uv cache.
Only the builder resolves dependencies. Transitive versions may change between
builds. Review and pin the resulting profile, including all hashes, per release.

```sh
cd dist/halo
sha256sum -c SHA256SUMS
uv venv --managed-python --python "$(python -c 'import json; print(json.load(open("lemonade-profile.json"))["python"])')" .runtime
uv pip install --python .runtime/bin/python --no-deps --no-index --no-build \
  --require-hashes --link-mode hardlink -r requirements.lock
uv pip check --python .runtime/bin/python
```

The packages array uses Lemonade PR #4538's python_env::LockedWheel fields.
Local names are relative to the profile directory. The vLLM consumer must
select by target and features, enforce its own trusted origins and stack
rules, resolve local names, and use the shared installer. Keep the ROCm
library and amd_smi paths from the portable launcher relative to the new
venv. Use vllm.entrypoints.openai.api_server for base serving and
vllm_omni.entrypoints.cli.main for Omni. The SGLang-specific parser does
not accept these profiles.

The optional draft switch on main emits final GitHub release URLs instead
of local names. They work after publication. Test the local artifact on
the target GPU before publishing, including inference for each enabled
feature. CPU checks do not qualify hardware. Verify all published URLs,
sizes and hashes before adding a profile to Lemonade.

## Portable build

Linux x86_64, Python 3.12+, curl, GNU tar, gzip (or pigz), GCC and at least
80 GiB of free disk space, plus model storage.

```sh
python3 scripts/build_bundle.py --resolve-only
python3 scripts/build_bundle.py --lock locks/current.json
```

Only regenerate the lock when changing dependencies. Review and commit it.

## Test

```sh
python3 -m unittest discover -s tests -v
TAG=$(python3 scripts/build_bundle.py --print-tag)
HIP_VISIBLE_DEVICES=0 python3 scripts/validate_bundle.py "dist/$TAG"
```

## Release

Run [Build and qualify vLLM-Omni ROCm](https://github.com/lemonade-sdk/vllm-omni/actions/workflows/release.yml)
on `main` with `publish` enabled. `skip_qualification` (default: true) builds
on GitHub-hosted Ubuntu and publishes an unqualified prerelease. Disable it
and supply a pinned Qwen3-TTS model revision to use AMD DevLab for GPU tests.
Both modes verify release assets and publish a qualification status report.

For local publication, build from a clean commit on remote `main`, validate
with `--revision <model-commit>`, then run:

```sh
python3 scripts/publish_release.py "dist/$TAG" --publish
```

Update `pins.json` and regenerate the lock for new versions. Bump `revision`
when rebuilding an existing pin. Never overwrite published releases.

## License

Packaging code: MIT. Bundled software retains its upstream licenses.
