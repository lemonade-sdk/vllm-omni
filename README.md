# vLLM-Omni portable ROCm bundles for Lemonade

Experimental packaging only. AMD supplies the original device-all portable
vLLM bundle. This project layers the pinned upstream Omni wheel and its
additional dependencies onto an isolated extraction and packages a complete
relocatable runtime. It does not rebuild vLLM, PyTorch, Triton or ROCm.
The plain AMD archive and installed Lemonade backends are never modified.

## First build (local)

Linux x86_64, Python 3.12+ (host), curl, GNU tar, gzip or pigz, and GCC are
needed. Plan for **at least 80 GiB of free disk** on the build filesystem plus
model storage; the AMD archive alone is roughly 10 GiB. ROCm inference requires
an appropriate kernel and accessible GPU. The packaging process never installs
into the host Python environment. No system ROCm installation is performed.

```sh
python3 scripts/build_bundle.py --print-tag
python3 -m unittest discover -s tests -v
python3 scripts/build_bundle.py --resolve-only
# Inspect locks/current.json before committing it.
python3 scripts/build_bundle.py --lock locks/current.json
```

To reuse a downloaded original archive, append `--bundle /path/to/amd.tar.gz`
to both build commands. The exact upstream SHA-256 is checked even then.
`--cache`, `--work-dir`, `--output` select other storage locations. `--torch-index`
can point to an AMD simple wheel index; if no matching torchaudio is found,
`--torchaudio-url` accepts a specific AMD wheel with the exact torch build stamp
and interpreter/platform tags. Never use a CPU/CUDA PyPI torchaudio substitute.
If network, dependency resolution, ABI, or launch fails, no archive is released.
Do not work around the resolver by upgrading the protected AMD stack.

The initial pin tracks Lemonade's AMD 0.32.1 development bundle (upstream commit
prefix 5df63a720) and Omni 0.32.0. Omni upstream excludes Python 3.14. The
explicit `allow_unsupported_python` flag permits bypassing that metadata **only
for the verified upstream Omni wheel**, installed with `--no-deps`. Every other
wheel retains Python/platform filtering. Dependencies are resolved on the actual
bundled Python and locked with exact URLs and SHA-256. A declared version mismatch
against the same-minor pinned AMD vLLM is recorded, not silently replaced.
The initial pin explicitly omits `openai-whisper`: its required PyPI release
is source-only, and the initial Qwen3-TTS validation target does not need it.
Whisper-dependent Omni pipelines are outside this experimental bundle's support
scope. Other dependencies remain wheel-only; additional omissions require
review and a documented reason in `pins.json`.
`torch-einops-utils` is a pure-Python helper of `x-transformers`, not an AMD
GPU runtime package. The exact-name exception does not relax protection for
other `torch-*` packages. The existing AMD `opencv-python-headless` provider is
also protected: if a dependency (e.g. `cosmos-guardrail`) requests `opencv-python`,
resolve the identical version and retain that resolved wheel in the lock, but
never install it over the existing `cv2` files. Validate each active OpenCV
version requirement from installed metadata before accepting the corresponding
missing-GUI-distribution `pip check` diagnostic. The guardrail package itself
and all its other dependencies remain installed. Cosmos inference/guardrails
still need dedicated runtime validation; do not claim qualification from TTS.

The local PyTorch/ROCm build stamp is a prerequisite, not proof of ABI compatibility.

## Validate a built archive on Strix Halo

```sh
TAG=$(python3 scripts/build_bundle.py --print-tag)
HIP_VISIBLE_DEVICES=0 python3 scripts/validate_bundle.py "dist/$TAG"
```

The validation reassembles the split archive, verifies its SHA-256, extracts it
at a different path, checks actual HIP tensor execution on the requested device,
starts the Omni launcher, sends a Qwen3-TTS VoiceDesign HTTP request, and checks
that nonconstant PCM WAV data is returned. It uses the bundled single-machine
Qwen3-TTS configuration plus stage memory overrides; adjust `--deploy-config`
and `--stage-overrides` if the upstream layout requires it. Use `--revision`
with the immutable model commit for publication. `--trust-remote-code` is opt-in.
A separate `qualification-report.json` records the tested GPU, model and scope.
This is not upstream AMD qualification or proof that all Omni pipelines work.

## Releases

A local Strix Halo machine can build, qualify and publish without any AMD CI
access. Commit the reviewed wheel lock and push your reviewed packaging code
first; build from that clean commit and use an immutable model revision for
validation. Check the planned release before explicitly publishing:

```sh
python3 scripts/publish_release.py "dist/$TAG"
python3 scripts/publish_release.py "dist/$TAG" --publish
```

This requires the GitHub CLI authenticated with release permissions and the
same clean commit on remote main. The publisher creates a draft, uploads all
assets, and promotes it to a prerelease only after upload. A failed upload
leaves a draft for manual inspection. Never overwrite an existing tag.

Alternatively, the manually dispatched workflow on `main` builds and optionally publishes
an experimental prerelease. It needs a reviewed `locks/current.json`, an approved
trusted self-hosted runner labelled `vllm-omni` with gfx1151, sufficient disk, and
a pinned Qwen3-TTS model revision. Configure the runner through the organization
before dispatch. Normal PR checks are CPU-only and do not download models/bundles.
Publication defaults to off. A successful build without GPU inference is not
publishable by this workflow. Existing releases/tags are never overwritten.

Artifacts are `<tag>-x64.tar.gz` or `<tag>-x64.partNN-of-MM.tar.gz` plus
`<tag>-x64.partcount` (decimal count, one line), matching Lemonade's existing
split-archive convention. `manifest.json`, `wheel-lock.json`, `SHA256SUMS` and a
GPU qualification report are published alongside the parts. The manifest contains
both the original AMD hash and the complete generated archive hash. Split parts
are byte segments, not independent gzip archives. GitHub's release asset digests
can be consumed by Lemonade's ModelScope checksum automation once #2527 is updated
with this repository as the source for `vllm:omni-rocm`. This project does not
write to ModelScope or change Lemonade itself.

## Updating

Edit the exact AMD URL/stem/hash/commit prefix and compatible Omni wheel version,
source commit and SHA-256 in `pins.json`; increment `revision` when rebuilding a
pin with changes. Regenerate and review the dependency lock, run the build and
qualify the resulting archive. Never pin a mutable `latest` alias. The vLLM 0.34
transition requires a new compatible AMD base, not an Omni-only version bump.

## Licensing and attribution

Packaging code: MIT (see LICENSE). The archive includes the original AMD bundle
and upstream Python wheels, retaining their individual license and metadata
files. vLLM and vLLM-Omni are upstream Apache-2.0 projects; their artifacts and
third-party dependencies retain their respective licenses. Review redistribution
terms of the selected AMD bundle and resolved wheels before public release.
