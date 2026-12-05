# vLLM-Omni for Lemonade

Portable ROCm bundles based on AMD's device-all vLLM archive, with vLLM-Omni
and its dependencies added. No rebuild of vLLM, PyTorch, Triton or ROCm.

Experimental: Qwen3-TTS tested on Strix Halo (gfx1151), not AMD-qualified.
Python 3.14 support is experimental; `openai-whisper` is currently excluded.
See [pins.json](pins.json) for versions and packaging exceptions.

## Build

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
