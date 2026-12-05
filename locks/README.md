Run `python3 scripts/build_bundle.py --resolve-only` on Linux x86_64 to create
`current.json` from the exact AMD pin. Review every resolved wheel, source,
hash, Python compatibility exception and omitted dependency before committing.
The release workflow refuses to build without this reviewed lock. No lock is
provided until resolution has actually succeeded against the AMD interpreter.
