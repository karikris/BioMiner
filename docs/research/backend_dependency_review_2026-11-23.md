# Backend dependency review, 23 November 2026

The GitHub default branch was at `d7ab02ebf7f24bfcf404398edf55c2ad8b34419e`.
The isolated main checkout updates **AnyIO 4.15.1 → 4.16.0**. The supplied
`de614f5` patch was available as a file. This review reused its loopback
probe, regenerated the lock, and ran both revisions on Ubuntu 26.04.1 with
CPython 3.14.7.

## AnyIO verification

- The release changes asyncio UDP sends, TCP/cancellation and the handling of
  negative delays and NaN deadlines. The application HTTP call sites use HTTPX.
  HTTPX's async httpcore transport reaches AnyIO's TCP and timeout APIs. [AnyIO changelog](https://github.com/agronholm/anyio/releases/tag/4.16.0),
  [httpcore async backend](https://github.com/encode/httpcore/blob/98209758/httpcore/_backends/anyio.py#L98-L123).
- Both AnyIO versions are above the 4.14.2 security floor for CVE-2026-63374
  and CVE-2026-64847 (both affect releases below 4.14.2), and CVE-2026-63349
  (4.14.0). The upgrade addresses the release changes above. [IDNA advisory](https://github.com/advisories/GHSA-82r6-8w77-94w6),
  [process worker advisory](https://github.com/advisories/GHSA-5p39-cfhj-2xmp),
  [supplementary groups advisory](https://github.com/agronholm/anyio/security/advisories/GHSA-3w57-8xmc-8v26).
- `scripts/probe_anyio_http_compatibility.py` produced identical snapshots for
  omitted, null and present query inputs and a throttled request. All five
  request targets, statuses, bodies, Retry-After values and reopened SQLite
  records matched. Snapshot SHA-256
  `d260a7ac2fe14cbc7e4da716e2cfd646d57d80c910e660151a62ca0db30cc2ef`.
  The probe covers asyncio loopback HTTP and SQLite.
- `uv lock --check --offline` and `git diff --check` passed. The 97-record
  lock diff contains only the AnyIO distribution and project minimum.
  AnyIO's wheel and sdist hashes match PyPI. The wheel supports Python ≥3.10
  and is platform independent. [PyPI release metadata](https://pypi.org/pypi/anyio/4.16.0/json).
- The approved pytest-only executor ran
  `python -I -B -m pytest -q -p no:cacheprovider tests/test_native_runtime.py tests/test_assemble_native_profile.py`
  with plugin autoload disabled and distinct temporary roots.
  **294 passed on the baseline and 294 on the candidate.**
  The full application suite, live services, model runs and deployment remain unrun.

## Priority security findings

**Pydantic 2.14.1 → 2.14.4.** Two validation issues apply to the locked release.
The affected ranges are `>=2.13.0,<2.14.2` for JSON extra-key validation
and `>=2.0,<2.14.2` for aliased TypedDict and dataclass validation.
Both were fixed in 2.14.2. BioMiner's application source has no direct
Pydantic import. Exposure through optional workflows remains unverified.
The candidate moves the compiled core from 2.50.1 to 2.50.5 and changes
extra-key handling and strict complex validation. The published CPython
3.14 Linux wheels include SBOMs. Both list `url 2.5.8`, which is in
RUSTSEC-2026-0592's affected range (fixed in 2.5.9). Source search found no
direct `.origin()` call in the inspected Pydantic core. Transitive reachability
remains open. [Extra keys / CVE-2026-133429](https://github.com/pydantic/pydantic/security/advisories/GHSA-qpmf-fgh3-ff25),
[Aliases / CVE-2026-133424](https://github.com/pydantic/pydantic/security/advisories/GHSA-3r8g-cqwr-jr29),
[candidate release](https://github.com/pydantic/pydantic/releases/tag/v2.14.4),
[Rust URL advisory](https://rustsec.org/advisories/RUSTSEC-2026-0592.html).

**Polars 2.0.0 → 2.1.0.** The tagged Cargo locks move `webpki-root-certs`
and `webpki-roots` from 1.0.9 to fixed 1.0.10. Neither bundle is listed by
the inspected Linux x86-64 runtime wheels. Their SBOMs do show
`rustls-webpki 0.103.14 → 0.103.16`, which fixes CVE-2026-111943 in
certificate verification (0.103.x below 0.103.16 is affected), and
`rustls 0.23.45 → 0.23.46`, which fixes four upstream issues in the
baseline crate. Both wheel SBOMs still list `url 2.5.8`,
`quinn-proto 0.11.17` (fixed in 0.11.19 for the latest matched entries),
and `zstd 0.13.3` (fixed in 0.13.4 on that line), among other matches
requiring feature and call-path review. BioMiner's S3 backend passes
storage options to `scan_parquet`. Qualify TLS, spill and resource behavior
there. The release rejects eager mixed string/numeric arithmetic and
changes out-of-core prefetch and spill compression defaults.
[Polars release](https://github.com/pola-rs/polars/releases/tag/py-2.1.0),
[source locks](https://github.com/pola-rs/polars/compare/py-2.0.0...py-2.1.0),
[root bundle advisory](https://rustsec.org/advisories/RUSTSEC-2026-0383.html),
[certificate verification advisory](https://rustsec.org/advisories/RUSTSEC-2026-0382.html),
[Rustls advisories](https://github.com/rustls/rustls/security/advisories),
[QUIC advisory](https://rustsec.org/advisories/RUSTSEC-2026-0524.html),
[Zstandard advisory](https://rustsec.org/advisories/RUSTSEC-2026-0391.html).

Separate wheel-only probes produced identical snapshots for ten ordinary
Pydantic validation cases and the Polars-to-DuckDB fixture. They compared
omitted versus null values, aliases, extra fields, rejection locations and
types, Parquet schema, nulls and row order, numeric results, and rows and
schema after reopening DuckDB 1.5.6. Snapshot SHA-256
`01c9e03273451b115975470db6ee068bea2a3a9ebc779bf76e223ae3f445422f`.
The probes used public wheels, local synthetic inputs and no real model or
cloud services. They leave application and native integration unqualified.

**Next qualification step.** Assemble and freeze fresh profiles bound to
the current project's lock, application wheel and reviewed native artifacts.
The documented development builder rejected the retained October snapshot
during external verification, and its project and lock hashes differ from
this baseline. No approved application runtime was available to inventory
or test. Audit the remaining crate matches for applicability or rebuild
with fixed dependencies. Use `scripts/development_runtime.py` to build and
verify isolated baseline and candidate environments, then run the paired
storage, TLS and full application suites before updating the native pins.

## Remaining candidate decisions

| Locked → candidate | Verification still required |
| --- | --- |
| DuckDB 1.5.6 → 2.0.1 | Migrate existing Arrow reader call sites, verify connection ownership and persisted database compatibility. [Release](https://github.com/duckdb/duckdb-python/releases/tag/v2.0.1) |
| PyArrow 26.0.0 → 26.0.1 | Qualify reviewed provider wheels, transport, and encrypted Parquet metadata. [Changelog](https://github.com/apache/arrow/blob/80a37645930200ac20889b91173e6547c53c1d8a/CHANGELOG.md#L2-L33) |
| Psycopg and psycopg-c 3.3.6 → 3.3.9 | Build the C adapter against approved libpq and verify TLS, transactions and composite errors. [Changelog](https://github.com/psycopg/psycopg/blob/bb758380cef3b764b95b32e5843fd10749b8ed01/docs/news.rst#L13-L85) |
| h3 4.5.0 → 4.5.1 | Compare valid cells and invalid geometry handling. [Release](https://github.com/uber/h3-py/releases/tag/v4.5.1) |
| NumPy 2.5.4 → 2.5.5 | Verify native and ML consumers, including structured casts and persisted arrays. [Release](https://github.com/numpy/numpy/releases/tag/v2.5.5) |
| Transformers 5.23.0 → 5.24.0 | Check cache API and compare EmbeddingGemma 2 loading and fixed-fixture embeddings on qualified hardware. [Release](https://github.com/huggingface/transformers/releases/tag/v5.24.0) |
| pytest 9.1.1 → 9.2.0 | Run a separate test tooling migration for plugin and parametrization behavior. [Release](https://github.com/pytest-dev/pytest/releases/tag/9.2.0) |

GitHits reviewed 21 direct/build/extra packages, ten upgrade pairs in two
batches, release changelogs and all 96 exact third-party baseline records.
PyPI advisory lookups had incomplete GitHits coverage and missed the
maintainer's Pydantic findings. Independent OSV batch queries found no
Python entries in the combined 97-version lock inventory. The native OSV
audit covered 448 distinct Rust package/version pairs from the inspected
Pydantic and Polars wheels. Other bundled native dependencies remain
outside that wheel audit.
