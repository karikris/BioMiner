# Pydantic and Polars native qualification, 26 November 2026

## Phase 1 · Dependency and source review

The isolated checkout starts at `6fba82ae9953ff455a9906b46e6f62c6902f2c04`.
Verified the eight publisher wheels for the locked and proposed Pydantic,
Pydantic core, Polars and Polars runtime releases. Queried 472 distinct
Python and Rust package/version pairs from those wheels. The wheel audit
SHA-256 is `c16e8288e7efaa43d554d9e5b0cef09df0e2dec9d108baeb805ff17e3f8ff54d`.
GitHits upgrade reviews and the publisher release histories supply
compatibility evidence. The Python advisory query missed the two
maintainer-confirmed Pydantic issues.

- **Pydantic 2.14.1 → 2.14.4.** The baseline falls within the affected
  ranges for CVE-2026-133429 (2.13.0 to below 2.14.2) and CVE-2026-133424
  (2.0 to below 2.14.2). Both are fixed by 2.14.2. The candidate changes
  core to 2.50.5. Its exact CPython 3.14 Linux wheel SBOM shows a single
  direct parent of `url` 2.5.8, Pydantic core. At source commit
  `1642a816171707dd8c58da6fff8061a59348402c`, its Rust URL validators
  delegate to parsing, and the exposed URL types use component getters,
  formatting, and construction. They have no call to either affected
  origin entry point. The exact `url` 2.5.8 source confirms that parsing
  does not enter either function. The finding is inapplicable to this
  core wheel's reviewed interfaces. Use the publisher wheel with SHA-256
  `88b543705849d0c59343f97c38296dbf59eb7b3c9565bd4fe1ed638ba38da5ed`.
  [Pydantic security release](https://github.com/pydantic/pydantic/releases/tag/v2.14.2),
  [core validator](https://github.com/pydantic/pydantic/blob/1642a816/pydantic-core/src/validators/url.rs#L673),
  [core URL interface](https://github.com/pydantic/pydantic/blob/1642a816/pydantic-core/src/url.rs),
  [Rust URL advisory](https://rustsec.org/advisories/RUSTSEC-2026-0592.html).
- **Polars 2.0.0 → 2.2.0.** The candidate wheel lists `rustls` 0.23.46
  and `rustls-webpki` 0.103.16. The certificate fix applies to the
  selected validator. The embedded SBOM lists the platform verifier and
  omits the root bundle crates seen in the full source lock. The new wheel
  also clears the prior `ctutils`, `tokio`, `url`, and Zstandard matches.
  [Polars release](https://github.com/pola-rs/polars/releases/tag/py-2.2.0),
  [certificate advisory](https://rustsec.org/advisories/RUSTSEC-2026-0382.html).
- **Polars rebuild input.** The publisher wheel contains `quinn` through
  `reqwest`, which BioMiner reaches through Polars's cloud scan. Reqwest
  dispatches HTTP/3 explicitly, but the compiled TLS client can construct
  the QUIC connector during client initialization. The source review
  could not rule out all QUIC findings in this wheel. Use the exact
  `py-2.2.0` commit `08b2814ce6386c0efe0fea512912353f42a8b7b6`,
  upstream `nightly-2026-09-01`, and the upstream wheel feature set.
  Try narrowly moving `quinn-proto` to 0.11.19, `quinn-udp` to 0.5.16
  and `rustix` to 1.1.6, retaining all other applicable versions.
  Recheck the resolved graph, wheel SBOM and exact build inputs before
  qualification. The remaining bincode, chrono, chrono-tz and humantime
  matches are maintenance notices. [Reqwest source](https://github.com/seanmonstar/reqwest/blob/11489b34/src/async_impl/client.rs),
  [QUIC advisory](https://rustsec.org/advisories/RUSTSEC-2026-0524.html),
  [QUIC UDP advisory](https://rustsec.org/advisories/RUSTSEC-2026-0538.html),
  [rustix advisory](https://rustsec.org/advisories/RUSTSEC-2026-0486.html).

## Phase 2 · Artifact preparation and native gate

Verified the retained Astral interpreter against the official archive
(3,518 matched files), CPython 3.14.7, OpenSSL 3.5.9, and the reviewed
Ubuntu OpenSSL and libpq package origins and floors. Built fresh BioMiner
application wheels for the baseline and Pydantic project configurations.
The Pydantic and publisher Polars candidate locks both pass
`uv lock --check --offline`. Each changes two distribution records,
with the corresponding project minimum and no other changes.

Both native profile assemblies stopped before producing a profile.
The first attempt referenced a stale mutable lock path in the Psycopg
receipt. The retry used the already-preserved build receipt and advanced
to the Arrow 26 cohort check, which returned
`Arrow 26 cohort reviewed source transformations are pending`.
The retained raw build receipt and source attestation were available.
The policy still has closed cohort transformation, build-receipt, and
attestation pins. This run leaves those gates in force. Fresh frozen
profiles, development environments, and installed generations therefore
remain unavailable. [Admission check](../../scripts/native_runtime.py).

The pure pytest executor passed **324 policy controls** in
`tests/test_native_runtime.py`, `tests/test_assemble_native_profile.py`
and `tests/test_development_runtime.py`. An initial run with a scratch
directory outside the accepted roots produced 20 path-related failures.
The rerun under a fresh `/tmp` directory passed the same selection.

Built the Linux x86-64 Polars runtime wheel
`2.2.0+biominer.ad24a38befba` from the pinned upstream source using
Rust `nightly-2026-09-01`, maturin 1.15.0, the release profile and
release CPU flags. Its SHA-256 is
`e78e7ecf69ba1d1fdeb5c670be79fa1356072f41a3dff7c3ed3d65c597273661`.
Every wheel RECORD hash and size passed. The embedded SBOM and Cargo lock
list `quinn-proto` 0.11.19 and `quinn-udp` 0.5.16. The 451-entry OSV
recheck returned no matches for those versions. The Linux Cargo tree and
actual compile log omit the QUIC crates, so this wheel provides no
HTTP/3 compatibility evidence. Its SBOM covers extra target-specific
components beyond the Linux build. The local wheel is reserved for
fixture evaluation pending native-profile qualification.

The upstream 35-day publication-age rule rejected the `rustix` 1.1.6
update. The retained 1.1.4 entry covers four exact callers in the rebuilt
wheel's graph. Reviewed source at those crate versions uses terminal,
file-lock, hostname, and descriptor/socket operations. None calls the
extended-attribute functions affected by RUSTSEC-2026-0486. The separate
maintenance notices remain tracked. [Rustix advisory](https://rustsec.org/advisories/RUSTSEC-2026-0486.html).

Installed the exact baseline, Pydantic candidate, and rebuilt Polars
candidate in three new dependency-only environments. All three
`uv pip check` runs passed. These environments use public PyArrow and
DuckDB wheels and contain no BioMiner application wheel. They support
the bounded synthetic comparisons in Phase 3.

## Phase 3 · Paired results and upgrade decision

Ran the baseline first, then each candidate independently. **18 fixture
commands passed and all 12 comparison checks passed.** The run retained
each output, exit status, fixture and comparison digest. The result
manifest SHA-256 is
`d735ad35b4b0f725105501b90784c03aefe8f0d30d309c97f8fe23f8532111b1`.

- Fourteen ordinary Pydantic Python and JSON cases matched. They cover
  field omission, explicit null, alias and extra fields, missing values,
  and valid and invalid URL inputs. Round-trip and cross-read checks
  matched Parquet schema, nulls, row order, row groups, batch boundaries,
  numeric results, and DuckDB schema and rows after reopening each file.
- The Polars and Arrow S3 clients read the same synthetic Parquet object
  over loopback HTTPS. Each accepted the trusted issuer and rejected
  untrusted issuer and wrong-host cases. The separate Arrow and system
  libpq TLS checks matched in all three fixture environments.
- The 200,000-row streaming sort spilled and returned the same ordered
  result in both Polars versions. At a 1 MB disk limit both rejected the
  operation. Polars 2.0.0 surfaced `RuntimeError` and emitted a panic
  diagnostic. Polars 2.2.0 surfaced `ComputeError` through its upstream
  abort mapping. Sampled spill-file visibility differed in that run.
  Both fixture scratch directories were cleaned. BioMiner's supervisor
  uses the worker return code for its status. Its installed supervisor
  path remains untested in this run. [Upstream abort mapping](https://github.com/pola-rs/polars/blob/08b2814c/crates/polars-python/src/utils.rs#L137-L156).
- Mixed integer/float arithmetic matched. Eager string-plus-integer
  arithmetic returned a string in 2.0.0 and raised
  `InvalidOperationError` in 2.2.0. This is a documented upstream change.
  [Polars 2.1.0 breaking changes](https://github.com/pola-rs/polars/releases/tag/py-2.1.0).

**Both upgrades remain deferred.** The Arrow 26 cohort policy blocked
fresh profile assembly and the full BioMiner application suite, installed
CLI smoke tests, and combined native candidate remain unrun. The fixture
environments establish dependency behavior only. The next step is to
review the exact Arrow 26 cohort transformations, build receipt, and
source attestation under the native policy, then assemble and freeze
fresh profiles and run the remaining application gates. Qualification
must also review the local Polars artifact's target-specific graph before
adding a native wheel override.
