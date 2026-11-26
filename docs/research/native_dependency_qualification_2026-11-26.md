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
