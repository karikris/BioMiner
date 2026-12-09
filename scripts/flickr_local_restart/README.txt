Local Flickr crawler startup recovery

This opt-in bundle versions the fix deployed to the isolated, schema-pinned
local Flickr adapter. It does not change production storage defaults, start a
crawler, modify an existing runtime pin, or include any run data or credentials.

The native schema contract intentionally targets metadata_poller.py from the
exact source commit and SHA256 in source-manifest.json. It is not a blanket
compatibility claim for the current main library. A different native source
must receive an explicit schema review and validated contract migration.

What changes
- Replace native initialization scans with catalog-only schema validation.
- Repair legacy URL and scope mappings in bounded, checkpointed transactions.
- Maintain exact status counters in the same transaction as source mutations.
- Reuse species-priority calculations when their input fingerprint is unchanged.
- Publish startup stages and distinguish historical counts from current metrics.
- Protect source evidence/job rows from maintenance writes; URL/scope repair is
  append-only. Retain singleton locking, claims, retries and rate reservations.

Integration with the matching local adapter
1. Stop its service and preserve code, configuration and checkpoint evidence.
2. Verify the adapter base hashes in source-manifest.json. Apply no patch to a
   different adapter by guesswork. Keep source data, manifests and rate ledgers.
3. Copy startup_recovery.py, runtime_summary.py, local_schema.py and
   native_schema_contract.json beside the adapter's crawl.py and scoped_queue.py.
4. From the adapter root, check then apply adapter-integration.patch with
   git apply --check followed by git apply. The patch records only code changes.
5. Resume under the original singleton lock. The first run performs a one-time
   mapping audit and counter bootstrap; later restarts skip completed stages.
6. Verify advancing requests, scope/queue summaries and published-part hashes.

Migrations require the singleton coordinator. Markers and derived writes commit
atomically; interruption rolls back only the active batch/table bootstrap.
Missing triggers, incompatible schema/source fingerprints and negative counters
fail closed. Do not mark an unfinished migration complete manually.

Rollback: stop the service and restore the preserved adapter code/configuration.
Keep original data and additive derived tables. No source rows are deleted by
maintenance. Published outputs remain immutable and independently verifiable.

Validation
The deployed adapter suite passed 238 offline tests. A controlled normal restart
reached dispatch readiness in 1.954 seconds, after the one-time legacy audit;
the previous worker was still initializing after more than 21 minutes. These
are host-specific observations, not a timing guarantee. All 1,424 original
published parts were fully rehashed without mismatch. The 318GB database did
not receive a whole-file checksum or full integrity scan.

Repository tests cover the portable helpers using synthetic SQLite state:
  python -m pytest -q tests/test_flickr_local_startup.py \
    tests/test_flickr_local_summary.py tests/test_flickr_local_schema.py
The schema tests bind disposable fixtures to the test interpreter's native
source. The shipped deployment contract retains its historical fingerprint.
Two adapter-specific integration cases remain in the private adapter suite;
no private fixture paths or actual source records are required by these tests.
