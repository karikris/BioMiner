# BioMiner runtime data on D:

Task: move BioMiner runtime data from C: to D:, retaining source code and
installed executable environments on C:. Starting branch `main`, SHA
`857231f8f0b5088366307abf665c56e2091ffe6d`.

## Storage layout and plan

The physical data filesystem is an ext4 image at
`D:\ResearchData\BioMiner\biominer-data.ext4`, mounted in Ubuntu26 at
`/srv/biominer-data`. Its initial capacity is 512 GiB; the NTFS file is marked
sparse, so capacity is not the amount of data stored. The image must only be
accessed through its mounted filesystem while mounted, never copied live as
a consistent backup.

The code checkout remains `/home/toffe/github/karikris/BioMiner`. Existing
runtime directory paths will become local symlinks into the data filesystem:

| Repository path | Data filesystem path |
| --- | --- |
| `data` | `/srv/biominer-data/data` |
| `reports` | `/srv/biominer-data/reports` |
| `run` | `/srv/biominer-data/run` |
| `staging` | `/srv/biominer-data/staging` |
| `.native-runtime/uv-cache` | `/srv/biominer-data/.native-runtime/uv-cache` |
| `.native-runtime/build-materials` | `/srv/biominer-data/.native-runtime/build-materials` |
| Existing native build log, temporary, download and cache directories | Corresponding paths under `/srv/biominer-data/.native-runtime` |

Source files, installed libraries/interpreters, build executables, project
configuration, Git history and tracked test fixtures stay with code. This
does not relocate veritaxa/Flickr data, Docker or sibling project datasets.
The BioCLIP 2.5 model namespace and its lock directory were additionally
relocated from the shared Hugging Face cache into
`/srv/biominer-data/cache/huggingface/hub`, with compatibility symlinks at their
old locations. All model files passed SHA-256 comparison before source
removal; `migration/model-cache-transfer.json` records the transfer. Unrelated
BERT model namespaces and other shared user caches were left in place.

The operation copies all selected roots with `rsync -aHAXS --numeric-ids
--relative`, then compares SHA-256 for every regular file, file sizes,
permissions, owners, timestamps and symlink targets. A final dry-run checks
remaining metadata differences. Original roots remain in place until the
entire transfer is verified and the source inventory is unchanged.

Cutover renames originals into a temporary directory on the original
filesystem and creates the compatibility links. Validation must pass through
the original repository paths before those retained originals are deleted.
Stop on source changes, any open runtime file, checksum/metadata differences,
database integrity failures, or overlap with another session. No model,
provider-discovery or publication job is launched as part of migration.

## Persistence and failure behavior

`/etc/fstab` contains a D: DrvFs mount followed by the ext4 loop mount, with a
systemd dependency on `/mnt/d`. The previous fstab is preserved on D: as
`ResearchData/BioMiner/fstab.before-biominer-migration`.

The unmounted `/srv/biominer-data` directory is root-owned with mode `000`.
This prevents ordinary user jobs from silently creating replacement data on
C: if D: is unavailable. `scripts/with_data_storage.sh` additionally refuses
to run without the ext4 mount. The filesystem has passed an unmount/remount
using the fstab entry. A full WSL restart is intentionally not performed while
other sessions and services are active; cold-start behavior is not yet live
verified. Generic `findmnt --verify` emitted warnings about WSL's DrvFs source
and the regular image file, with zero parse errors or errors; actual mounts
and dependency inspection succeeded.

For future commands, run from the code checkout:

```bash
scripts/with_data_storage.sh COMMAND [ARGS...]
```

The wrapper places temporary files, XDG cache/state, uv/pip/Hugging Face/Torch
caches, CUDA cache, Matplotlib configuration and Python bytecode caches on D:.
It uses uv copy mode because the executable environment remains on C:. It
does not change Python environments or production S3/PostgreSQL defaults.
Existing repository-relative runtime paths continue to resolve through the
links even when the wrapper is not used; external tools' independent global
cache defaults require the wrapper.

## Scientific and active-work invariants

Existing source archives, manifests, row counts and fingerprints are copied
without semantic modification. The GBIF ground-zero intake remains the only
current production lineage. Moving historical files does not promote them to
current evidence. No immutable manifest is rewritten to change its original
source paths; the local compatibility links preserve those paths instead.

Root-level process inspection found no open files under the selected runtime
roots before copy. The running Flickr Python processes use BioMiner's installed
interpreter but write to veritaxa data; the interpreter and environment stay
on C:. Existing unrelated dirty code, tests and untracked scripts are preserved.
No branch switch, history rewrite, or merge into the dirty worktree is allowed.

## Evidence and completion

The transfer status, producer SHA, selected roots, timestamps and failure state
are recorded under `/srv/biominer-data/migration/status.json`. A per-file
SHA-256/metadata inventory, rsync logs and database-check receipts are runtime
artifacts on D: and are not committed to Git.

The ADHD skill preflight selects the direct operational workflow. Referenced
Superpowers skills are unavailable. GitHits researched loop mount and fstab
behavior in util-linux at `4eceaacc1c1dc4007acbd6fdd3bd789ccfd45a9b`, compared
with direct copying: [upstream loop setup](https://github.com/util-linux/util-linux/blob/4eceaacc1c1dc4007acbd6fdd3bd789ccfd45a9b/libmount/src/hook_loopdev.c)
and [fstab contract](https://github.com/util-linux/util-linux/blob/4eceaacc1c1dc4007acbd6fdd3bd789ccfd45a9b/sys-utils/fstab.5.adoc).
No upstream code was copied; GPL implementation licensing does not introduce
a dependency into BioMiner. The ext4 image was selected to preserve Linux
metadata and database filesystem semantics instead of directly placing mutable
databases on DrvFs. WSL startup configuration follows
[Microsoft's documentation](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).

An initial formatting attempt was stopped before any data copy because the
DrvFs-created file was fully allocated. Windows sparse-file marking and zero
range deallocation were applied, and formatting restarted with `nodiscard`.
The sparse image then mounted and remounted successfully. No source was
changed by that preparation failure.

Completion results will record verified counts, integrity and compatibility
checks, source cleanup, commit/push status and remaining limits below.

The three source SQLite databases passed `PRAGMA quick_check`. Opening the
WAL-mode database read-only updated its shared-memory sidecar. The initial
source snapshot therefore requires refreshing after the bulk copy, followed
by a stable checksum pass; that sidecar change is not hidden or accepted as
an immutable-source checksum match. No further source database opens are
performed before cutover. Subsequent read-only checks use immutable mode only
after confirming the copied WAL has zero bytes.

Focused storage tests ran with temporary files and pytest cache on D: using
the installed application environment:

```bash
scripts/with_data_storage.sh .native-runtime/application-p2a26-20261022-1/env/bin/python -m pytest -q -o cache_dir=/srv/biominer-data/cache/pytest tests/test_storage_backends.py tests/test_storage_config.py tests/test_storage_handoff.py
```

Result: **65 passed in 365.75 seconds**, during bulk copying. A pending ext4
journal commit caused I/O waits; the copy's own rsync processes were paused
for 45 seconds to drain writes and resumed automatically. Tests completed
during the pause. No new filesystem error was observed. This is functional
verification, not a storage-performance benchmark or production throughput
claim.
