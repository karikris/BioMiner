# C: to D: storage inventory

Task: migration step 1, extended by explicit requests to remove Ubuntu24 and
move research backups to D:. Collected 2026-12-13. Starting branch `main`,
SHA `d7ab02ebf7f24bfcf404398edf55c2ad8b34419e`.

Scope: BioMiner, related research projects, WSL and Docker storage. This is
storage evidence only; historical datasets and running services are not
endorsed as current BioMiner production lineage.

## Drives and virtual disks

Windows `Get-Volume` reports both drives healthy and formatted NTFS.

| Volume | Capacity, bytes | Free, bytes |
| --- | ---: | ---: |
| C: | 2,047,208,321,024 | 141,923,672,064 |
| D: | 8,001,545,039,872 | 8,001,192,022,016 |

D: initially had approximately 7.28 TiB free and was not mounted at `/mnt/d`.
It is now mounted there through an approved WSL root operation. Backup writes
have succeeded. Persistence of this mount after WSL restart is not configured
or verified in this step.

| WSL registration | Verified OS | Disk file | File length, bytes |
| --- | --- | --- | ---: |
| Ubuntu | Ubuntu 26.04.1 LTS; keep | `C:\Users\toffe\AppData\Local\wsl\{fae648a1-943d-441e-b5cd-0f903f984167}\ext4.vhdx` | 801,278,787,584 |
| Ubuntu24 | Ubuntu 24.04.4 LTS; subsequently removed | `C:\Users\toffe\WSL\Ubuntu24\ext4.vhdx` | 444,533,309,440 before removal |

Ubuntu was running and Ubuntu24 stopped at initial inspection. Ubuntu24 was
started for read-only inventory. Disk lengths are Windows file lengths,
not verified NTFS allocated bytes or a promise of recoverable space.
Current Ubuntu root filesystem usage was 741,334,650,880 bytes. Ubuntu24 root
usage was 443,131,715,584 bytes. Do not add guest usage to VHDX file lengths.

## Research storage

Sizes below are allocated bytes reported by separate `du -B1 -d 1` calls,
deduplicating hard links within each root and not following directory
symlinks. Independent roots can share inodes; parent and child rows overlap.
These are live observations, not a consistent frozen snapshot or a sum of
space recoverable from C:.

Paths beginning `~/` refer to `/home/toffe/` in Ubuntu 26.

| Root | Allocated bytes | Treatment |
| --- | ---: | --- |
| `~/github/karikris/BioMiner/data` | 85,568,618,496 | Move; preserve all lineage and maturity boundaries |
| `~/github/karikris/BioMiner/reports` | 150,245,376 | Generated reports move; tracked documentation stays with code |
| `~/github/karikris/veritaxa` | 349,628,764,160 | Mixed directory; retain code and installed executables on C: |
| `~/github/karikris/veritaxa/data` | 348,280,836,096 | Move after coordinating active writer |
| `/mnt/c/WSL-Shared/Projects/BioCLIPMiner` | 16,861,814,784 | Mixed directory; move models and download cache |
| `/mnt/c/WSL-Shared/Projects/PhytoMiner` | 334,905,344 | Mostly executable environment; retain on C: |
| `/mnt/c/WSL-Shared/Projects/butterfly-dashboard` | 462,950,400 | Mostly executable environment; retain on C: |
| `~/.cache` | 33,053,175,808 | Mixed caches, including installed browser executables; split by purpose |
| `~/wimp-data` | 92,016,123,904 | Mixed data/runtime; move data, retain executable runtime on C: |
| `~/.local/share` | 7,504,850,944 | Mostly installed Python runtimes; retain executable components on C: |
| `~/venvs` | 1,096,015,872 | Executable environments; retain on C: |
| `~/Downloads` | 4,096 | Empty directory at inspection |
| `~/veritaxa-private/exports` | 2,495,205,376 | Private research exports; move with access controls |
| `~/github/karikris/ButterflyLens/data` | 230,866,944 | Move; preserve evidence boundaries |
| `~/github/karikris/ButterflyLens/cache` | 1,199,263,744 | Move after checking active use |
| `~/github/karikris/taxalens/demo` | 22,315,008 | Review tracked fixtures versus generated demo data |

BioMiner data contains approximately 40.24 GB reference, 44.89 GB derived,
0.379 GB state, and 0.041 GB transfer storage. These folder names do not
establish current scientific validity. The ground-zero archive and its
three-member Parquet representation remain governed by
`docs/PIPELINE_GROUND_ZERO.md` and their existing manifest.

BioCLIPMiner contains approximately 7.35 GiB models, 3.67 GiB `.hf-cache`,
and 4.68 GiB executable `.venv`. Shared cache highlights: 17.06 GiB uv,
3.93 GiB Hugging Face, 3.86 GiB intermine candidate, and 3.74 GiB Playwright.
Playwright browser binaries and executable uv environments need explicit
classification rather than a blanket cache move.

WIMP storage includes 47.10 GiB maintenance, 24.72 GiB recovery, 9.97 GiB
science, and 1.77 GiB previews. Recovery copies are not deletion candidates
without checking their purpose and independent durability.

Aliases `~/BioMiner`, `~/PhytoMiner`, `~/BioCLIPMiner`, `~/AIBioBench`,
`~/alascraper`, `~/intermine314`, and `~/butterfly-dashboard` resolve to the
actual repositories or shared projects. Do not copy aliases as extra datasets.

## Docker and active writers

The active Docker Engine reports `/var/lib/docker` as its root, inside
Ubuntu's C:-backed filesystem. No Docker Desktop directory was found at
`C:\Users\toffe\AppData\Local\Docker`; no Docker Desktop registration
appeared in the WSL list. Treat this as a native Engine migration unless
later inspection establishes another installation.

Docker reports 35 images totaling 12.05 GB, two stopped containers totaling
152.9 MB, and one local volume totaling 205.1 MB. Both inspected containers
have empty mount lists. Docker's image reclaimable field was negative and
is invalid for planning. Direct filesystem sizing of `/var/lib/docker`
was denied, so a precise allocated-size figure remains unavailable.

Active user services at inspection:

- `biominer-flickr-australia-20261114.service`: Python processes 465 and 562,
  working directory `~/github/karikris/veritaxa/data/flickr_australia_2026-11-14`.
- `wimp-dev8022-db.service`: MariaDB under `~/wimp-data/previews/dev8022/db`.
- `wimp-dev8022-web.service`: preview service in the same tree.

Multiple Codex sessions were active. No service was stopped and no new
pipeline job was launched. Before final synchronization, coordinate ownership,
checkpoint and pause writers, and verify database-consistent backups.

## Path references to update in later steps

- `src/biominer/config/__init__.py`: local storage defaults to relative `.`;
  SQLite defaults to `data/state/biominer.sqlite`, with
  `BIOMINER_WORKSTORE_SQLITE_PATH` available. Production remains S3/PostgreSQL.
- `scripts/enrich_butterfly_image_species.py`: repository-relative DuckDB
  database and manifest defaults under `data/derived/gbif_media_database/v3`.
- `scripts/build_gbif_occurrences_parquet.py`: relative archive, output and
  manifest paths under `data/reference`.
- GBIF join, filtering, profiling and report scripts configure DuckDB spill
  paths through their temporary/output arguments.
- Native runtime/build scripts configure `UV_CACHE_DIR`, `TMPDIR`, and
  build/cache locations. Runtime directories mix executables with build data.
- `~/.config/systemd/user/biominer-flickr-australia-20261114.service` pins
  working directory, Python import paths, spill directory and executable paths.
- WIMP user services pin database, socket, PID, preview and runtime paths.
- Windows `.wslconfig` sets a 16 GB swap but no explicit swap-file path;
  actual swap location and relocation remain to be verified.

These are observed references, not an exhaustive proof that no other path
exists. Credentials and environment values were not copied into this report.

## Ubuntu24 removal verification

User requested retaining Ubuntu 26 and removing Ubuntu24. The old home contained
74,359,033,856 allocated bytes. `/usr/share/ollama/.ollama` contained
344,714,493,952 bytes; no corresponding `/usr/share/ollama` existed in Ubuntu26.
These models were not copied, and download reproducibility was not established
before the user explicitly authorized discarding the old installation.

Git inspection found modified tracked files in PhytoMiner and intermine314,
and untracked query-engineering files in AIBioBench. Old BioMiner did not return
a Git HEAD. These findings were disclosed; the user explicitly instructed
discarding the old installation and its uncommitted changes. An in-progress
file comparison was abandoned rather than claimed complete. No claim is made
that every old file had a matching copy. The old model store and remaining
home contents were deliberately discarded under that instruction.

The existing `C:\WSL-Shared\ConfigBackups` tree was copied to
`D:\ResearchData\Backups\Windows\WSL-Shared\ConfigBackups`; all five files
passed SHA-256 comparison and file-count verification before the source was
removed. This is selected configuration only, not a full Ubuntu24 backup.

`wsl.exe --terminate Ubuntu24` and `wsl.exe --unregister Ubuntu24` both
succeeded. Subsequent WSL listing contained only running `Ubuntu`, and the old
VHDX no longer existed. C: free space immediately afterward was
585,167,536,128 bytes, an increase of 443,243,864,064 bytes over the initial
Windows reading. Live activity causes subsequent free-space variation.
Post-removal checks confirmed all three listed research user services remained
active and Docker still reported `/var/lib/docker`; Ubuntu26 was not shut down.

Research backup/recovery directory discovery covered the Ubuntu26
`~/github/karikris`, `~/wimp-data`, `~/.config`, and C: shared-project trees,
without following aliases or descending installed environments/caches.
Four identified roots were relocated as metadata-preserving POSIX tar
archives under `D:\ResearchData\Backups\Linux\Ubuntu26`:

- `~/github/karikris/wimp/.local/legend-deployment-backup`.
- `~/github/karikris/wimp/.local/release-label-deployment-backup`.
- `~/github/karikris/wimp/.local/bezrutczyk-reanalysis-20261123/development-source-backup`.
- `~/wimp-data/recovery`.

A broader name search also identified `wimp/.local/launch-backups`,
`webpupu/.local/hostpapa-backups`, `webpupu/.local/deployment-backups`, four
compressed database backups in `wimp-data/maintenance/release-07-hxrm3N`,
and Git bundles in `wimp-data/cleanup/2026-12-05/unpublished` and
`wimp-data/maintenance/verify-phases-NvzAdTtE`. All nine additional items
were archived, compared and removed from their original locations; see
`migration-extra-receipt-2026-12-13.json` in
the same D: destination. Do not interpret filename-based discovery as an
exhaustive whole-computer backup inventory outside the selected research roots.

Archives retain Linux permissions, links, ACLs and extended attributes.
Each archive must pass `tar --compare`, then receive a SHA-256 receipt before
source deletion. The destination's `migration-receipt-2026-12-13.json` records
completed entries. Archived backups require extraction before use; scripts
that previously wrote to these source paths need destination changes in a
later configuration step. Existing WSL configuration backup transfer initially
failed because PowerShell `Get-FileHash` was unavailable; .NET SHA-256 was used
successfully, with originals retained until verification passed.

Final verification: all 13 Linux backup archives passed comparison, both
receipts recorded completion, all listed source locations were absent, and
all destination archive lengths matched their receipts. The five Windows
configuration files were present on D: and their old C: directory absent.
The main recovery archive is 30,815,150,080 bytes, SHA-256
`fe8c24cacca19772b3a91b8757b9b96a642484c752fe4f2034f969321bce8dcf`.

WIMP recovery measured independently at 32,844,591,104 allocated bytes.
Earlier 26.54 GB attribution within a combined tree scan excluded hard links
already encountered elsewhere; this discrepancy does not establish growth.
No writable descriptor into the selected backup roots was observed in the
accessible host process set before copying. Some root-owned processes were
inaccessible; final archive comparison is the transfer-integrity gate.

Deleting verified backups from Ubuntu26 frees guest filesystem space. Its
VHDX has not been compacted, so that removal is not claimed as additional
physical C: space reclamation. The measured C: gain above is from Ubuntu24
removal. General data relocation and persistent destination configuration
remain later migration steps.

## Verification, limitations and next boundary

Evidence: Windows `Get-Volume`; WSL registration registry values, disk file
lengths, distribution list and `/etc/os-release`; filesystem `df`/`du`;
Docker info/usage/container mounts; host processes and user service status;
focused source and service-file path searches. Sandbox Windows interop and
host process visibility failed; approved read-only host queries supplied the
missing observations.

The ADHD skill's preflight selects a direct inventory workflow for this
closed task. Referenced Superpowers skills are unavailable in this session.
GitHits WSL relocation research reviewed upstream implementation/tests at
`65719878ad3c08b27b428e23d6f2500813eca96d`; no external code was copied.
[Upstream WSL relocation tests](https://github.com/microsoft/wsl/blob/65719878ad3c08b27b428e23d6f2500813eca96d/test/windows/wsl/UnitTests.cpp).
Direct distribution relocation would also move executables, so a separate
D:-backed data filesystem better matches the requested split. Export/import
and whole-distribution relocation remain recovery alternatives, not actions
performed in this step.

Broad recursive Windows user-directory `du` returned an impossible figure
and is excluded. Combined multi-root `du` also omitted already-counted hard
links; the research table uses independent calls instead. Selected native
runtime directories were permission denied, so runtime totals are partial.
No full production-source checksum verification, database integrity scan or
production-data migration has occurred. Only the explicitly authorized old
distribution removal and backup transfers change storage in this task.

Unrelated dirty files are preserved. The instruction to commit all dirty work
conflicts with the active-work ownership safeguard; only this inventory may
be staged. No scientific schemas, fingerprints or manifests have changed.
Validation for this documentation task is evidence reconciliation and
`git diff --check`; application tests are not applicable.
