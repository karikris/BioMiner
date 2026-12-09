"""Validate the pinned native schema without replaying historical backfills.

The contract is generated once from a disposable native database. Runtime
validation reads only SQLite's catalog/PRAGMAs and the small pinned source file.
An incompatible existing database requires an explicit, resumable migration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3

import biominer.flickr_fetch.metadata_poller as native_poller
from biominer.flickr_fetch.enrichment import FlickrEnrichmentState

CONTRACT_PATH = Path(__file__).with_name('native_schema_contract.json')


def _contract():
    contract = json.loads(CONTRACT_PATH.read_text())
    if contract.get('schema_version') != 1:
        raise RuntimeError('Unsupported native schema contract version')
    source_sha256 = hashlib.sha256(Path(native_poller.__file__).read_bytes()).hexdigest()
    if source_sha256 != contract.get('native_metadata_poller_sha256'):
        raise RuntimeError('Pinned native schema source changed; explicit migration required')
    return contract


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def validate_native_schema(path):
    """Return False only for a fresh DB lacking source_records; otherwise validate.

    Extra local tables, columns and indexes are permitted. Native explicit
    index definitions and expected columns/types must still match. Deliberately
    do not enforce the native logical-query uniqueness constraint: this local
    run's schema v2 includes country scope in logical query identity instead.
    """
    contract = _contract()
    path = Path(path)
    if not path.exists():
        return False
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    try:
        source = db.execute("SELECT type FROM sqlite_master WHERE name='source_records'").fetchone()
        if source is None:
            return False
        if source[0] != 'table':
            raise RuntimeError('Existing source_records is not a native table')
        for table, expected in contract['tables'].items():
            columns = {row[1]: row[2].upper() for row in db.execute(f'PRAGMA table_info({_identifier(table)})')}
            for name, kind in expected.items():
                if columns.get(name) != kind.upper():
                    raise RuntimeError(f'Existing native schema mismatch: {table}.{name}; explicit migration required')
        for index, expected in contract['indexes'].items():
            definition = db.execute("SELECT tbl_name FROM sqlite_master WHERE type='index' AND name=?", (index,)).fetchone()
            columns = [row[2] for row in db.execute(f'PRAGMA index_info({_identifier(index)})')]
            flags = next((row for row in db.execute(f'PRAGMA index_list({_identifier(expected["table"])})')
                          if row[1] == index), None)
            if (definition is None or definition[0] != expected['table']
                    or columns != expected['columns'] or flags is None
                    or flags[2] != 0 or flags[4] != 0):
                raise RuntimeError(f'Existing native index mismatch: {index}; explicit migration required')
        return True
    finally:
        db.close()


class LocalEnrichmentState(FlickrEnrichmentState):
    """Use an already initialized native schema without repeating its backfill."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not validate_native_schema(self.path):
            raise RuntimeError('Native poll schema must be initialized before enrichment')
        # The inherited enrichment-only initializer performs bounded DDL. It
        # does not construct MetadataPollState or inspect source-record rows.
        self._init_db()
