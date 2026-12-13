"""Catalog-only validation of a pinned, offline synthetic native schema."""
import json
from pathlib import Path
import sqlite3
import sys

import pytest

from biominer.flickr_fetch.metadata_poller import MetadataPollState
from scripts.flickr_local_restart import local_schema
from scripts.flickr_local_restart.local_schema import LocalEnrichmentState, validate_native_schema


@pytest.fixture(autouse=True)
def synthetic_source_contract(tmp_path, monkeypatch):
    # Bind synthetic test DBs to the interpreter's native module. The shipped
    # deployment contract retains its exact historical source fingerprint.
    import hashlib
    contract = json.loads(local_schema.CONTRACT_PATH.read_text())
    source = Path(local_schema.native_poller.__file__).read_bytes()
    contract['native_metadata_poller_sha256'] = hashlib.sha256(source).hexdigest()
    path = tmp_path / 'synthetic-source-contract.json'
    path.write_text(json.dumps(contract))
    monkeypatch.setattr(local_schema, 'CONTRACT_PATH', path)


@pytest.fixture
def existing(tmp_path):
    p = tmp_path / 'synthetic.sqlite'
    MetadataPollState(p)
    return p


def test_fresh_schema_returns_false_without_creating_database(tmp_path):
    p = tmp_path / 'not-created.sqlite'
    assert validate_native_schema(p) is False
    assert not p.exists()


def test_database_without_source_records_is_fresh(tmp_path):
    p = tmp_path / 'empty.sqlite'
    with sqlite3.connect(p) as db:
        db.execute('CREATE TABLE unrelated_local_table(value TEXT)')
    assert validate_native_schema(p) is False


def test_valid_schema_validation_never_reads_source_rows(existing, monkeypatch):
    connect = sqlite3.connect
    def catalog_only(*args, **kwargs):
        db = connect(*args, **kwargs)
        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == 'source_records':
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(authorize)
        return db
    monkeypatch.setattr(local_schema.sqlite3, 'connect', catalog_only)
    assert validate_native_schema(existing) is True


def test_missing_column_fails_closed(existing):
    with sqlite3.connect(existing) as db:
        db.execute('ALTER TABLE source_records DROP COLUMN raw_json')
    with pytest.raises(RuntimeError, match='source_records.raw_json'):
        validate_native_schema(existing)


def test_missing_explicit_index_fails_closed(existing):
    with sqlite3.connect(existing) as db:
        db.execute('DROP INDEX photo_keyword_evidence_photo_idx')
    with pytest.raises(RuntimeError, match='index mismatch'):
        validate_native_schema(existing)


def test_changed_explicit_index_columns_fail_closed(existing):
    with sqlite3.connect(existing) as db:
        db.execute('DROP INDEX photo_keyword_evidence_photo_idx')
        db.execute('CREATE INDEX photo_keyword_evidence_photo_idx ON photo_keyword_evidence(keyword_id)')
    with pytest.raises(RuntimeError, match='index mismatch'):
        validate_native_schema(existing)


def test_extra_local_schema_and_country_aware_query_identity_are_allowed(existing):
    with sqlite3.connect(existing) as db:
        db.execute('ALTER TABLE source_records ADD COLUMN local_value TEXT')
        db.execute('CREATE TABLE local_state(key TEXT PRIMARY KEY,value TEXT)')
        db.execute('DROP TABLE flickr_logical_queries')
        db.execute('''CREATE TABLE flickr_logical_queries(
          logical_query_id TEXT PRIMARY KEY,canonical_keyword_id TEXT,search_field TEXT,
          effective_trust_tier TEXT,status TEXT,last_completed_upload_date TEXT,created_at TEXT,updated_at TEXT)''')
    assert validate_native_schema(existing) is True


def test_contract_version_mismatch_fails_closed(existing, tmp_path, monkeypatch):
    contract = json.loads(local_schema.CONTRACT_PATH.read_text())
    contract['schema_version'] = 999
    p = tmp_path / 'bad-contract.json';p.write_text(json.dumps(contract))
    monkeypatch.setattr(local_schema, 'CONTRACT_PATH', p)
    with pytest.raises(RuntimeError, match='contract version'):
        validate_native_schema(existing)


def test_source_fingerprint_mismatch_fails_closed(existing, tmp_path, monkeypatch):
    contract = json.loads(local_schema.CONTRACT_PATH.read_text())
    contract['native_metadata_poller_sha256'] = 'changed'
    p = tmp_path / 'bad-contract.json';p.write_text(json.dumps(contract))
    monkeypatch.setattr(local_schema, 'CONTRACT_PATH', p)
    with pytest.raises(RuntimeError, match='source changed'):
        validate_native_schema(existing)


def test_enrichment_initializer_never_calls_native_backfill(existing, monkeypatch):
    def forbidden(_self):
        pytest.fail('Native poll schema initialization must not run')
    monkeypatch.setattr(MetadataPollState, '_init_db', forbidden)
    state = LocalEnrichmentState(existing)
    assert state.path == existing
    with sqlite3.connect(existing) as db:
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='flickr_enrichment_work_items'").fetchone()[0] == 1


def test_enrichment_rejects_uninitialized_native_schema(tmp_path):
    with pytest.raises(RuntimeError, match='must be initialized'):
        LocalEnrichmentState(tmp_path / 'not-created.sqlite')
