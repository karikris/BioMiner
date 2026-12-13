"""Counter equivalence and atomic recovery using synthetic SQLite state."""
from pathlib import Path
import sqlite3
import sys

import pytest

from scripts.flickr_local_restart.runtime_summary import ensure_summary, read_summary


@pytest.fixture
def db(tmp_path):
    conn = sqlite3.connect(tmp_path / 'synthetic.sqlite', isolation_level=None)
    conn.executescript('''
      CREATE TABLE discovery_photos(photo_id TEXT PRIMARY KEY, raw_json TEXT);
      CREATE TABLE discovery_observations(photo_id TEXT,work_item_id TEXT, PRIMARY KEY(photo_id,work_item_id));
      CREATE TABLE au_admission(photo_id TEXT PRIMARY KEY,status TEXT);
      CREATE TABLE nongeo_admission(photo_id TEXT PRIMARY KEY,status TEXT);
      CREATE TABLE global_geo_admission(photo_id TEXT PRIMARY KEY,status TEXT);
      CREATE TABLE flickr_enrichment_work_items(photo_id TEXT,endpoint TEXT,status TEXT,PRIMARY KEY(photo_id,endpoint));
      CREATE TABLE coverage_gaps(identity TEXT PRIMARY KEY,reason TEXT NOT NULL);
      CREATE TABLE flickr_work_items(work_item_id TEXT PRIMARY KEY,status TEXT,page INTEGER,split_depth INTEGER,logical_query_id TEXT,lane TEXT);
      CREATE TABLE query_scopes(logical_query_id TEXT PRIMARY KEY,scope TEXT NOT NULL);
      INSERT INTO discovery_photos VALUES('one','never read this JSON'),('two','also not needed');
      INSERT INTO discovery_observations VALUES('one','job-one'),('one','job-two');
      INSERT INTO au_admission VALUES('one','accepted');
      INSERT INTO nongeo_admission VALUES('two','pending');
      INSERT INTO global_geo_admission VALUES('two','rejected');
      INSERT INTO coverage_gaps VALUES('gap-one','missing');
      INSERT INTO flickr_enrichment_work_items VALUES('one','flickr.photos.getInfo','pending');
      INSERT INTO query_scopes VALUES('global','global_geotagged');
      INSERT INTO flickr_work_items VALUES('one','pending',1,0,'global','bbox_page'),
        ('two','completed',2,0,'local','normal_page'),('three','completed',1,0,'local','normal_page');
    ''')
    yield conn
    conn.close()


def original(db):
    result = {}
    for key, table in [('work','flickr_work_items'),('admissions','au_admission'),
                       ('nong_admissions','nongeo_admission'),('global_admissions','global_geo_admission')]:
        result[key] = dict(db.execute(f'SELECT status,count(*) FROM {table} GROUP BY status'))
    result['meta'] = {e: dict(db.execute('SELECT status,count(*) FROM flickr_enrichment_work_items WHERE endpoint=? GROUP BY status',(e,)))
        for e in ('flickr.photos.getInfo','flickr.photos.geo.getLocation','flickr.photos.comments.getList','flickr.photos.getSizes')}
    result['discovered'] = db.execute('SELECT count(*) FROM discovery_photos').fetchone()[0]
    result['observations'] = db.execute('SELECT count(*) FROM discovery_observations').fetchone()[0]
    result['gaps'] = dict(db.execute('SELECT reason,count(*) FROM coverage_gaps GROUP BY reason'))
    result['initial'] = db.execute("SELECT count(*) FROM flickr_work_items WHERE status='completed' AND page=1 AND split_depth=0").fetchone()[0]
    result['initial_total'] = db.execute('SELECT count(*) FROM flickr_work_items WHERE page=1 AND split_depth=0').fetchone()[0]
    scope = "COALESCE((SELECT scope FROM query_scopes q WHERE q.logical_query_id=w.logical_query_id),CASE WHEN lane='normal_page' THEN 'non_geotagged' ELSE 'geotagged' END)"
    result['scoped_search'] = {s: {label: dict(db.execute(f'SELECT status,count(*) FROM flickr_work_items w WHERE {scope}=?{extra} GROUP BY status',(s,)))
        for label, extra in [('all_work',''),('initial',' AND page=1 AND split_depth=0')]}
        for s in ('geotagged','non_geotagged','global_geotagged')}
    return result


def test_bootstrap_matches_original_sql_and_restart_does_not_read_sources(db):
    expected = original(db)
    ensure_summary(db)
    assert read_summary(db) == expected
    queried = []
    db.set_trace_callback(queried.append)
    ensure_summary(db)
    assert not any('FROM discovery_photos' in statement or 'FROM flickr_work_items' in statement for statement in queried)
    assert read_summary(db) == expected


@pytest.mark.parametrize('statement',[
    "INSERT INTO discovery_photos VALUES('three','ignored json')",
    "DELETE FROM discovery_photos WHERE photo_id='one'",
    "INSERT OR IGNORE INTO discovery_photos VALUES('one','duplicate')",
    "INSERT INTO discovery_observations VALUES('two','job-three')",
    "DELETE FROM discovery_observations WHERE photo_id='one'",
    "UPDATE au_admission SET status='rejected'",
    "INSERT INTO nongeo_admission VALUES('three','accepted')",
    "DELETE FROM global_geo_admission",
    "UPDATE flickr_enrichment_work_items SET status='completed'",
    "UPDATE flickr_enrichment_work_items SET endpoint='flickr.photos.getSizes'",
    "UPDATE flickr_work_items SET status='claimed' WHERE work_item_id='one'",
    "UPDATE flickr_work_items SET page=1,split_depth=0 WHERE work_item_id='two'",
    "UPDATE flickr_work_items SET logical_query_id='global' WHERE work_item_id='three'",
    "UPDATE flickr_work_items SET lane='bbox_page' WHERE work_item_id='three'",
    "DELETE FROM flickr_work_items WHERE work_item_id='one'",
    "INSERT INTO flickr_work_items VALUES('four','pending',1,NULL,'unmapped','bbox_page')",
    "INSERT INTO query_scopes VALUES('local','geotagged')",
    "UPDATE query_scopes SET scope='non_geotagged' WHERE logical_query_id='global'",
    "UPDATE query_scopes SET logical_query_id='local',scope='geotagged' WHERE logical_query_id='global'",
    "DELETE FROM query_scopes WHERE logical_query_id='global'",
    "INSERT OR IGNORE INTO query_scopes VALUES('global','non_geotagged')",
    "INSERT OR REPLACE INTO coverage_gaps VALUES('gap-one','different')",
    "INSERT OR IGNORE INTO coverage_gaps VALUES('gap-one','different')",
    "UPDATE coverage_gaps SET identity='other',reason='changed'",
    "DELETE FROM coverage_gaps",
])
def test_mutation_counters_match_original_sql(db, statement):
    ensure_summary(db)
    db.execute(statement)
    assert read_summary(db) == original(db)


def test_failed_source_transaction_rolls_back_counters_too(db):
    ensure_summary(db)
    expected = read_summary(db)
    db.execute('BEGIN IMMEDIATE')
    db.execute("UPDATE flickr_work_items SET status='failed'")
    db.execute("INSERT INTO discovery_photos VALUES('uncommitted','json')")
    db.rollback()
    assert read_summary(db) == expected


def test_interrupted_bootstrap_keeps_completed_tables_and_resumes(db):
    def interrupt(stage, *, table):
        if table == 'nongeo_admission':
            raise RuntimeError('synthetic interruption')
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        ensure_summary(db, progress=interrupt)
    assert [r[0] for r in db.execute('SELECT table_name FROM runtime_summary_ready ORDER BY table_name')] == [
        'au_admission','discovery_observations','discovery_photos']
    # Already initialized tables remain live even during a partially completed bootstrap.
    db.execute("INSERT INTO discovery_photos VALUES('after-interruption','json')")
    ensure_summary(db)
    assert read_summary(db) == original(db)


def test_shutdown_request_does_not_mark_unstarted_table_complete(db):
    with pytest.raises(KeyboardInterrupt):
        ensure_summary(db, stop=lambda: True)
    assert db.execute('SELECT count(*) FROM runtime_summary_ready').fetchone()[0] == 0
    ensure_summary(db)
    assert read_summary(db) == original(db)


def test_missing_trigger_fails_closed_on_restart(db):
    ensure_summary(db)
    db.execute('DROP TRIGGER runtime_summary_discovery_photos_insert')
    with pytest.raises(RuntimeError, match='trigger missing'):
        ensure_summary(db)


def test_bootstrap_rollback_removes_partial_counters_and_triggers(db, monkeypatch):
    from scripts.flickr_local_restart import runtime_summary
    original_triggers = runtime_summary._row_triggers
    def fail_after_install(conn, table):
        original_triggers(conn, table)
        if table == 'nongeo_admission':
            raise RuntimeError('synthetic failure after trigger creation')
    monkeypatch.setattr(runtime_summary, '_row_triggers', fail_after_install)
    with pytest.raises(RuntimeError, match='after trigger creation'):
        ensure_summary(db)
    assert db.execute("SELECT count(*) FROM runtime_summary_counts WHERE metric='nong_admissions'").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name LIKE 'runtime_summary_nongeo_admission_%'").fetchone()[0] == 0
    monkeypatch.setattr(runtime_summary, '_row_triggers', original_triggers)
    ensure_summary(db)
    assert read_summary(db) == original(db)


def test_gap_replacement_also_works_with_recursive_triggers(db):
    ensure_summary(db)
    db.execute('PRAGMA recursive_triggers=ON')
    db.execute("INSERT OR REPLACE INTO coverage_gaps VALUES('gap-one','changed')")
    assert read_summary(db) == original(db)


def test_summary_version_mismatch_fails_closed(db):
    ensure_summary(db)
    db.execute('UPDATE runtime_summary_ready SET version=999')
    with pytest.raises(RuntimeError, match='Unsupported summary version'):
        ensure_summary(db)


def test_reading_negative_counter_fails_closed(db):
    ensure_summary(db)
    db.execute("UPDATE runtime_summary_counts SET value=-1 WHERE metric='discovered'")
    with pytest.raises(RuntimeError, match='Negative summary counter'):
        read_summary(db)
