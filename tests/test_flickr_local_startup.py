"""Offline, crash-safe restart migrations and startup observability."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from scripts.flickr_local_restart.startup_recovery import StartupProgress, ensure_scopes
from scripts.flickr_local_restart.startup_recovery import GLOBAL_REGION


def database():
    db = sqlite3.connect(':memory:')
    db.executescript('''
      CREATE TABLE discovery_photos(photo_id TEXT PRIMARY KEY,raw_json TEXT,query_json TEXT);
      CREATE TABLE photo_discovery_scopes(photo_id TEXT,scope TEXT,PRIMARY KEY(photo_id,scope));
      CREATE TABLE flickr_work_items(work_item_id TEXT PRIMARY KEY,logical_query_id TEXT,lane TEXT,query_json TEXT);
      CREATE TABLE query_scopes(logical_query_id TEXT PRIMARY KEY,scope TEXT);
    ''')
    return db


def test_missing_scope_repair_preserves_source_and_existing_memberships():
    db = database()
    values = [('1', {'source_kind': 'flickr_group_pool'}), ('2', {'region': GLOBAL_REGION}),
              ('3', {'has_geo': 0}), ('4', {'has_geo': 1})]
    db.executemany('INSERT INTO discovery_photos VALUES (?,\'source\',?)',
                   [(key, json.dumps(q)) for key, q in values])
    db.execute("INSERT INTO photo_discovery_scopes VALUES ('2','geotagged')")
    db.execute("INSERT INTO photo_discovery_scopes VALUES ('2','global_geotagged')")
    db.execute('INSERT INTO flickr_work_items VALUES (?,?,?,?)', ('w', 'q', 'normal_page', '{}'))
    db.commit()
    before = db.execute('SELECT * FROM discovery_photos ORDER BY photo_id').fetchall()
    ensure_scopes(db, batch_size=2)
    assert db.execute('SELECT * FROM discovery_photos ORDER BY photo_id').fetchall() == before
    assert set(db.execute('SELECT * FROM photo_discovery_scopes')) == {
        ('1', 'group_pool'), ('2', 'geotagged'), ('2', 'global_geotagged'),
        ('3', 'non_geotagged'), ('4', 'geotagged')}
    assert db.execute('SELECT * FROM query_scopes').fetchall() == [('q', 'non_geotagged')]


def test_repair_cursor_is_atomic_and_resumes_after_interruption():
    db = database()
    db.executemany("INSERT INTO discovery_photos VALUES (?,'source','{}')", [(str(i),) for i in range(6)])
    db.commit()
    def interrupted(stage, **fields):
        if fields.get('visited') == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        ensure_scopes(db, batch_size=2, progress=interrupted)
    assert db.execute('SELECT count(*) FROM photo_discovery_scopes').fetchone()[0] == 2
    visits = []
    ensure_scopes(db, batch_size=2, progress=lambda stage, **f: visits.append(f.get('visited')))
    assert db.execute('SELECT count(*) FROM photo_discovery_scopes').fetchone()[0] == 6
    assert visits[:3] == [2, 4, 6]  # Resume at the committed cursor, then advance.


def test_completed_restart_never_reads_historical_payloads():
    db = database()
    db.execute("INSERT INTO discovery_photos VALUES ('one','source','{}')")
    db.commit()
    ensure_scopes(db)
    def deny(action, table, column, *_):
        if action == sqlite3.SQLITE_READ and table in {'discovery_photos', 'flickr_work_items'}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    db.set_authorizer(deny)
    ensure_scopes(db)


def test_failure_rolls_back_batch_and_does_not_mark_complete():
    db = database()
    db.executemany("INSERT INTO discovery_photos VALUES (?,'source',?)", [('1','{}'),('2','invalid')])
    db.commit()
    with pytest.raises((ValueError, sqlite3.OperationalError)):
        ensure_scopes(db, batch_size=2)
    assert db.execute('SELECT count(*) FROM photo_discovery_scopes').fetchone()[0] == 0
    db.execute("UPDATE discovery_photos SET query_json='{}' WHERE photo_id='2'")
    db.commit()
    ensure_scopes(db, batch_size=2)
    assert db.execute('SELECT count(*) FROM photo_discovery_scopes').fetchone()[0] == 2


def test_heartbeat_retains_old_metrics_as_explicitly_stale(tmp_path):
    (tmp_path/'status.json').write_text(json.dumps({'pid': -1, 'discovered_unique_photos': 42, 'updated_at_utc':'old'}))
    progress = StartupProgress(tmp_path, run_id='synthetic')
    progress('schema', force=True)
    s = json.loads((tmp_path/'status.json').read_text())
    assert s['pid'] != -1 and s['discovered_unique_photos'] == 42
    assert s['metrics_current'] is False and s['checkpoint_updated_at_utc'] == 'old'
    assert json.loads((tmp_path/'startup.json').read_text())['stage'] == 'schema'




def test_heartbeat_preserves_original_checkpoint_across_interrupted_boots(tmp_path):
    (tmp_path/'status.json').write_text(json.dumps({'updated_at_utc':'old'}))
    StartupProgress(tmp_path, run_id='test')('schema', force=True)
    StartupProgress(tmp_path, run_id='test')('stopped_resumable', force=True)
    s = json.loads((tmp_path/'status.json').read_text())
    assert s['checkpoint_updated_at_utc'] == 'old'
    assert s['stage'] == 'stopped_resumable' and s['metrics_current'] is False


def test_scope_maintenance_cannot_rewrite_source_rows():
    from scripts.flickr_local_restart.startup_recovery import preserve_source_rows
    db = database()
    db.execute("INSERT INTO discovery_photos VALUES ('one','evidence','{}')")
    db.commit()
    with preserve_source_rows(db):
        ensure_scopes(db)
        for sql in ["DELETE FROM discovery_photos", "UPDATE discovery_photos SET raw_json='lost'",
                    "INSERT INTO discovery_photos VALUES ('two','unexpected','{}')"]:
            with pytest.raises(sqlite3.DatabaseError, match='not authorized'):
                db.execute(sql)
    assert db.execute('SELECT raw_json FROM discovery_photos').fetchall() == [('evidence',)]


def test_url_backfill_retains_alternates_and_repairs_only_missing_photos():
    from scripts.flickr_local_restart.startup_recovery import ensure_source_urls, preserve_source_rows
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE source_records(source TEXT,flickr_photo_id TEXT,image_url TEXT,
        image_url_kind TEXT,created_at TEXT,raw_json TEXT,PRIMARY KEY(source,flickr_photo_id));
        CREATE TABLE source_record_image_urls(source TEXT,flickr_photo_id TEXT,image_url TEXT,
        image_url_kind TEXT,first_seen_at TEXT,PRIMARY KEY(source,flickr_photo_id,image_url));''')
    db.executemany("INSERT INTO source_records VALUES ('flickr',?,?,'url_m','time','retained')",
                   [('1','url1'),('2','url2'),('3','url3')])
    db.execute("INSERT INTO source_record_image_urls VALUES ('flickr','2','alternate','url_l','time')")
    db.commit()
    with preserve_source_rows(db):
        ensure_source_urls(db,batch_size=1)
    assert db.execute('SELECT count(*) FROM source_record_image_urls').fetchone()[0] == 4
    assert db.execute("SELECT count(*) FROM source_records WHERE raw_json='retained'").fetchone()[0] == 3
    def deny(action, table, *_):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == 'source_records' else sqlite3.SQLITE_OK
    db.set_authorizer(deny)
    ensure_source_urls(db)
