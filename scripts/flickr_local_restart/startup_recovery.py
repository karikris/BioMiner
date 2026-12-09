"""Bounded, checkpointed maintenance of derived crawler state.

The singleton coordinator owns these migrations. Historical payloads are read
only for missing mappings; a successful migration never reruns at restart.
"""
from datetime import UTC, datetime
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

GLOBAL_REGION = 'Global geotagged; all countries'


@contextmanager
def preserve_source_rows(db):
    """Maintenance may add derived state, never rewrite source evidence/jobs."""
    derived = {'startup_migrations', 'photo_discovery_scopes', 'query_scopes', 'source_record_image_urls'}
    def authorize(action, table, _column, *_context):
        if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}:
            if table not in {'sqlite_master', 'sqlite_temp_master'} and not table.startswith('runtime_summary_'):
                if table == 'startup_migrations':
                    return sqlite3.SQLITE_OK
                if action != sqlite3.SQLITE_INSERT or table not in derived:
                    return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    db.set_authorizer(authorize)
    try:
        yield
    finally:
        db.set_authorizer(None)


class StartupProgress:
    def __init__(self, root, *, run_id):
        self.root = Path(root)
        self.run_id = run_id
        self.started = time.monotonic()
        self.last = 0.0
        self.stage = None
        try:
            self.previous = json.loads((self.root / 'status.json').read_text())
        except (FileNotFoundError, ValueError):
            self.previous = {}

    def __call__(self, stage, *, force=False, **fields):
        now = time.monotonic()
        if not force and stage == self.stage and now - self.last < 2:
            return
        self.last, self.stage = now, stage
        stamp = datetime.now(UTC).isoformat()
        startup = dict(run_id=self.run_id, pid=os.getpid(), stage=stage,
                       updated_at_utc=stamp, elapsed_seconds=round(now-self.started, 3), **fields)
        status = {**self.previous, 'run_id': self.run_id, 'pid': os.getpid(),
                  'stage': stage if stage in {'stopped_error','stopped_resumable'} else 'starting',
                  'startup': startup, 'updated_at_utc': stamp,
                  'checkpoint_updated_at_utc': self.previous.get('checkpoint_updated_at_utc',self.previous.get('updated_at_utc')),
                  'metrics_current': False, 'concurrency': {'worker_slots_in_use': 0}}
        for name, value in [('startup.json', startup), ('status.json', status)]:
            path = self.root / name
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(value, indent=2) + '\n')
            temporary.chmod(0o600)
            temporary.replace(path)


def ensure_scopes(db, *, batch_size=10000, progress=None, stop=None):
    """Repair legacy missing scope coverage, with atomic batch checkpoints."""
    if not 1 <= batch_size <= 50000:
        raise ValueError('Invalid scope migration batch size')
    progress = progress or (lambda *_a, **_k: None)
    stop = stop or (lambda: False)
    db.execute('''CREATE TABLE IF NOT EXISTS startup_migrations (
        name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, cursor TEXT,
        visited INTEGER NOT NULL DEFAULT 0, repaired INTEGER NOT NULL DEFAULT 0,
        complete INTEGER NOT NULL DEFAULT 0)''')
    specifications = [
        ('photo_scopes_v1', 'discovery_photos', 'photo_id', 'photo_discovery_scopes', 'photo_id',
         "CASE WHEN json_extract(d.query_json,'$.source_kind')='flickr_group_pool' THEN 'group_pool' "
         "WHEN json_extract(d.query_json,'$.region')=? THEN 'global_geotagged' "
         "WHEN json_extract(d.query_json,'$.has_geo')=0 THEN 'non_geotagged' ELSE 'geotagged' END"),
        ('query_scopes_v1', 'flickr_work_items', 'work_item_id', 'query_scopes', 'logical_query_id',
         "CASE WHEN json_extract(d.query_json,'$.region')=? THEN 'global_geotagged' "
         "WHEN d.lane='normal_page' THEN 'non_geotagged' ELSE 'geotagged' END"),
    ]
    try:
        for name, source, key, target, target_key, expression in specifications:
            fingerprint = hashlib.sha256((name + expression + GLOBAL_REGION).encode()).hexdigest()
            row = db.execute('SELECT fingerprint,cursor,visited,repaired,complete FROM startup_migrations WHERE name=?', (name,)).fetchone()
            if row and row[0] != fingerprint:
                raise RuntimeError('Scope migration policy changed; explicit migration required')
            if row and row[4]:
                continue
            if not row:
                with db:
                    db.execute('INSERT INTO startup_migrations(name,fingerprint) VALUES (?,?)', (name, fingerprint))
                row = (fingerprint, None, 0, 0, 0)
            cursor, visited, repaired = row[1:4]
            progress(name, visited=visited, repaired=repaired)

            def heartbeat():
                progress(name, visited=visited, repaired=repaired)
                return int(stop())

            db.set_progress_handler(heartbeat, 50000)
            while True:
                if stop():
                    raise KeyboardInterrupt
                db.execute('BEGIN IMMEDIATE')
                try:
                    lower = '' if cursor is None else f'WHERE {key}>?'
                    parameters = () if cursor is None else (cursor,)
                    keys = db.execute(f'SELECT {key} FROM {source} {lower} ORDER BY {key} LIMIT ?', (*parameters, batch_size)).fetchall()
                    if not keys:
                        db.execute('UPDATE startup_migrations SET complete=1 WHERE name=?', (name,))
                        db.commit()
                        break
                    upper = keys[-1][0]
                    bounds = f'd.{key}<=?' if cursor is None else f'd.{key}>? AND d.{key}<=?'
                    params = (upper,) if cursor is None else (cursor, upper)
                    # Materialization ensures that JSON payloads are loaded only
                    # after the covering-ID lookup has found missing mappings.
                    missing = db.execute(f'''WITH missing AS MATERIALIZED (
                        SELECT d.{key} AS identity FROM {source} d WHERE {bounds}
                        AND d.{target_key} IS NOT NULL
                        AND NOT EXISTS (SELECT 1 FROM {target} t WHERE t.{target_key}=d.{target_key}))
                        SELECT d.{target_key}, {expression} FROM missing m
                        JOIN {source} d ON d.{key}=m.identity''', (*params, GLOBAL_REGION)).fetchall()
                    changed = db.executemany(f'INSERT OR IGNORE INTO {target} VALUES (?,?)', missing).rowcount
                    next_visited, next_repaired = visited + len(keys), repaired + changed
                    db.execute('UPDATE startup_migrations SET cursor=?,visited=?,repaired=? WHERE name=?',
                               (upper, next_visited, next_repaired, name))
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
                cursor, visited, repaired = upper, next_visited, next_repaired
                progress(name, visited=visited, repaired=repaired)
            progress(name, visited=visited, repaired=repaired, complete=True)
    except sqlite3.OperationalError:
        db.rollback()
        if stop():
            raise KeyboardInterrupt from None
        raise
    finally:
        db.set_progress_handler(None, 0)


def ensure_source_urls(db, *, batch_size=10000, progress=None, stop=None):
    """Repair missing canonical URL mappings, preserving all alternate URLs.

    Native ingestion writes URL mappings before source rows in its transaction.
    Existing mappings, including all alternate URLs, are retained unchanged.
    """
    progress = progress or (lambda *_a, **_k: None)
    stop = stop or (lambda: False)
    db.execute('''CREATE TABLE IF NOT EXISTS startup_migrations (
        name TEXT PRIMARY KEY,fingerprint TEXT NOT NULL,cursor TEXT,
        visited INTEGER NOT NULL DEFAULT 0,repaired INTEGER NOT NULL DEFAULT 0,
        complete INTEGER NOT NULL DEFAULT 0)''')
    name, fingerprint = 'source_urls_v1', 'canonical-photo-url-coverage-v1'
    row = db.execute('SELECT fingerprint,cursor,visited,repaired,complete FROM startup_migrations WHERE name=?',(name,)).fetchone()
    if row and row[0] != fingerprint:
        raise RuntimeError('URL migration policy changed; explicit migration required')
    if row and row[4]:
        return
    if not row:
        with db:
            db.execute('INSERT INTO startup_migrations(name,fingerprint) VALUES (?,?)',(name,fingerprint))
        row = (fingerprint,None,0,0,0)
    cursor, visited, repaired = row[1:4]
    cursor = json.loads(cursor) if cursor is not None else None
    def heartbeat():
        progress(name,visited=visited,repaired=repaired)
        return int(stop())
    db.set_progress_handler(heartbeat,50000)
    try:
        progress(name,visited=visited,repaired=repaired)
        while True:
            if stop():
                raise KeyboardInterrupt
            db.execute('BEGIN IMMEDIATE')
            try:
                where = '' if cursor is None else 'WHERE (source,flickr_photo_id)>(?,?)'
                keys = db.execute(f'''SELECT source,flickr_photo_id FROM source_records {where}
                    ORDER BY source,flickr_photo_id LIMIT ?''',(*(cursor or []),batch_size)).fetchall()
                if not keys:
                    db.execute('UPDATE startup_migrations SET complete=1 WHERE name=?',(name,))
                    db.commit()
                    break
                upper = tuple(keys[-1])
                bounds = '(s.source,s.flickr_photo_id)<=(?,?)'
                parameters = upper
                if cursor is not None:
                    bounds = '(s.source,s.flickr_photo_id)>(?,?) AND '+bounds
                    parameters = (*cursor,*upper)
                missing = db.execute(f'''WITH missing AS MATERIALIZED (
                    SELECT s.source,s.flickr_photo_id FROM source_records s WHERE {bounds}
                    AND NOT EXISTS (SELECT 1 FROM source_record_image_urls u
                      WHERE u.source=s.source AND u.flickr_photo_id=s.flickr_photo_id
                      AND u.image_url=s.image_url))
                    SELECT s.source,s.flickr_photo_id,s.image_url,s.image_url_kind,s.created_at
                    FROM missing m JOIN source_records s
                      ON s.source=m.source AND s.flickr_photo_id=m.flickr_photo_id''',parameters).fetchall()
                changed = db.executemany('INSERT OR IGNORE INTO source_record_image_urls VALUES (?,?,?,?,?)',missing).rowcount
                db.execute('UPDATE startup_migrations SET cursor=?,visited=?,repaired=? WHERE name=?',
                    (json.dumps(upper),visited+len(keys),repaired+changed,name))
                db.commit()
            except BaseException:
                db.rollback()
                raise
            cursor,visited,repaired = upper,visited+len(keys),repaired+changed
            progress(name,visited=visited,repaired=repaired)
        progress(name,visited=visited,repaired=repaired,complete=True)
    except sqlite3.OperationalError:
        db.rollback()
        if stop():
            raise KeyboardInterrupt from None
        raise
    finally:
        db.set_progress_handler(None,0)
