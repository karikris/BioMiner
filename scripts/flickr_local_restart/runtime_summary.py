"""Durable derived counters; source rows remain the authority.

Bootstrap is one atomic transaction per source table. The coordinator's singleton
lock must be held while initializing. Normal opens inspect only small metadata;
triggers maintain summaries in the same transaction as each source mutation.
"""
from __future__ import annotations

import sqlite3

VERSION = 1
SCOPES = ('geotagged', 'non_geotagged', 'global_geotagged')
ENDPOINTS = ('flickr.photos.getInfo', 'flickr.photos.geo.getLocation',
             'flickr.photos.comments.getList', 'flickr.photos.getSizes')
TABLES = ('discovery_photos', 'discovery_observations', 'au_admission',
          'nongeo_admission', 'global_geo_admission', 'flickr_enrichment_work_items',
          'coverage_gaps', 'flickr_work_items')


def _scope(prefix):
    return (f"COALESCE((SELECT scope FROM query_scopes WHERE logical_query_id={prefix}.logical_query_id),"
            f"CASE WHEN {prefix}.lane='normal_page' THEN 'non_geotagged' ELSE 'geotagged' END)")


def _change(metric, dimension, status, amount, predicate='1'):
    return ("INSERT INTO runtime_summary_counts(metric,dimension,status,value) "
            f"SELECT '{metric}',{dimension},{status},{amount} WHERE {predicate} "
            "ON CONFLICT(metric,dimension,status) DO UPDATE SET value=value+excluded.value;")


def _specs(table, prefix):
    p = prefix
    if table == 'flickr_work_items':
        initial = f'{p}.page=1 AND {p}.split_depth=0'
        return [('work', "''", f'{p}.status', '1'),
                ('initial', "''", f'{p}.status', initial),
                ('scoped_all', _scope(p), f'{p}.status', '1'),
                ('scoped_initial', _scope(p), f'{p}.status', initial)]
    if table == 'flickr_enrichment_work_items':
        return [('meta', f'{p}.endpoint', f'{p}.status', '1')]
    if table in ('discovery_photos', 'discovery_observations'):
        return [('discovered' if table == 'discovery_photos' else 'observations', "''", "''", '1')]
    metrics = {'au_admission': 'admissions', 'nongeo_admission': 'nong_admissions',
               'global_geo_admission': 'global_admissions'}
    return [(metrics[table], "''", f'{p}.status', '1')]


def _row_triggers(db, table):
    for event, prefix, amount in [('INSERT', 'NEW', 1), ('DELETE', 'OLD', -1)]:
        body = ''.join(_change(*s[:3], amount, s[3]) for s in _specs(table, prefix))
        db.execute(f'CREATE TRIGGER runtime_summary_{table}_{event.lower()} AFTER {event} ON {table} BEGIN {body} END')
    body = ''.join(_change(*s[:3], amount, s[3])
                   for prefix, amount in [('OLD', -1), ('NEW', 1)] for s in _specs(table, prefix))
    columns = (('status', 'page', 'split_depth', 'logical_query_id', 'lane')
               if table == 'flickr_work_items' else
               ('status', 'endpoint') if table == 'flickr_enrichment_work_items' else
               () if table in ('discovery_photos', 'discovery_observations') else ('status',))
    changed = ' OR '.join(f'OLD.{name} IS NOT NEW.{name}' for name in columns) or '0'
    db.execute(f'CREATE TRIGGER runtime_summary_{table}_update AFTER UPDATE ON {table} '
               f'WHEN {changed} BEGIN {body} END')


def _scope_delta(mapping, amount, condition):
    statements = []
    for metric, initial in [('scoped_all', ''), ('scoped_initial', ' AND w.page=1 AND w.split_depth=0')]:
        statements.append("INSERT INTO runtime_summary_counts(metric,dimension,status,value) "
            f"SELECT '{metric}',{mapping},w.status,{amount}*count(*) FROM flickr_work_items w "
            f"WHERE {condition}{initial} GROUP BY {mapping},w.status "
            'ON CONFLICT(metric,dimension,status) DO UPDATE SET value=value+excluded.value;')
    return ''.join(statements)


def _scope_triggers(db):
    fallback = "CASE WHEN w.lane='normal_page' THEN 'non_geotagged' ELSE 'geotagged' END"
    # INSERT OR IGNORE does not run AFTER INSERT on existing mappings.
    insert = _scope_delta(fallback, -1, 'w.logical_query_id=NEW.logical_query_id')
    insert += _scope_delta(_scope('w'), 1, 'w.logical_query_id=NEW.logical_query_id')
    db.execute(f'CREATE TRIGGER runtime_summary_scopes_insert AFTER INSERT ON query_scopes BEGIN {insert} END')
    for event, condition in [('UPDATE', 'w.logical_query_id IN (OLD.logical_query_id,NEW.logical_query_id)'),
                             ('DELETE', 'w.logical_query_id=OLD.logical_query_id')]:
        for timing, amount in [('BEFORE', -1), ('AFTER', 1)]:
            body = _scope_delta(_scope('w'), amount, condition)
            db.execute(f'CREATE TRIGGER runtime_summary_scopes_{event.lower()}_{timing.lower()} '
                       f'{timing} {event} ON query_scopes BEGIN {body} END')


def _coverage_triggers(db):
    # REPLACE does not fire its implicit DELETE trigger on ordinary SQLite
    # connections. A small mirror captures the replaced reason without relying
    # on recursive_triggers being configured on every writer.
    db.execute('CREATE TABLE IF NOT EXISTS runtime_summary_gap_keys(identity TEXT PRIMARY KEY, reason TEXT NOT NULL)')
    db.execute('INSERT INTO runtime_summary_gap_keys SELECT identity,reason FROM coverage_gaps')
    old_reason = '(SELECT reason FROM runtime_summary_gap_keys WHERE identity=NEW.identity)'
    replace = _change('gaps', "''", old_reason, -1,
                      'EXISTS(SELECT 1 FROM runtime_summary_gap_keys WHERE identity=NEW.identity)')
    add = _change('gaps', "''", 'NEW.reason', 1)
    save = ('INSERT INTO runtime_summary_gap_keys VALUES(NEW.identity,NEW.reason) '
            'ON CONFLICT(identity) DO UPDATE SET reason=excluded.reason;')
    db.execute(f'CREATE TRIGGER runtime_summary_coverage_gaps_insert AFTER INSERT ON coverage_gaps BEGIN {replace}{add}{save} END')
    remove = _change('gaps', "''", 'OLD.reason', -1)
    erase = 'DELETE FROM runtime_summary_gap_keys WHERE identity=OLD.identity;'
    db.execute(f'CREATE TRIGGER runtime_summary_coverage_gaps_delete AFTER DELETE ON coverage_gaps BEGIN {remove}{erase} END')
    db.execute(f'CREATE TRIGGER runtime_summary_coverage_gaps_update AFTER UPDATE ON coverage_gaps BEGIN {remove}{erase}{add}{save} END')


def _bootstrap(db, table):
    def put(metric, dimension, status, value):
        if value:
            db.execute('INSERT INTO runtime_summary_counts VALUES(?,?,?,?)', (metric, dimension, status, value))
    if table == 'flickr_work_items':
        rows = db.execute(f'''SELECT {_scope('w')},status,(page=1 AND split_depth=0),count(*)
            FROM flickr_work_items w GROUP BY 1,2,3''').fetchall()
        for scope, status, initial, count in rows:
            for metric, dimension in [('work', ''), ('scoped_all', scope)]:
                db.execute(_change(metric, '?', '?', '?'), (dimension, status, count))
            if initial:
                for metric, dimension in [('initial', ''), ('scoped_initial', scope)]:
                    db.execute(_change(metric, '?', '?', '?'), (dimension, status, count))
        _row_triggers(db, table)
        _scope_triggers(db)
    elif table == 'flickr_enrichment_work_items':
        for endpoint, status, count in db.execute('SELECT endpoint,status,count(*) FROM flickr_enrichment_work_items GROUP BY endpoint,status').fetchall():
            put('meta', endpoint, status, count)
        _row_triggers(db, table)
    elif table == 'coverage_gaps':
        for reason, count in db.execute('SELECT reason,count(*) FROM coverage_gaps GROUP BY reason').fetchall():
            put('gaps', '', reason, count)
        _coverage_triggers(db)
    elif table in ('discovery_photos', 'discovery_observations'):
        put('discovered' if table == 'discovery_photos' else 'observations', '', '',
            db.execute(f'SELECT count(*) FROM {table}').fetchone()[0])
        _row_triggers(db, table)
    else:
        metric = _specs(table, 'NEW')[0][0]
        for status, count in db.execute(f'SELECT status,count(*) FROM {table} GROUP BY status').fetchall():
            put(metric, '', status, count)
        _row_triggers(db, table)


def ensure_summary(db, progress=None, stop=None):
    """Initialize exactly once per source table under the coordinator lock.

    ``progress(stage, table=...)`` may write a heartbeat but must not execute SQL
    on this connection. ``stop()`` requests safe interruption. The handler is
    removed on return; invoke on a dedicated initialization connection.
    """
    if db.in_transaction:
        raise RuntimeError('Summary initialization requires an idle connection')
    db.execute('''CREATE TABLE IF NOT EXISTS runtime_summary_counts(
        metric TEXT NOT NULL,dimension TEXT NOT NULL,status TEXT NOT NULL,value INTEGER NOT NULL,
        PRIMARY KEY(metric,dimension,status)) WITHOUT ROWID''')
    db.execute('CREATE TABLE IF NOT EXISTS runtime_summary_ready(table_name TEXT PRIMARY KEY,version INTEGER NOT NULL)')
    db.commit()
    for table in TABLES:
        ready = db.execute('SELECT version FROM runtime_summary_ready WHERE table_name=?', (table,)).fetchone()
        if ready:
            if ready[0] != VERSION:
                raise RuntimeError('Unsupported summary version')
            # Detect accidental trigger deletion without silently trusting stale counters.
            expected = {f'runtime_summary_{table}_{event}' for event in ('insert', 'delete', 'update')}
            if table == 'flickr_work_items':
                expected |= {'runtime_summary_scopes_insert', 'runtime_summary_scopes_update_before',
                             'runtime_summary_scopes_update_after', 'runtime_summary_scopes_delete_before',
                             'runtime_summary_scopes_delete_after'}
            actual = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'runtime_summary_%'")}
            if not expected <= actual:
                raise RuntimeError('Summary trigger missing; reconciliation required')
            continue
        if stop and stop():
            raise KeyboardInterrupt('Summary initialization interrupted')
        def heartbeat():
            if progress:
                progress('summary_bootstrap', table=table)
            return int(bool(stop and stop()))
        db.set_progress_handler(heartbeat, 100000)
        try:
            if progress:
                progress('summary_bootstrap', table=table)
            db.execute('BEGIN IMMEDIATE')
            _bootstrap(db, table)
            db.execute('INSERT INTO runtime_summary_ready VALUES(?,?)', (table, VERSION))
            db.commit()
        except BaseException:
            db.rollback()
            if stop and stop():
                raise KeyboardInterrupt('Summary initialization interrupted') from None
            raise
        finally:
            db.set_progress_handler(None, 0)


def read_summary(db):
    """Read bounded counter rows, matching original GROUP BY empty semantics."""
    def grouped(metric, dimension=''):
        return {status: value for m, d, status, value in rows if m == metric and d == dimension and value > 0}
    rows = db.execute('SELECT metric,dimension,status,value FROM runtime_summary_counts').fetchall()
    if any(row[3] < 0 for row in rows):
        raise RuntimeError('Negative summary counter; reconciliation required')
    initial = grouped('initial')
    return {'work': grouped('work'),
            'meta': {endpoint: grouped('meta', endpoint) for endpoint in ENDPOINTS},
            'admissions': grouped('admissions'),
            'nong_admissions': grouped('nong_admissions'),
            'global_admissions': grouped('global_admissions'),
            'discovered': grouped('discovered').get('', 0),
            'observations': grouped('observations').get('', 0),
            'gaps': grouped('gaps'), 'initial': initial.get('completed', 0),
            'initial_total': sum(initial.values()),
            'scoped_search': {scope: {'initial': grouped('scoped_initial', scope),
                                     'all_work': grouped('scoped_all', scope)} for scope in SCOPES}}
