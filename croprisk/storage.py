"""Transactional snapshot import and database queries used by the dashboard."""
import hashlib
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import func, select

from croprisk import database as db
from croprisk.ingest import ROOT, load_crop_data


def source_signature():
    paths = sorted((ROOT / 'data/raw/normalised').glob('*.csv'))
    digest = hashlib.sha256(b'croprisk-crop-snapshot-2')
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def rows(frame, columns):
    # SQL NULLs, not pandas NaN/NaT; retain source numeric precision as doubles.
    return frame[columns].astype(object).where(frame[columns].notna(), None).to_dict('records')


def import_snapshot(path=None):
    """Import atomically; unchanged source files do not produce another load.

    Parsing occurs before database mutation. A failure during replacement rolls
    back every delete and insert, leaving the previous snapshot and history intact.
    """
    signature = source_signature()
    crops, report = load_crop_data()
    if crops.empty:
        raise ValueError('The snapshot has no Punjab crop observations')
    engine = db.get_engine(path)
    try:
        db.initialize_schema(engine)
        with engine.begin() as connection:
            previous = connection.execute(select(db.loads).order_by(db.loads.c.load_id.desc()).limit(1)).mappings().first()
            if previous and previous['source_sha256'] == signature:
                return dict(previous, imported=False)
            for table in [db.crop_observations, db.districts, db.crops, db.years, db.states]:
                connection.execute(table.delete())
            result = connection.execute(db.loads.insert().values(
                source_sha256=signature, loaded_at=datetime.now(timezone.utc).isoformat(),
                crop_rows=len(crops)))
            load_id = result.inserted_primary_key[0]
            for table, columns in [
                (db.states, ['state_id', 'state_name']),
                (db.districts, ['district_id', 'state_id', 'district_name']),
                (db.crops, ['crop_id', 'crop_name', 'season_id', 'season_name', 'production_unit_status']),
                (db.years, ['year_id', 'agricultural_year', 'start_year']),
            ]:
                connection.execute(table.insert(), rows(crops[columns].drop_duplicates(), columns))
            crop_rows = rows(crops, ['district_id', 'crop_id', 'year_id', 'area_hectares',
                                    'production_tonnes', 'yield_kg_ha', 'source_row_number'])
            connection.execute(db.crop_observations.insert(), [dict(row, load_id=load_id) for row in crop_rows])
            connection.execute(db.quality_checks.insert(), [
                {'load_id': load_id, 'check_name': name, 'row_count': count} for name, count in report.items()])
            return {'load_id': load_id, 'crop_rows': len(crops), 'imported': True}
    finally:
        engine.dispose()


def ensure_database(path=None):
    """Initialize a missing/empty database; never reparse CSVs on ordinary reads."""
    engine = db.get_engine(path)
    try:
        db.initialize_schema(engine)
        with engine.connect() as connection:
            initialized = connection.scalar(select(func.count()).select_from(db.loads))
    finally:
        engine.dispose()
    if not initialized:
        import_snapshot(path)


def crop_query():
    observations = db.crop_observations
    return select(
        db.states.c.state_id, db.states.c.state_name,
        db.districts.c.district_id, db.districts.c.district_name,
        db.crops.c.crop_id, db.crops.c.crop_name, db.crops.c.season_id, db.crops.c.season_name,
        db.crops.c.production_unit_status, db.years.c.year_id, db.years.c.start_year,
        db.years.c.agricultural_year, observations.c.area_hectares,
        observations.c.production_tonnes, observations.c.yield_kg_ha,
        observations.c.source_row_number,
    ).select_from(observations.join(db.districts).join(db.states).join(db.crops).join(db.years))


def read_snapshot(path=None):
    """Read only SQLite; the application has no direct CSV read path."""
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            crops = pd.read_sql(crop_query(), connection)
            latest_id = connection.scalar(select(func.max(db.loads.c.load_id)))
            checks = connection.execute(select(db.quality_checks.c.check_name, db.quality_checks.c.row_count)
                                        .where(db.quality_checks.c.load_id == latest_id)).all()
            history = pd.read_sql(select(db.loads).order_by(db.loads.c.load_id.desc()), connection)
        return crops, dict(checks), history
    finally:
        engine.dispose()
