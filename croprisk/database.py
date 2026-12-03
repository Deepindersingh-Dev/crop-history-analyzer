"""SQLite schema and connection configuration. SQLAlchemy Core, without ORM models."""
import os
from pathlib import Path

from sqlalchemy import (CheckConstraint, Column, Float, ForeignKey, Integer, MetaData,
                        String, Table, UniqueConstraint, create_engine, event, inspect, text)
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[1]
metadata = MetaData()
states = Table('states', metadata,
    Column('state_id', Integer, primary_key=True),
    Column('state_name', String, nullable=False, unique=True),
    CheckConstraint("state_name = 'PUNJAB'"))
districts = Table('districts', metadata,
    Column('district_id', Integer, primary_key=True),
    Column('state_id', ForeignKey('states.state_id'), nullable=False),
    Column('district_name', String, nullable=False),
    UniqueConstraint('state_id', 'district_name'))
crops = Table('crops', metadata,
    Column('crop_id', Integer, primary_key=True),
    Column('crop_name', String, nullable=False, unique=True),
    Column('season_id', Integer, nullable=False, unique=True),
    Column('season_name', String, nullable=False),
    Column('production_unit_status', String, nullable=False),
    CheckConstraint("(crop_name = 'Rice' AND season_name = 'Kharif') OR "
                    "(crop_name = 'Wheat' AND season_name = 'Rabi')"))
years = Table('years', metadata,
    Column('year_id', Integer, primary_key=True),
    Column('agricultural_year', String, nullable=False, unique=True),
    Column('start_year', Integer, nullable=False, unique=True))
loads = Table('loads', metadata,
    Column('load_id', Integer, primary_key=True),
    Column('source_sha256', String, nullable=False),
    Column('loaded_at', String, nullable=False),
    Column('crop_rows', Integer, nullable=False))
quality_checks = Table('quality_checks', metadata,
    Column('load_id', ForeignKey('loads.load_id'), primary_key=True),
    Column('check_name', String, primary_key=True),
    Column('row_count', Integer, nullable=False))
crop_observations = Table('crop_observations', metadata,
    Column('observation_id', Integer, primary_key=True),
    Column('district_id', ForeignKey('districts.district_id'), nullable=False),
    Column('crop_id', ForeignKey('crops.crop_id'), nullable=False),
    Column('year_id', ForeignKey('years.year_id'), nullable=False),
    Column('area_hectares', Float), Column('production_tonnes', Float),
    Column('yield_kg_ha', Float),
    Column('source_row_number', Integer, nullable=False),
    Column('load_id', ForeignKey('loads.load_id'), nullable=False),
    UniqueConstraint('district_id', 'crop_id', 'year_id'),
    CheckConstraint('yield_kg_ha IS NULL OR yield_kg_ha > 0'))


def database_path(path=None):
    return Path(path or os.environ.get('CROPRISK_DB_PATH', ROOT / 'data/croprisk.sqlite')).expanduser().resolve()


def get_engine(path=None):
    path = database_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create('sqlite', database=str(path)), connect_args={'timeout': 30})

    @event.listens_for(engine, 'connect')
    def enable_foreign_keys(connection, _):
        connection.execute('PRAGMA foreign_keys=ON')
    return engine

# Feature tables retain snapshot provenance rather than referencing replaceable
# observation IDs. Reviews and saved evaluations survive source reloads.
boundary_events = Table('boundary_events', metadata,
    Column('event_key', String, primary_key=True),
    Column('district_name', String, nullable=False),
    Column('first_affected_year', Integer, nullable=False),
    Column('event_date', String, nullable=False),
    Column('explanation', String, nullable=False),
    Column('evidence_url', String, nullable=False))
reliability_scans = Table('reliability_scans', metadata,
    Column('load_id', ForeignKey('loads.load_id'), primary_key=True),
    Column('rule_version', String, primary_key=True))
reliability_flags = Table('reliability_flags', metadata,
    Column('flag_key', String, primary_key=True),
    Column('load_id', ForeignKey('loads.load_id'), nullable=False),
    Column('source_row_number', Integer, nullable=False),
    Column('kind', String, nullable=False),
    Column('district_name', String, nullable=False),
    Column('crop_name', String, nullable=False),
    Column('start_year', Integer, nullable=False),
    Column('rule', String, nullable=False),
    Column('explanation', String, nullable=False),
    Column('evidence_url', String),
    Column('record_json', String, nullable=False),
    CheckConstraint("kind IN ('Boundary change', 'Measurement check')"))
reviews = Table('reviews', metadata,
    Column('review_id', Integer, primary_key=True),
    Column('flag_key', ForeignKey('reliability_flags.flag_key'), nullable=False, index=True),
    Column('status', String, nullable=False),
    Column('note', String, nullable=False),
    Column('reviewer', String, nullable=False),
    Column('created_at', String, nullable=False),
    CheckConstraint("status IN ('Needs review', 'Keep reported value', 'Exclude from analysis', 'Acknowledged')"))
model_runs = Table('model_runs', metadata,
    Column('run_id', Integer, primary_key=True),
    Column('run_key', String, nullable=False, unique=True),
    Column('load_id', ForeignKey('loads.load_id'), nullable=False),
    Column('created_at', String, nullable=False),
    Column('crop_name', String, nullable=False),
    Column('config_json', String, nullable=False))
model_predictions = Table('model_predictions', metadata,
    Column('prediction_id', Integer, primary_key=True),
    Column('run_id', ForeignKey('model_runs.run_id'), nullable=False),
    Column('district_name', String, nullable=False),
    Column('start_year', Integer, nullable=False),
    Column('model', String, nullable=False),
    Column('actual', Float, nullable=False),
    Column('predicted', Float, nullable=False),
    Column('train_first', Integer, nullable=False),
    Column('train_last', Integer, nullable=False),
    Column('train_years', Integer, nullable=False),
    UniqueConstraint('run_id', 'district_name', 'start_year', 'model'))


def initialize_schema(engine):
    """Create crop tables and migrate databases from the retired monitor.

    Keep crop observations, source-load history, reviews, and model runs intact.
    SQLite 3.35+ supports dropping the obsolete, unreferenced load-count column.
    """
    metadata.create_all(engine)
    with engine.begin() as connection:
        tables = set(inspect(connection).get_table_names())
        for name in ['rainfall_observations', 'rainfall_districts']:
            if name in tables:
                connection.execute(text(f'DROP TABLE {name}'))
        columns = {column['name'] for column in inspect(connection).get_columns('loads')}
        if 'rainfall_rows' in columns:
            connection.execute(text('ALTER TABLE loads DROP COLUMN rainfall_rows'))
