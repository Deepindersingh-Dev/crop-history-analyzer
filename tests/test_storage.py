"""SQLite boundaries: data fidelity, constraints, idempotency, and rollback."""
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from croprisk import database as db, storage
from croprisk.ingest import load_crop_data


def test_roundtrip_preserves_crop_measurements(tmp_path):
    path = tmp_path / 'snapshot.sqlite'
    result = storage.import_snapshot(path)
    assert result['imported']
    crops, report, history = storage.read_snapshot(path)
    source, expected_report = load_crop_data()
    columns = ['district_id', 'crop_id', 'year_id', 'area_hectares', 'production_tonnes', 'yield_kg_ha']
    keys = columns[:3]
    pd.testing.assert_frame_equal(crops[columns].sort_values(keys).reset_index(drop=True),
                                  source[columns].sort_values(keys).reset_index(drop=True), check_dtype=False)
    assert len(crops) == 442
    assert report == expected_report
    assert len(history) == 1


def test_unchanged_sources_do_not_duplicate_rows_or_history(tmp_path):
    path = tmp_path / 'snapshot.sqlite'
    storage.import_snapshot(path)
    assert not storage.import_snapshot(path)['imported']
    crops, _, history = storage.read_snapshot(path)
    assert (len(crops), len(history)) == (442, 1)


def test_reads_do_not_require_source_csvs(tmp_path, monkeypatch):
    path = tmp_path / 'snapshot.sqlite'
    storage.import_snapshot(path)

    def unavailable():
        raise AssertionError('CSV reader should not be called')

    monkeypatch.setattr(storage, 'load_crop_data', unavailable)
    storage.ensure_database(path)
    assert len(storage.read_snapshot(path)[0]) == 442


def test_changed_source_replaces_observations_and_retains_history(tmp_path, monkeypatch):
    path = tmp_path / 'snapshot.sqlite'
    storage.import_snapshot(path)
    monkeypatch.setattr(storage, 'source_signature', lambda: 'changed-source')
    result = storage.import_snapshot(path)
    crops, checks, history = storage.read_snapshot(path)
    assert result['imported']
    assert (len(crops), len(history)) == (442, 2)
    assert history.iloc[0].source_sha256 == 'changed-source'
    assert checks['Retained crop observations'] == 442


def test_failed_replacement_rolls_back_snapshot_and_history(tmp_path, monkeypatch):
    path = tmp_path / 'snapshot.sqlite'
    storage.import_snapshot(path)
    before = storage.read_snapshot(path)
    crops, report = load_crop_data()
    monkeypatch.setattr(storage, 'source_signature', lambda: 'changed-source')
    monkeypatch.setattr(storage, 'load_crop_data', lambda: (pd.concat([crops, crops.iloc[:1]]), report))
    with pytest.raises(IntegrityError):
        storage.import_snapshot(path)
    after = storage.read_snapshot(path)
    for previous, current in zip(before, after):
        if isinstance(previous, pd.DataFrame):
            pd.testing.assert_frame_equal(previous, current)
        else:
            assert previous == current


def test_foreign_keys_and_observation_uniqueness_are_enforced(tmp_path):
    path = tmp_path / 'snapshot.sqlite'
    storage.import_snapshot(path)
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            observation = dict(connection.execute(select(db.crop_observations)).mappings().first())
        observation.pop('observation_id')
        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(db.crop_observations.insert().values(**observation))
        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(db.crop_observations.insert().values(**dict(observation, district_id=999999)))
    finally:
        engine.dispose()


def test_migration_removes_retired_monitor_and_preserves_crop_features(tmp_path):
    from sqlalchemy import inspect, text
    from croprisk.reliability import ensure_flags, read_flags, save_review
    from croprisk.forecasting import saved_evaluations
    path = tmp_path / 'legacy.sqlite'
    result = storage.import_snapshot(path)
    records = storage.read_snapshot(path)[0]
    ensure_flags(records, result['load_id'], path)
    flag = read_flags(result['load_id'], path)[0].loc[lambda frame: frame.kind.eq('Measurement check')].iloc[0]
    save_review(flag.flag_key, 'Keep reported value', 'Preserve this review through migration', 'Tester', path=path)
    engine = db.get_engine(path)
    try:
        with engine.begin() as connection:
            connection.execute(text('ALTER TABLE loads ADD COLUMN rainfall_rows INTEGER NOT NULL DEFAULT 2222'))
            connection.execute(text('CREATE TABLE rainfall_districts (district_id INTEGER PRIMARY KEY)'))
            connection.execute(text('CREATE TABLE rainfall_observations (id INTEGER PRIMARY KEY, district_id INTEGER REFERENCES rainfall_districts(district_id))'))
            connection.execute(text('INSERT INTO rainfall_districts VALUES (1)'))
            connection.execute(text('INSERT INTO rainfall_observations VALUES (1, 1)'))
            connection.execute(db.model_runs.insert().values(run_key='preserved-run', load_id=result['load_id'],
                created_at='2026-12-03', crop_name='Wheat', config_json='{}'))
        storage.ensure_database(path)
        storage.ensure_database(path)  # migration must be safe to repeat
        with engine.connect() as connection:
            assert not any('rainfall' in name for name in inspect(connection).get_table_names())
            assert 'rainfall_rows' not in {column['name'] for column in inspect(connection).get_columns('loads')}
            assert connection.execute(text('PRAGMA foreign_key_check')).all() == []
        assert len(storage.read_snapshot(path)[0]) == 442
        assert len(storage.read_snapshot(path)[2]) == 1
        assert read_flags(result['load_id'], path)[1].iloc[0].note == 'Preserve this review through migration'
        assert len(saved_evaluations(path)) == 1
    finally:
        engine.dispose()
