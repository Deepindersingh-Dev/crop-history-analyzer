"""Evidence annotations, past-only flag rules, immutable observations, and review history."""
import pandas as pd
import pytest
from sqlalchemy import select

from croprisk import database as db
from croprisk.storage import import_snapshot, read_snapshot
from croprisk.reliability import (ensure_flags, read_flags, save_review, apply_review_policy,
                                 detect_flags, current_boundary_period)


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / 'reliability.sqlite'
    import_snapshot(path)
    records, _, loads = read_snapshot(path)
    load_id = int(loads.iloc[0].load_id)
    ensure_flags(records, load_id, path)
    return path, records, load_id


def test_real_examples_distinguish_boundaries_from_measurement_checks(snapshot):
    path, records, load_id = snapshot
    flags, _ = read_flags(load_id, path)
    boundary = flags.loc[flags.district_name.eq('AMRITSAR') & flags.start_year.eq(2006)]
    assert len(boundary) == 2
    assert boundary.kind.eq('Boundary change').all()
    assert boundary.evidence_url.str.startswith('https://rbi.org.in/').all()
    for name, crop, year in [('LUDHIANA', 'Rice', 2004), ('MOGA', 'Wheat', 2008)]:
        row = flags.loc[flags.district_name.eq(name) & flags.crop_name.eq(crop) & flags.start_year.eq(year)].iloc[0]
        assert row.kind == 'Measurement check'
        assert 'unverified' in row.explanation
    ensure_flags(records, load_id, path)
    assert len(read_flags(load_id, path)[0]) == len(flags)


def test_reviews_preserve_source_and_keep_append_only_history(snapshot):
    path, records, load_id = snapshot
    flags, _ = read_flags(load_id, path)
    flag = flags.loc[flags.district_name.eq('MOGA') & flags.crop_name.eq('Wheat') & flags.start_year.eq(2008)].iloc[0]
    save_review(flag.flag_key, 'Exclude from analysis', 'Area needs source verification', 'Tester', path=path)
    flags, history = read_flags(load_id, path)
    filtered = apply_review_policy(records, flags)
    assert len(filtered) == len(records) - 1
    pd.testing.assert_frame_equal(read_snapshot(path)[0], records)
    latest = flags.loc[flags.flag_key.eq(flag.flag_key)].iloc[0]
    save_review(flag.flag_key, 'Keep reported value', 'Restoring pending further evidence', 'Tester',
                int(latest.review_id), path)
    flags, history = read_flags(load_id, path)
    assert len(apply_review_policy(records, flags)) == len(records)
    assert len(history) == 2
    with pytest.raises(ValueError, match='Another review'):
        save_review(flag.flag_key, 'Needs review', 'Stale decision', 'Tester', 0, path)
    with pytest.raises(ValueError, match='review note'):
        save_review(flag.flag_key, 'Needs review', '', 'Tester', path=path)


def test_boundaries_are_not_measurement_exclusions(snapshot):
    path, records, load_id = snapshot
    flags, _ = read_flags(load_id, path)
    flag = flags.loc[flags.kind.eq('Boundary change')].iloc[0]
    with pytest.raises(ValueError, match='not valid'):
        save_review(flag.flag_key, 'Exclude from analysis', 'Wrong action', 'Tester', path=path)
    comparable = current_boundary_period(records)
    amritsar = comparable.loc[comparable.district_name.eq('AMRITSAR')]
    assert amritsar.start_year.min() == 2006
    assert len(amritsar) == 10  # five years for each of two crops
    assert len(apply_review_policy(records, flags)) == len(records)


def test_detection_does_not_use_future_observations(snapshot):
    _, records, load_id = snapshot
    early = records.loc[records.start_year.le(2004)]
    detected = detect_flags(early, load_id)
    original = [flag for flag in detect_flags(records, load_id) if flag['start_year'] <= 2004]
    assert detected == original


def test_new_import_preserves_old_reviews_without_applying_them_to_new_snapshot(snapshot, monkeypatch):
    from croprisk import storage
    path, records, load_id = snapshot
    flags, _ = read_flags(load_id, path)
    flag = flags.loc[flags.kind.eq('Measurement check')].iloc[0]
    save_review(flag.flag_key, 'Exclude from analysis', 'Review belongs to original source', 'Tester', path=path)
    monkeypatch.setattr(storage, 'source_signature', lambda: 'new-version')
    new_load = import_snapshot(path)['load_id']
    ensure_flags(records, new_load, path)
    new_flags, history = read_flags(new_load, path)
    assert history.empty
    assert new_flags.status.eq('Needs review').all()
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            assert connection.scalar(select(db.reviews.c.review_id)) is not None
    finally:
        engine.dispose()
