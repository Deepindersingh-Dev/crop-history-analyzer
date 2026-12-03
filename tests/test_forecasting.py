"""Forecast correctness, no future leakage, fair cases, and saved provenance."""
import numpy as np
import json
import pandas as pd
import pytest
from sqlalchemy import func, select

from croprisk import database as db
from croprisk.forecasting import backtest, metrics, MODELS, save_evaluation, saved_evaluations, read_evaluation
from croprisk.storage import import_snapshot, read_snapshot


def series():
    return pd.DataFrame({'district_id': 1, 'district_name': 'TEST', 'crop_id': 49,
                         'start_year': range(1998, 2011),
                         'yield_kg_ha': np.arange(13) * 100 + 1000})


def test_trend_recovers_linear_series_and_models_use_same_test_cases():
    predictions = backtest(series())
    assert set(predictions.model) == set(MODELS)
    assert set(predictions.start_year) == {2008, 2009, 2010}
    trend = predictions.loc[predictions.model.eq('Linear trend')]
    np.testing.assert_allclose(trend.actual, trend.predicted)
    assert (predictions.train_last < predictions.start_year).all()
    naive = predictions.loc[predictions.model.eq('Last year')]
    np.testing.assert_allclose(naive.actual - naive.predicted, 100)
    assert metrics(predictions).predictions.eq(3).all()


def test_future_yield_cannot_change_earlier_predictions():
    original = backtest(series())
    modified = series()
    modified.loc[modified.start_year.ge(2009), 'yield_kg_ha'] = 1e9
    changed = backtest(modified)
    pd.testing.assert_frame_equal(original.loc[original.start_year.eq(2008)].reset_index(drop=True),
                                  changed.loc[changed.start_year.eq(2008)].reset_index(drop=True))
    np.testing.assert_allclose(original.loc[original.start_year.eq(2010), 'predicted'],
                               backtest(series().assign(yield_kg_ha=lambda df: df.yield_kg_ha.where(
                                   df.start_year.ne(2010), 1e9))).loc[lambda df: df.start_year.eq(2010), 'predicted'])


def test_missing_lags_and_boundary_breaks_do_not_get_bridged():
    assert backtest(series().loc[lambda df: df.start_year.ne(2007)]).empty
    assert backtest(series().assign(district_name='AMRITSAR')).empty
    assert not backtest(series().assign(district_name='AMRITSAR'), respect_boundaries=False).empty
    with pytest.raises(ValueError, match='one crop'):
        backtest(pd.concat([series(), series().assign(crop_id=36)]))


def test_saved_evaluation_has_predictions_and_is_idempotent(tmp_path):
    path = tmp_path / 'models.sqlite'
    load = import_snapshot(path)
    records = read_snapshot(path)[0].loc[lambda df: df.crop_name.eq('Rice')]
    predictions = backtest(records)
    run_id = save_evaluation(predictions, records, load['load_id'], 'Rice', {'respect_boundaries': True}, path)
    assert save_evaluation(predictions, records, load['load_id'], 'Rice', {'respect_boundaries': True}, path) == run_id
    assert len(saved_evaluations(path)) == 1
    run, stored = read_evaluation(run_id, path)
    config = json.loads(run['config_json'])
    replay = backtest(pd.DataFrame(config['observations']), config['respect_boundaries'])
    pd.testing.assert_frame_equal(stored.reset_index(drop=True), predictions.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(replay, predictions, check_dtype=False)
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            assert connection.scalar(select(func.count()).select_from(db.model_predictions)) == len(predictions)
    finally:
        engine.dispose()
