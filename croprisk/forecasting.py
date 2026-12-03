"""Past-only, expanding-window historical yield evaluation. No present-day forecast."""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select

from croprisk import database as db
from croprisk.reliability import BOUNDARIES

VERSION = 'historical-backtest-v1'
MIN_TRAIN_YEARS = 10
RIDGE_ALPHA = 1.0  # fixed in advance; not selected using the test years
MODELS = ['Last year', 'Three-year mean', 'Linear trend', 'Pooled Ridge']
COLUMNS = ['district_name', 'start_year', 'model', 'actual', 'predicted',
           'train_first', 'train_last', 'train_years']


def past_features(group, year):
    previous = group.set_index('start_year').yield_kg_ha
    years = [year - 3, year - 2, year - 1]
    if not all(value in previous.index for value in years):
        return None
    return [float(year), float(previous.loc[year - 1]), float(previous.loc[years].mean())]


def ridge_fit(samples):
    numeric = np.array([sample[1] for sample in samples])
    mean, scale = numeric.mean(axis=0), numeric.std(axis=0)
    scale[scale == 0] = 1
    districts = sorted({sample[0] for sample in samples})
    onehot = np.array([[float(sample[0] == name) for name in districts] for sample in samples])
    design = np.column_stack([np.ones(len(samples)), (numeric - mean) / scale, onehot])
    target = np.array([sample[2] for sample in samples])
    penalty = np.eye(design.shape[1]) * RIDGE_ALPHA
    penalty[0, 0] = 0  # no intercept penalty
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return coefficients, mean, scale, districts


def backtest(records, respect_boundaries=True):
    if records.crop_id.nunique() > 1:
        raise ValueError('Evaluate one crop at a time; rice and wheat models are separate.')
    valid = records.loc[records.yield_kg_ha.notna() & records.yield_kg_ha.gt(0)].copy()
    if valid.duplicated(['district_id', 'start_year']).any():
        raise ValueError('Duplicate yearly observations cannot be used for forecasting.')
    results = []
    for year in sorted(valid.start_year.unique()):
        train = valid.loc[valid.start_year < year].copy()
        if respect_boundaries:
            for event in BOUNDARIES:
                if year >= event['first_affected_year']:
                    train = train.loc[~(train.district_name.eq(event['district_name'])
                                      & train.start_year.lt(event['first_affected_year']))]
        samples = []
        for name, group in train.groupby('district_name'):
            for _, row in group.iterrows():
                features = past_features(group.loc[group.start_year < row.start_year], row.start_year)
                if features is not None:
                    samples.append((name, features, row.yield_kg_ha))
        # The first three years supply lag features, leaving seven supervised
        # examples even when a single district has ten training observations.
        if len(samples) < MIN_TRAIN_YEARS - 3:
            continue
        coefficients, mean, scale, district_names = ridge_fit(samples)
        for name, group in train.groupby('district_name'):
            group = group.sort_values('start_year')
            target = valid.loc[valid.district_name.eq(name) & valid.start_year.eq(year)]
            features = past_features(group, year)
            if len(group) < MIN_TRAIN_YEARS or target.empty or features is None:
                continue
            x, y = group.start_year.to_numpy(float), group.yield_kg_ha.to_numpy(float)
            slope, intercept = np.polyfit(x - x.mean(), y, 1)
            vector = np.r_[1, (np.array(features) - mean) / scale,
                           [float(name == district) for district in district_names]]
            guesses = [y[-1], features[2], slope * (year - x.mean()) + intercept,
                       float(vector @ coefficients)]
            for model, prediction in zip(MODELS, guesses):
                results.append(dict(district_name=name, start_year=int(year), model=model,
                    actual=float(target.iloc[0].yield_kg_ha), predicted=max(0.0, float(prediction)),
                    train_first=int(x.min()), train_last=int(x.max()), train_years=len(group)))
    return pd.DataFrame(results, columns=COLUMNS)


def metrics(predictions):
    rows = []
    for model, group in predictions.groupby('model'):
        error = group.predicted - group.actual
        rows.append(dict(model=model, predictions=len(group), test_years=group.start_year.nunique(),
                         MAE_kg_ha=float(error.abs().mean()), RMSE_kg_ha=float(np.sqrt((error ** 2).mean()))))
    return pd.DataFrame(rows, columns=['model', 'predictions', 'test_years', 'MAE_kg_ha', 'RMSE_kg_ha'])


def save_evaluation(predictions, records, load_id, crop_name, config, path=None):
    if predictions.empty:
        raise ValueError('There are no predictions to save.')
    inputs = records[['district_id', 'district_name', 'crop_id', 'start_year',
                      'yield_kg_ha', 'source_row_number']].sort_values(['district_id', 'start_year'])
    configuration = dict(config, version=VERSION, ridge_alpha=RIDGE_ALPHA,
                         minimum_training_years=MIN_TRAIN_YEARS,
                         observations=inputs.astype(object).where(inputs.notna(), None).to_dict('records'))
    config_json = json.dumps(configuration, sort_keys=True)
    digest = hashlib.sha256(f'{load_id}:{crop_name}:{config_json}'.encode())
    digest.update(records.sort_values(['district_id', 'start_year']).to_csv(index=False).encode())
    run_key = digest.hexdigest()
    engine = db.get_engine(path)
    try:
        with engine.begin() as connection:
            previous = connection.scalar(select(db.model_runs.c.run_id).where(db.model_runs.c.run_key == run_key))
            if previous:
                return previous
            result = connection.execute(db.model_runs.insert().values(run_key=run_key,
                load_id=int(load_id), crop_name=crop_name, config_json=config_json,
                created_at=datetime.now(timezone.utc).isoformat()))
            run_id = result.inserted_primary_key[0]
            connection.execute(db.model_predictions.insert(), [dict(row, run_id=run_id)
                                                               for row in predictions.to_dict('records')])
            return run_id
    finally:
        engine.dispose()


def saved_evaluations(path=None):
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            return pd.read_sql(select(db.model_runs).order_by(db.model_runs.c.run_id.desc()), connection)
    finally:
        engine.dispose()


def read_evaluation(run_id, path=None):
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            run = connection.execute(select(db.model_runs).where(db.model_runs.c.run_id == int(run_id))).mappings().first()
            if run is None:
                raise ValueError('Saved evaluation not found.')
            predictions = pd.read_sql(select(*[db.model_predictions.c[column] for column in COLUMNS])
                                      .where(db.model_predictions.c.run_id == int(run_id))
                                      .order_by(db.model_predictions.c.prediction_id), connection)
        return dict(run), predictions
    finally:
        engine.dispose()
