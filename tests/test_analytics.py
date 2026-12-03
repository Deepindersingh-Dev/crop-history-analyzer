"""Numerical and isolation checks for the supported local application."""
import numpy as np
import pandas as pd
import pytest
from croprisk.basic_analytics import summarize_yields, fit_yield_trend


def series(yields=None, **changes):
    yields = yields if yields is not None else [1000 + 100 * n for n in range(12)]
    frame = pd.DataFrame({
        'state_id': 1, 'district_id': 1, 'crop_id': 1, 'season_id': 1,
        'state_name': 'State', 'district_name': 'District',
        'crop_name': 'Rice', 'season_name': 'Kharif',
        'start_year': range(2000, 2000 + len(yields)), 'yield_kg_ha': yields,
    })
    for key, value in changes.items():
        frame[key] = value
    return frame


def test_linear_growth_is_not_instability():
    row = summarize_yields(series()).iloc[0]
    assert row.years == 12
    assert row.trend_kg_ha_year == pytest.approx(100)
    assert row.detrended_cv_pct == pytest.approx(0, abs=1e-10)
    assert row.downside_pct == 0
    assert row.status == 'Low'


def test_downside_uses_detrended_yield_not_yearly_decline():
    # Symmetric low years give zero trend slope: mean=900 and 20% of
    # observations are 44.44% below the trend.
    row = summarize_yields(series([500] + [1000] * 8 + [500])).iloc[0]
    assert row.downside_pct == 20
    assert row.worst_anomaly_pct == pytest.approx(-400 / 900 * 100)
    assert row.status == 'Medium'


def test_missing_yields_do_not_count_as_years():
    row = summarize_yields(series([1000] * 9 + [np.nan] * 3)).iloc[0]
    assert row.years == 9
    assert row.status == 'Insufficient data'
    assert pd.isna(row.downside_pct)


def test_states_and_seasons_are_separate_series():
    frame = pd.concat([series(), series(state_id=2), series(season_id=2)])
    result = summarize_yields(frame)
    assert len(result) == 3
    assert result.years.tolist() == [12, 12, 12]


def test_duplicate_year_is_rejected():
    with pytest.raises(ValueError, match='Conflicting yearly'):
        summarize_yields(pd.concat([series(), series().iloc[:1]]))


def test_visible_trend_uses_supplied_period_and_requires_ten_years():
    fit = fit_yield_trend(series())
    assert fit['slope'] == pytest.approx(100)
    np.testing.assert_allclose(fit['fitted']['Fitted trend'], series().yield_kg_ha)
    assert fit_yield_trend(series().iloc[:9]) is None
