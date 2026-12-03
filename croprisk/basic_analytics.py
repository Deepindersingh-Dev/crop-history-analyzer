"""Historical yield indicators per state/district/crop/season."""
import numpy as np
import pandas as pd

SERIES = ["state_id", "district_id", "crop_id", "season_id"]
LABELS = ["state_name", "district_name", "crop_name", "season_name"]
MIN_YEARS = 10


def fit_yield_trend(records):
    """Descriptive OLS fit for one district/crop, using only supplied observations."""
    valid = records.dropna(subset=['yield_kg_ha']).loc[lambda frame: frame.yield_kg_ha.gt(0)].sort_values('start_year')
    if valid.start_year.duplicated().any():
        raise ValueError('Trend fitting requires one observation per year')
    if len(valid) < MIN_YEARS:
        return None
    x, y = valid.start_year.to_numpy(float), valid.yield_kg_ha.to_numpy(float)
    slope, intercept = np.polyfit(x - x.mean(), y, 1)
    return dict(slope=float(slope), intercept=float(intercept), center=float(x.mean()), years=len(valid),
                fitted=pd.DataFrame({'start_year': x, 'Fitted trend': slope * (x - x.mean()) + intercept}))


def summarize_yields(records):
    """OLS detrending. Downside means yield >15% below its fitted trend.

    CV = residual sample SD (n-2 degrees of freedom) / mean yield * 100.
    A nonpositive fitted yield invalidates percentage anomaly calculations.
    """
    results = []
    for _, group in records.groupby(SERIES, sort=True):
        if group["start_year"].duplicated().any():
            raise ValueError("Conflicting yearly observations must be resolved before analysis")
        row = group.iloc[0][SERIES + LABELS].to_dict()
        valid = group.dropna(subset=["yield_kg_ha"]).sort_values("start_year")
        valid = valid[valid["yield_kg_ha"].gt(0)]
        n = len(valid)
        row.update(years=n, mean_yield_kg_ha=valid["yield_kg_ha"].mean(),
                   trend_kg_ha_year=np.nan, detrended_cv_pct=np.nan,
                   downside_pct=np.nan, worst_anomaly_pct=np.nan,
                   status="Insufficient data")
        if n >= MIN_YEARS:
            x = valid["start_year"].to_numpy(dtype=float)
            x = x - x.mean()
            y = valid["yield_kg_ha"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope * x + intercept
            row.update(trend_kg_ha_year=slope,
                       detrended_cv_pct=np.std(y - fitted, ddof=2) / y.mean() * 100)
            if (fitted > 0).all():
                anomaly = (y - fitted) / fitted * 100
                downside = float(np.mean(anomaly < -15) * 100)
                status = "Critical" if downside >= 50 else "High" if downside >= 30 else "Medium" if downside >= 10 else "Low"
                row.update(downside_pct=downside, worst_anomaly_pct=anomaly.min(), status=status)
            else:
                row["status"] = "Invalid fitted trend"
        results.append(row)
    return pd.DataFrame(results, columns=SERIES + LABELS + [
        "years", "mean_yield_kg_ha", "trend_kg_ha_year", "detrended_cv_pct",
        "downside_pct", "worst_anomaly_pct", "status",
    ])
