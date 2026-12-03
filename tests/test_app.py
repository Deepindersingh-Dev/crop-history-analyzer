"""Exercise the real Streamlit application and linked filters."""
from pathlib import Path
import json
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app.py'


def select(app, label):
    return next(widget for widget in app.selectbox if widget.label == label)


def test_dashboard_loads_and_filters_real_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv('CROPRISK_DB_PATH', str(tmp_path / 'app.sqlite'))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        'Yield variability', 'Crop explorer', 'Data reliability', 'Regression lab',
        'Data quality']
    labels = {widget.label for widget in app.selectbox}
    assert labels.isdisjoint({'State', 'Season', 'Rainfall state', 'Rainfall district'})
    assert select(app, 'Crop').options == ['Wheat', 'Rice']
    assert select(app, 'Crop').value == 'Wheat'
    assert 'PUNJAB · Wheat · Rabi' == app.subheader[0].value
    table = app.dataframe[0].value
    assert not table.empty
    assert table.years.max() >= 10
    select(app, 'Crop').select('Rice').run()
    assert not app.exception
    assert 'PUNJAB · Rice · Kharif' == app.subheader[0].value
    assert len(select(app, 'District').options) == 17
    select(app, 'District').select('LUDHIANA').run()
    assert not app.exception
    assert 'LUDHIANA · Rice · Kharif' == app.subheader[1].value
    assert any(trace.get('name') == 'Regression trend'
               for chart in app.get('plotly_chart') for trace in json.loads(chart.proto.spec)['data'])
    select(app, 'Crop').select('Wheat').run()
    assert not app.exception
    assert app.dataframe[0].value.years.max() == 13
    assert app.dataframe[0].value.loc[lambda df: df.district_name.eq('AMRITSAR'), 'status'].iloc[0] == 'Insufficient data'
    assert app.dataframe[-1].value.iloc[0].crop_rows == 442
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe[-1].value) == 1


def test_review_and_regression_workflow_persists_to_sqlite(tmp_path, monkeypatch):
    from croprisk.reliability import read_flags
    from croprisk.storage import read_snapshot
    from croprisk.forecasting import saved_evaluations
    path = tmp_path / 'features.sqlite'
    monkeypatch.setenv('CROPRISK_DB_PATH', str(path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    flags, _ = read_flags(1, path)
    flag = flags.loc[flags.district_name.eq('MOGA') & flags.crop_name.eq('Wheat') & flags.start_year.eq(2008)].iloc[0]
    select(app, 'District').select('MOGA').run()
    select(app, 'Observation to review').select(flag.flag_key).run()
    select(app, 'Review decision').select('Exclude from analysis')
    app.text_area[0].input('Area needs verification; exclude only for sensitivity analysis')
    next(button for button in app.button if button.label == 'Save review').click().run()
    assert not app.exception
    flags, history = read_flags(1, path)
    assert history.iloc[-1].status == 'Exclude from analysis'
    assert flags.loc[flags.flag_key.eq(flag.flag_key)].iloc[0].status == 'Exclude from analysis'
    assert len(read_snapshot(path)[0]) == 442
    next(button for button in app.button if button.label == 'Save evaluation to SQLite').click().run()
    assert not app.exception
    assert len(saved_evaluations(path)) == 1
    assert any('saved with its predictions' in message.value for message in app.success)
