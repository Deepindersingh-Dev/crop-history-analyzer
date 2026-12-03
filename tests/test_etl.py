"""Bundled snapshot reconciliation; no external paths or database required."""
import pandas as pd
from croprisk.ingest import KEY, load_crop_data, prepare_crop_records


def test_conflicts_are_excluded_and_identical_measurements_collapse():
    base = dict(state_id=1, district_id=1, crop_id=1, season_id=1, year_id=1,
                area_hectares=1, production_tonnes=2, yield_tonnes_per_hectare=2,
                production_unit_status='ASSUMED_TONNES')
    frame = pd.DataFrame([base, base, dict(base, year_id=2),
                          dict(base, year_id=2, production_tonnes=3)])
    records, report = prepare_crop_records(frame)
    assert len(records) == 1
    assert records.iloc[0].yield_kg_ha == 2000
    assert report['Identical extra observations removed'] == 1
    assert report['Conflicting observations excluded'] == 2


def test_snapshot_reconciles_and_has_unique_keys():
    records, report = load_crop_data()
    assert report['Source crop rows'] == 442
    assert len(records) == 442
    assert set(records.state_name) == {'PUNJAB'}
    assert set(zip(records.crop_name, records.season_name)) == {('Wheat', 'Rabi'), ('Rice', 'Kharif')}
    assert records.district_id.nunique() == 17
    assert records.groupby(['district_id', 'crop_id']).start_year.nunique().eq(13).all()
    assert records.start_year.min() == 1998
    assert records.start_year.max() == 2010
    assert report['Source crop rows'] == (len(records) + report['Identical extra observations removed']
                                          + report['Conflicting observations excluded'])
    assert not records.duplicated(KEY).any()
    assert records.loc[records.production_unit_status == 'CHECK_UNIT', 'yield_kg_ha'].isna().all()
    assert not records.loc[records.yield_kg_ha.notna(), 'yield_kg_ha'].le(0).any()
