"""Explainable, past-only measurement checks and append-only review decisions."""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert

from croprisk import database as db

RULE_VERSION = 'area-change-25pct-v1'
BOUNDARIES = [
    dict(event_key='amritsar-2006', district_name='AMRITSAR', first_affected_year=2006,
         event_date='2006-06-16', explanation='Tarn Taran was separated from Amritsar in June 2006. '
         'The CSV area/production break in 2006–07 aligns with this change. Attribution is an inference; '
         'do not interpret the drop as lost farmland or compare the two geographies as identical.',
         evidence_url='https://rbi.org.in/Scripts/BS_CircularIndexDisplay.aspx?Id=3048'),
    dict(event_key='ropar-2006', district_name='ROPAR(RUPNAGAR)', first_affected_year=2006,
         event_date='2006-04-14', explanation='Parts of Rupnagar were transferred to the new S.A.S. Nagar '
         'district in April 2006. The CSV break in 2006–07 aligns with the change; its exact contribution '
         'to the measurement is unverified.', evidence_url='https://rupnagar.nic.in/about-district/'),
    dict(event_key='sangrur-2007', district_name='SANGRUR', first_affected_year=2007,
         event_date='2006-11-19', explanation='Barnala separated from Sangrur in November 2006. '
         'The CSV area break appears in 2007–08; that reporting-year attribution is inferred from '
         'the observations, not specified by the boundary source.',
         evidence_url='https://barnala.dcourts.gov.in/about-department/history/'),
]


def detect_flags(records, load_id):
    flags = []
    for _, group in records.groupby(['district_id', 'crop_id', 'season_id']):
        group = group.sort_values('start_year')
        previous = None
        for _, row in group.iterrows():
            event = next((event for event in BOUNDARIES if event['district_name'] == row.district_name
                          and event['first_affected_year'] == row.start_year), None)
            kind, rule, explanation, url = None, None, None, None
            if event:
                kind, rule = 'Boundary change', event['event_key']
                explanation, url = event['explanation'], event['evidence_url']
            elif (previous is not None and row.start_year == previous.start_year + 1
                  and pd.notna(row.area_hectares) and previous.area_hectares > 0):
                change = (row.area_hectares / previous.area_hectares - 1) * 100
                if abs(change) > 25:
                    kind, rule = 'Measurement check', RULE_VERSION
                    explanation = (f'Reported area changed from {previous.area_hectares:,.0f} to '
                                   f'{row.area_hectares:,.0f} ha ({change:+.1f}%) in one year. '
                                   'This exceeds the project screening threshold of 25%. '
                                   'It may be a genuine change or a source error; the cause is unverified. '
                                   'Check area and production together before interpreting yield.')
            if kind:
                key = hashlib.sha256(f'{load_id}:{row.source_row_number}:{rule}'.encode()).hexdigest()
                flags.append(dict(flag_key=key, load_id=int(load_id),
                    source_row_number=int(row.source_row_number), kind=kind,
                    district_name=row.district_name, crop_name=row.crop_name,
                    start_year=int(row.start_year), rule=rule, explanation=explanation,
                    evidence_url=url, record_json=json.dumps({
                        field: None if pd.isna(row[field]) else float(row[field])
                        for field in ['area_hectares', 'production_tonnes', 'yield_kg_ha']})))
            previous = row
    return flags


def ensure_flags(records, load_id, path=None):
    engine = db.get_engine(path)
    try:
        db.metadata.create_all(engine)
        with engine.begin() as connection:
            for event in BOUNDARIES:
                connection.execute(insert(db.boundary_events).values(**event).on_conflict_do_nothing())
            scanned = connection.execute(select(db.reliability_scans).where(
                db.reliability_scans.c.load_id == int(load_id),
                db.reliability_scans.c.rule_version == RULE_VERSION)).first()
            if scanned:
                return
            flags = detect_flags(records, load_id)
            if flags:
                connection.execute(insert(db.reliability_flags).on_conflict_do_nothing(), flags)
            connection.execute(insert(db.reliability_scans).values(
                load_id=int(load_id), rule_version=RULE_VERSION).on_conflict_do_nothing())
    finally:
        engine.dispose()


def read_flags(load_id, path=None):
    engine = db.get_engine(path)
    try:
        with engine.connect() as connection:
            flags = pd.read_sql(select(db.reliability_flags).where(
                db.reliability_flags.c.load_id == int(load_id)), connection)
            history = pd.read_sql(select(db.reviews).join(db.reliability_flags).where(
                db.reliability_flags.c.load_id == int(load_id)).order_by(db.reviews.c.review_id), connection)
        flags['status'] = 'Needs review'
        flags['review_id'] = 0
        flags['note'] = ''
        if not history.empty:
            latest = history.drop_duplicates('flag_key', keep='last').set_index('flag_key')
            for column in ['status', 'review_id', 'note']:
                flags[column] = flags.flag_key.map(latest[column]).fillna(
                    0 if column == 'review_id' else 'Needs review' if column == 'status' else '')
        return flags.sort_values(['district_name', 'crop_name', 'start_year']), history
    finally:
        engine.dispose()


def save_review(flag_key, status, note, reviewer, expected_revision=0, path=None):
    note, reviewer = note.strip(), reviewer.strip()
    if not note or len(note) > 2000 or not reviewer or len(reviewer) > 80:
        raise ValueError('Provide a review note (1–2000 characters) and reviewer name (1–80 characters).')
    engine = db.get_engine(path)
    try:
        with engine.begin() as connection:
            flag = connection.execute(select(db.reliability_flags).where(
                db.reliability_flags.c.flag_key == flag_key)).mappings().first()
            if flag is None:
                raise ValueError('Flag no longer exists; refresh the page.')
            allowed = ['Needs review', 'Acknowledged'] if flag['kind'] == 'Boundary change' else [
                'Needs review', 'Keep reported value', 'Exclude from analysis']
            if status not in allowed:
                raise ValueError('This decision is not valid for the selected flag type.')
            latest = connection.execute(select(db.reviews.c.review_id).where(db.reviews.c.flag_key == flag_key)
                                        .order_by(db.reviews.c.review_id.desc()).limit(1)).scalar() or 0
            if latest != expected_revision:
                raise ValueError('Another review was saved. Refresh before submitting your decision.')
            connection.execute(db.reviews.insert().values(flag_key=flag_key, status=status,
                note=note, reviewer=reviewer, created_at=datetime.now(timezone.utc).isoformat()))
    finally:
        engine.dispose()


def apply_review_policy(records, flags, exclude_pending=False):
    """Review exclusions affect analysis only. Boundary flags never remove a row."""
    if flags.empty:
        return records.copy()
    measurements = flags[flags.kind == 'Measurement check']
    excluded = measurements.status == 'Exclude from analysis'
    if exclude_pending:
        excluded |= measurements.status == 'Needs review'
    return records.loc[~records.source_row_number.isin(measurements.loc[excluded, 'source_row_number'])].copy()


def current_boundary_period(records):
    result = records.copy()
    for event in BOUNDARIES:
        result = result.loc[~(result.district_name.eq(event['district_name'])
                              & result.start_year.lt(event['first_affected_year']))]
    return result
