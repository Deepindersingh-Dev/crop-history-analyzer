"""Working local CropRisk entry point: streamlit run app.py."""
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from croprisk.basic_analytics import MIN_YEARS, summarize_yields, fit_yield_trend
from croprisk.ingest import CROP_SEASONS
from croprisk.database import database_path
from croprisk.storage import ensure_database, import_snapshot, read_snapshot
from croprisk.reliability import (ensure_flags, read_flags, apply_review_policy,
                                 current_boundary_period)
from croprisk.ui_reliability import render_reliability
from croprisk.ui_forecast import render_forecast

import streamlit as st

st.set_page_config(
    page_title="CropTrend Explorer",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F5EF;
    color: #26382D;
}

/* Content spacing */
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #26382D;
    border-right: 1px solid #344638;
}

[data-testid="stSidebar"] * {
    color: #F5F5EF;
}

/* Headings */
h1, h2, h3 {
    color: #26382D !important;
    font-weight: 600 !important;
}

/* Body text */
p, label {
    color: #647067;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E7DE;
    border-radius: 8px;
    padding: 18px;
    box-shadow: none;
}

[data-testid="stMetricValue"] {
    color: #557C55 !important;
    font-weight: 650;
}

/* Buttons */
.stButton > button {
    background-color: #557C55;
    color: white;
    border: 1px solid #557C55;
    border-radius: 5px;
}

.stButton > button:hover {
    background-color: #3F6243;
    color: white;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stDateInput input {
    background-color: white;
    color: #26382D;
    border-radius: 5px;
    border: 1px solid #DCE2D8;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E3E7DE;
    border-radius: 6px;
}

/* Dividers */
hr {
    border-color: #E3E7DE;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: white;
    border: 1px solid #E3E7DE;
    border-radius: 6px;
}

/* Hide default footer */
footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



@st.cache_data
def database_snapshot(path, modified_ns):
    return read_snapshot(path)


@st.cache_data
def risk_summary(records):
    return summarize_yields(records)


st.title("CropTrend Explorer")
st.caption("Punjab · Wheat (Rabi) and Rice (Kharif) · 1998–99 to 2010–11")
try:
    path = database_path()
    ensure_database(path)
    records, quality, history = database_snapshot(str(path), path.stat().st_mtime_ns)
    if records.empty:
        raise ValueError("The snapshot has no Punjab crop observations")
    load_id = int(history.iloc[0].load_id)
    ensure_flags(records, load_id, path)
    flags, review_history = read_flags(load_id, path)
except (OSError, ValueError, KeyError, SQLAlchemyError) as error:
    st.error(f"Could not load the SQLite snapshot: {error}")
    st.stop()

with st.sidebar:
    st.header("Punjab crops")
    state = "PUNJAB"
    crop = st.selectbox("Crop", list(CROP_SEASONS))
    season = CROP_SEASONS[crop]
    st.caption(f"Season: {season}")
    selected = records[records.crop_name == crop]
    if selected.empty:
        st.error(f"No Punjab {crop} observations are available.")
        st.stop()
    districts = sorted(selected.district_name.unique())
    district = st.selectbox("District", districts)
    st.markdown('**Analysis policy**')
    respect_boundaries = st.checkbox('Respect boundary changes', value=True)
    exclude_pending = st.checkbox('Exclude unreviewed measurement flags', value=False)
    st.caption('Explicit review exclusions always apply. The optional exclusion is a sensitivity check, '
               'not a claim that flagged values are wrong. Explorer values remain as reported.')
    if st.button("Reload source files"):
        try:
            import_snapshot(path)
        except (OSError, ValueError, KeyError, SQLAlchemyError) as error:
            st.error(f"Reload failed; the previous database snapshot is preserved: {error}")
        else:
            st.cache_data.clear()
            st.rerun()
    st.caption("Punjab rice and wheat observations stored in SQLite.")

analysed = apply_review_policy(selected, flags, exclude_pending)
comparable = current_boundary_period(analysed) if respect_boundaries else analysed

yield_tab, explorer_tab, reliability_tab, forecast_tab, quality_tab = st.tabs([
    "Yield variability", "Crop explorer", "Data reliability", "Regression lab", "Data quality"
])
with yield_tab:
    st.subheader(f"{state} · {crop} · {season}")
    st.caption("Each district is analysed separately. The analysis policy controls review exclusions and boundary periods.")
    if respect_boundaries:
        st.info('Amritsar, Rupnagar and Sangrur use their latest recorded boundary period. '
                'They may have insufficient years for a stability rating. Their earlier observations remain in the explorer.')
    if selected.production_unit_status.ne("ASSUMED_TONNES").any():
        st.warning("This crop's production unit needs verification. Yield indicators are withheld.")
    summary = risk_summary(comparable)
    st.dataframe(summary[["district_name", "years", "mean_yield_kg_ha", "detrended_cv_pct",
                          "downside_pct", "worst_anomaly_pct", "status"]]
                 .sort_values("downside_pct", ascending=False, na_position="last"),
                 hide_index=True, width="stretch")
    chart_data = summary.dropna(subset=["detrended_cv_pct"])
    if not chart_data.empty:
        st.plotly_chart(px.bar(chart_data.sort_values("detrended_cv_pct", ascending=False),
                              x="district_name", y="detrended_cv_pct",
                              labels={"district_name": "District", "detrended_cv_pct": "Detrended variability (%)"}),
                        width="stretch")
    else:
        st.info(f"No district has {MIN_YEARS} usable yearly yields for these filters.")
    st.download_button("Download yield indicators", summary.to_csv(index=False), "yield_indicators.csv", "text/csv")
    st.markdown('**Selected district: reported versus analysis policy**')
    raw_summary = risk_summary(selected)
    comparison_rows = []
    for label, frame in [('All reported years', raw_summary), ('Analysis policy', summary)]:
        row = frame.loc[frame.district_name.eq(district)].copy()
        row['basis'] = label
        comparison_rows.append(row)
    st.dataframe(pd.concat(comparison_rows)[['basis', 'years', 'detrended_cv_pct', 'downside_pct', 'status']],
                 hide_index=True, width='stretch')
    with st.expander("How these indicators work"):
        st.write("At least 10 distinct years with positive yield and area are required. Yield is converted "
                 "from tonnes/ha to kg/ha for crops whose units are assumed tonnes in the source metadata. "
                 "A linear trend is fitted separately to each state/district/crop/season series. "
                 "Detrended variability is residual standard deviation (n−2 degrees of freedom) divided by mean yield × 100. "
                 "Downside is the percentage of years more than 15% below that trend. "
                 "Project-defined labels: Low <10%, Medium ≥10%, High ≥30%, Critical ≥50% downside frequency. "
                 "These describe the historical sample; they are not forecasts or official risk ratings.")

with explorer_tab:
    st.subheader(f"{district} · {crop} · {season}")
    series = selected[selected.district_name == district].sort_values("start_year")
    available = sorted(series.start_year.unique().tolist())
    year_range = st.select_slider("Years", options=available, value=(available[0], available[-1]))
    series = series[series.start_year.between(*year_range)]
    metrics = {"Yield (kg/ha)": "yield_kg_ha", "Area (ha)": "area_hectares",
               "Production (tonnes, assumed)": "production_tonnes"}
    metric = st.selectbox("Trend measurement", list(metrics))
    # Explicit empty years prevent the line from bridging excluded observations.
    chart_series = series.set_index("start_year").reindex(range(year_range[0], year_range[1] + 1)).reset_index()
    figure = px.line(chart_series, x="start_year", y=metrics[metric], markers=True,
                     labels={"start_year": "Year", metrics[metric]: metric})
    if metric == 'Yield (kg/ha)':
        figure.data[0].name = 'Reported yield'
        figure.data[0].showlegend = True
        show_trend = st.checkbox('Show regression trend', value=True)
        fit_records = comparable.loc[comparable.district_name.eq(district)
                                     & comparable.start_year.between(*year_range)]
        fit = fit_yield_trend(fit_records)
        if show_trend:
            if fit is None:
                usable = int(fit_records.yield_kg_ha.gt(0).sum())
                st.info(f'Regression trend unavailable: {usable} usable years remain in the selected range '
                        f'under the analysis policy; at least {MIN_YEARS} are required. '
                        'Amritsar, Rupnagar and Sangrur have short histories after their boundary changes. '
                        'Try Ludhiana with the full year range to see a fitted line.')
            else:
                figure.add_scatter(x=fit['fitted'].start_year, y=fit['fitted']['Fitted trend'],
                                   mode='lines', name='Regression trend',
                                   line=dict(color='#39b882', dash='dash', width=3))
                st.caption(f"Regression slope: {fit['slope']:+,.1f} kg/ha per year across {fit['years']} usable years. "
                           'The dashed line describes the historical trend; it is not a future forecast.')
        st.caption('Reported values stay visible. The regression fit uses the selected year range, review decisions, '
                   'and boundary policy. Forecast comparisons are on the Regression lab tab.')
    notes = flags.loc[flags.crop_name.eq(crop) & flags.district_name.eq(district)
                      & flags.start_year.between(*year_range)]
    for _, flag in notes.iterrows():
        figure.add_vline(x=int(flag.start_year), line_dash='dot', line_color='#c87925',
                         annotation_text='Boundary' if flag.kind == 'Boundary change' else 'Review',
                         annotation_position='top left')
    st.plotly_chart(figure, width="stretch")
    for _, flag in notes.iterrows():
        with st.expander(f'{int(flag.start_year)} · {flag.kind} · {flag.status}'):
            st.write(flag.explanation)
            if pd.notna(flag.evidence_url):
                st.markdown(f'[Boundary evidence]({flag.evidence_url})')
            if flag.note:
                st.write(f'Reviewer note: {flag.note}')
            st.caption(f'Source row ID: {int(flag.source_row_number)}. Review on the Data reliability tab.')
    st.caption("Missing or excluded yields are never filled. Seasons are never added together.")
    columns = ["agricultural_year", "area_hectares", "production_tonnes", "yield_kg_ha", "production_unit_status"]
    st.dataframe(series[columns], hide_index=True, width="stretch")
    st.download_button("Download crop observations", series.to_csv(index=False), "crop_observations.csv", "text/csv")

with reliability_tab:
    render_reliability(records, flags, review_history, crop, path)

with forecast_tab:
    render_forecast(selected, analysed, crop, district, respect_boundaries, exclude_pending, flags, load_id, path)

with quality_tab:
    st.subheader("Punjab rice and wheat snapshot checks")
    st.table(pd.DataFrame(quality.items(), columns=["Check", "Count"]))
    st.write("Identical repeated measurements are collapsed. All remaining conflicting observations for the same "
             "state/district/crop/season/year are excluded pending review. Missing or nonpositive yields and crops "
             "marked CHECK_UNIT are withheld from yield calculations. Missing data is never replaced with zero.")
    st.caption(f"Retained crop coverage: {len(records):,} observations, {records.district_id.nunique()} historical districts, "
               f"{records.crop_id.nunique()} crops, {records.start_year.nunique()} years. "
               "All counts apply to Punjab only.")
    st.subheader("Database load history")
    st.dataframe(history, hide_index=True, width="stretch")
    st.caption("Successful loads are committed atomically. Unchanged source files do not create another load. "
               "The source SHA-256 identifies the imported crop snapshot.")
