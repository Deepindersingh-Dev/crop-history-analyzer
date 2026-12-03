"""Historical model comparison, sensitivity, and persistence UI."""
import pandas as pd
import json
import plotly.express as px
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from croprisk.forecasting import backtest, metrics, save_evaluation, saved_evaluations, read_evaluation
from croprisk.reliability import current_boundary_period
from croprisk.basic_analytics import fit_yield_trend


@st.cache_data
def evaluate(records, respect_boundaries):
    return backtest(records, respect_boundaries)


def render_forecast(raw, analysed, crop, district, respect_boundaries, exclude_pending, flags, load_id, path):
    st.subheader('Historical regression lab')
    st.info('This evaluates predictions inside 1998–2011, not forecasts for 2026 or later. '
            'There are only three possible test years after ten training years. District errors in the same year are correlated.')
    st.caption('Each model predicts the same eligible district-years using earlier years only. '
               'Rice and wheat are fitted separately. Ridge uses district indicators, year, previous yield, '
               'and the previous three-year mean. Numeric inputs are scaled on training data only; alpha is fixed at 1. '
               'Current-year production and area are not model inputs.')
    predictions = evaluate(analysed, respect_boundaries)
    scores = metrics(predictions)
    if scores.empty:
        st.warning('Not enough comparable history for evaluation under this policy. '
                   'Ten usable training years and three consecutive lag years are required.')
    else:
        st.dataframe(scores.sort_values('MAE_kg_ha'), hide_index=True, width='stretch')
        st.caption('MAE = average absolute error; RMSE gives larger errors more weight. Both are in kg/ha; lower is better. '
                   'Scores compare forecasting methods, not agricultural risk categories. Predictions are clipped at zero.')
        st.markdown('**Sensitivity to measurement review**')
        pairs = evaluate(raw, respect_boundaries).merge(predictions,
                    on=['model', 'district_name', 'start_year'], suffixes=('_reported', '_policy'))
        comparison = []
        for model, group in pairs.groupby('model'):
            comparison.append(dict(model=model, common_predictions=len(group),
                reported_MAE=float((group.predicted_reported - group.actual_reported).abs().mean()),
                policy_MAE=float((group.predicted_policy - group.actual_policy).abs().mean())))
        st.dataframe(pd.DataFrame(comparison), hide_index=True, width='stretch')
        st.caption('This sensitivity comparison uses only district-years available under BOTH policies. '
                   'Reported includes all usable source measurements; policy uses review exclusions and the sidebar sensitivity option. '
                   'Both use the same boundary setting. The main scores above use all eligible policy cases. '
                   'Review-based exclusions are a retrospective sensitivity analysis, not evidence of prospective accuracy.')
        local = predictions.loc[predictions.district_name.eq(district)]
        if local.empty:
            st.warning(f'{district}: no eligible test years under the current policy. A boundary break can leave fewer than ten training years.')
        else:
            actual = local[['start_year', 'actual']].drop_duplicates().rename(columns={'actual': 'yield'})
            actual['series'] = 'Observed'
            lines = local[['start_year', 'predicted', 'model']].rename(columns={'predicted': 'yield', 'model': 'series'})
            st.plotly_chart(px.line(pd.concat([actual, lines]), x='start_year', y='yield', color='series',
                                   markers=True, labels={'yield': 'Yield (kg/ha)', 'start_year': 'Test year'}), width='stretch')
            st.dataframe(local, hide_index=True, width='stretch')
        st.download_button('Download backtest predictions', predictions.to_csv(index=False), 'historical_predictions.csv', 'text/csv')
        if st.button('Save evaluation to SQLite'):
            config = dict(respect_boundaries=respect_boundaries, exclude_pending=exclude_pending,
                          reviews=flags[['flag_key', 'status', 'review_id']].to_dict('records'))
            try:
                run_id = save_evaluation(predictions, analysed, load_id, crop, config, path)
            except (ValueError, SQLAlchemyError) as error:
                st.error(f'Could not save evaluation: {error}')
            else:
                st.success(f'Evaluation #{run_id} saved with its predictions and review configuration.')
    with st.expander('Saved model runs'):
        saved = saved_evaluations(path)
        st.dataframe(saved.drop(columns=['config_json', 'run_key']), hide_index=True, width='stretch')
        if not saved.empty:
            selected_run = st.selectbox('Saved evaluation', saved.run_id.tolist())
            run, stored = read_evaluation(selected_run, path)
            config = json.loads(run['config_json'])
            st.caption(f"{run['crop_name']} · source load {run['load_id']} · saved {run['created_at']} (UTC). "
                       'These are stored results; changing the current analysis policy does not modify this run.')
            st.json({key: value for key, value in config.items() if key not in {'observations', 'reviews'}}, expanded=False)
            st.dataframe(metrics(stored), hide_index=True, width='stretch')
            st.download_button('Download saved predictions', stored.to_csv(index=False), 'saved_predictions.csv', 'text/csv')
    with st.expander('Historical trend and regression equation', expanded=True):
        st.write('Linear trend fits yield = intercept + slope × year for each district. '
                 'Ridge fits a pooled linear model across districts, penalizing large coefficients. '
                 'The penalty reduces unstable fits from overlapping inputs; it does not guarantee better forecasts. '
                 'The winner is determined by held-out errors, not by how closely the model fits training data. '
                 'No calibrated prediction intervals or future failure probabilities are claimed.')
        period = current_boundary_period(analysed) if respect_boundaries else analysed
        series = period.loc[period.district_name.eq(district)].dropna(subset=['yield_kg_ha']).sort_values('start_year')
        fit = fit_yield_trend(series)
        if fit is not None:
            st.write(f"{district}: fitted yield = {fit['intercept']:,.1f} + ({fit['slope']:+,.1f}) × (year − {fit['center']:.1f}) kg/ha. "
                     f"The slope describes a change of {fit['slope']:+,.1f} kg/ha per year over {fit['years']} observations.")
            fitted = series[['start_year', 'yield_kg_ha']].rename(columns={'yield_kg_ha': 'Observed'})
            fitted = fitted.merge(fit['fitted'], on='start_year', validate='one_to_one')
            st.plotly_chart(px.line(fitted, x='start_year', y=['Observed', 'Fitted trend'], markers=True,
                                   labels={'value': 'Yield (kg/ha)', 'start_year': 'Year'}), width='stretch')
            st.caption('This descriptive fit uses the full selected historical period. It is separate from the held-out evaluation above.')
        else:
            st.caption('Fewer than ten usable years remain for this district; no trend equation is presented under this policy.')
