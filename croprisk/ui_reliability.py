"""Streamlit review interface; data and decisions live in SQLite."""
import json
import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from croprisk.reliability import save_review


def render_reliability(records, flags, history, crop, path):
    st.subheader('Data reliability review')
    st.caption('A flag is a reason to investigate, not proof of a bad measurement. '
               'Boundary events and unexplained measurement changes are treated separately. '
               'One suspicious value can flag both the initial jump and the following reversal.')
    scoped = flags.loc[flags.crop_name.eq(crop)]
    columns = st.columns(3)
    columns[0].metric('Flagged observations', len(scoped))
    columns[1].metric('Awaiting review', int(scoped.status.eq('Needs review').sum()))
    columns[2].metric('Excluded by review', int(scoped.status.eq('Exclude from analysis').sum()))
    st.dataframe(scoped[['district_name', 'start_year', 'kind', 'status', 'explanation']],
                 hide_index=True, width='stretch')
    if scoped.empty:
        st.info('No checks were triggered for this crop. This is not a guarantee of accuracy.')
        return

    choices = scoped.set_index('flag_key')
    key = st.selectbox('Observation to review', list(choices.index), format_func=lambda value:
        f"{choices.loc[value, 'district_name']} · {int(choices.loc[value, 'start_year'])}–"
        f"{str(int(choices.loc[value, 'start_year']) + 1)[-2:]} · {choices.loc[value, 'kind']}")
    flag = choices.loc[key]
    st.write(flag.explanation)
    if pd.notna(flag.evidence_url):
        st.markdown(f'[Boundary evidence]({flag.evidence_url})')
    st.caption(f'Source row ID: {int(flag.source_row_number)} · Snapshot load: {int(flag.load_id)} · Rule: {flag.rule}')
    st.json(json.loads(flag.record_json), expanded=False)
    allowed = ['Needs review', 'Acknowledged'] if flag.kind == 'Boundary change' else [
        'Needs review', 'Keep reported value', 'Exclude from analysis']
    with st.form(f'review-{key}'):
        status = st.selectbox('Review decision', allowed, index=allowed.index(flag.status))
        note = st.text_area('Reason / evidence', max_chars=2000)
        reviewer = st.text_input('Reviewer name', value='Local reviewer', max_chars=80)
        submitted = st.form_submit_button('Save review')
    if submitted:
        try:
            save_review(key, status, note, reviewer, int(flag.review_id), path)
        except (ValueError, SQLAlchemyError) as error:
            st.error(str(error))
        else:
            st.session_state['review_saved'] = 'Review saved. The source measurement is unchanged.'
            st.rerun()
    if message := st.session_state.pop('review_saved', None):
        st.success(message)
    st.caption('Reviewer names are local labels, not authenticated identities. Decisions are append-only; '
               'a later decision supersedes an earlier one. Boundary acknowledgement does not make geography comparable.')
    st.markdown('**Review history for this observation**')
    st.dataframe(history.loc[history.flag_key.eq(key)] if not history.empty else history,
                 hide_index=True, width='stretch')
    st.download_button('Download reliability flags', scoped.to_csv(index=False), 'reliability_flags.csv', 'text/csv')
