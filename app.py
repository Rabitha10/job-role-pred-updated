from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Job Role Predictor', page_icon='', layout='wide')
st.markdown('''<style>
.block-container {max-width:1100px;padding-top:2rem;padding-bottom:3rem;}
[data-testid="stMetric"] {border:1px solid #8795a655;border-radius:12px;padding:16px;}
.stButton button,.stFormSubmitButton button {border-radius:8px;font-weight:600;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

st.title('Job Role Predictor')
st.caption('CAREER ANALYTICS  /  MACHINE LEARNING')
st.write('Explore which job role your selected skills, experience and company profile most closely match in the training dataset.')
st.info('Educational prototype: this tool predicts dataset labels, not personal career suitability or hiring outcomes.')

try:
    path = Path(__file__).resolve().parent / 'job_role_model_candidate.pkl'
    model = load_model(str(path), path.stat().st_mtime_ns)
    pre = model.named_steps['preprocess']
    classifier = model.named_steps['model']
    cat_cols = next(cols for name, _, cols in pre.transformers_ if name == 'category')
    encoder = pre.named_transformers_['category'].named_steps['encode']
    categories = dict(zip(cat_cols, encoder.categories_))
except Exception as exc:
    st.error('Unable to load the model. Check that job_role_model_candidate.pkl is beside app.py and that the installed scikit-learn version matches training.')
    with st.expander('Technical details'):
        st.code(str(exc))
    st.stop()


def choose(col, label, help_text):
    options = list(categories[col])
    return st.selectbox(label, options, format_func=str, help=help_text, key=col)

with st.sidebar:
    st.header('About the model')
    st.write(type(classifier).__name__)
    st.metric('Job role categories', len(model.classes_))
    st.caption('Tuned model • 15 job role categories')
    st.write('Maximum tree depth: 10 | Minimum leaf size: 10')
    st.caption('Candidate model test metrics were not supplied. Accuracy is not yet verified.')
    st.divider()
    st.subheader('How to use')
    st.markdown('1. Complete the profile.\n2. Select Predict job role.\n3. Review the results and limitations.\n4. Download your report.')

st.header('01 / Enter your profile')
with st.form('profile'):
    left, right = st.columns(2)
    with left:
        st.subheader('Job preferences')
        location = choose('Company Location', 'Preferred location', 'Choose a location available in the training data.')
        skills = choose('Required Skills', 'Technical skill combination', 'Select the closest existing skill combination. The current model was trained on complete skill strings.')
        experience = choose('Experience Level', 'Experience level', 'Select your experience range.')
        employment = choose('Employment Type', 'Employment type', 'Select your preferred employment arrangement.')
        wfh = choose('Work From Home Opportunity', 'Work arrangement', 'Select the available work-from-home option.')
        salary = st.number_input('Expected annual salary (LPA)', min_value=0.0, value=6.0, step=0.5, help='6 LPA means ₹600,000 per year.')
    with right:
        st.subheader('Company profile')
        st.caption('These company attributes are required by the existing model. They do not measure your personal skills.')
        benefits = choose('Allowances & Benefits', 'Benefits', 'Select the closest available benefits combination.')
        employees = st.number_input('Current employees', min_value=0, value=500, step=1)
        left_count = st.number_input('Employees who left', min_value=0, value=50, step=1, help='Historical employee departures, not your experience.')
        branches = st.number_input('Number of branches', min_value=0, value=4, step=1)
        rating = st.slider('Company rating', 1.0, 5.0, 4.2, 0.1)
    submitted = st.form_submit_button('Predict job role', type='primary', width="stretch")

if submitted:
    st.session_state.pop('result', None)
    try:
        row = {'Salary Package': salary * 100000, 'No. of Current Employees': employees,
               'Employee Left Count': left_count, 'No. of Branches': branches,
               'Skill Count': len(str(skills).split(',')),
               'Benefit Count': 0 if benefits == 'no additional allowances' else len(str(benefits).split(';')),
               'Company Rating': rating, 'Company Location': location, 'Required Skills': skills,
               'Allowances & Benefits': benefits, 'Work From Home Opportunity': wfh,
               'Experience Level': experience, 'Employment Type': employment}
        data = pd.DataFrame([row])[list(model.feature_names_in_)]
        prediction = model.predict(data)[0]
        probabilities = np.asarray(model.predict_proba(data)[0], dtype=float)
        st.session_state['result'] = (row, prediction, probabilities, path.stat().st_mtime_ns)
    except Exception as exc:
        st.error('Prediction failed. Please review your selections and model compatibility.')
        with st.expander('Technical details'):
            st.code(str(exc))


def show_scores(frame, category, value):
    for _, item in frame.sort_values(value, ascending=False).iterrows():
        score = float(item[value])
        left, right = st.columns([4, 1])
        left.write(str(item[category]))
        right.write(f"{score:.1%}")
        st.progress(min(1.0, max(0.0, score)))

if 'result' in st.session_state and st.session_state['result'][-1] != path.stat().st_mtime_ns:
    st.session_state.pop('result', None)

if 'result' in st.session_state:
    row, prediction, probabilities, _ = st.session_state['result']
    st.divider()
    st.header('02 / Prediction results')
    st.subheader(str(prediction).title().replace('Ai/Ml', 'AI/ML').replace('Mis ', 'MIS ').replace('Sql ', 'SQL '))
    predicted_probability = float(probabilities[list(model.classes_).index(prediction)])
    a,b,c = st.columns(3)
    a.metric('Model probability', f'{predicted_probability:.1%}')
    b.metric('Expected salary', f"{row['Salary Package']/100000:.2f} LPA")
    c.metric('Skill count', row['Skill Count'])
    st.caption('Results reflect the last submitted profile. Salary is your input, not a salary prediction.')
    st.caption('Model probabilities are not calibrated confidence estimates. Candidate model accuracy has not been verified.')
    if predicted_probability >= .99:
        st.caption('A decision tree can assign 100% probability when its reached leaf contains only one class. This does not guarantee correctness.')
    probs = pd.DataFrame({'Job role': [str(x).title() for x in model.classes_], 'Probability': probabilities}).sort_values('Probability', ascending=False)
    st.subheader('Top 5 job role probabilities')
    st.write('Compare the scores assigned by the model to alternative job roles.')
    show_scores(probs.head(5), 'Job role', 'Probability')
    with st.expander('View all job role probabilities'):
        st.dataframe(probs.assign(Probability=probs['Probability'].map(lambda x: f'{x:.1%}')), hide_index=True, width="stretch")
    st.divider()
    st.header('03 / Understanding the model')
    st.write('Feature importance measures the share of overall impurity reduction attributed to each feature. It is not prediction accuracy or an explanation of this individual result.')
    try:
        numeric_cols = next(cols for name, _, cols in pre.transformers_ if name == 'numeric')
        names = list(pre.named_transformers_['numeric'].get_feature_names_out(numeric_cols))
        for col, values in zip(cat_cols, encoder.categories_):
            names.extend([col] * len(values))
        importance = pd.DataFrame({'Feature': names, 'Importance': classifier.feature_importances_}).groupby('Feature', as_index=False)['Importance'].sum()
        st.subheader('Global feature importance')
        show_scores(importance, 'Feature', 'Importance')
        st.caption('Each percentage is a share of overall tree importance, not a probability of getting a job.')
        with st.expander('How to interpret these features'):
            st.write('Company attributes may not be useful for personal career prediction. Feature evaluation and retraining are needed to improve reliability.')
    except Exception as exc:
        st.info('Feature importance is unavailable for this model configuration.')
        with st.expander('Technical details'):
            st.code(str(exc))
    st.divider()
    st.header('04 / Download your report')
    report = pd.DataFrame([{**row, 'Predicted Job Role': prediction, 'Model Probability': predicted_probability}])
    st.download_button('Download prediction report (CSV)', report.to_csv(index=False), 'job_role_prediction.csv', 'text/csv', width="stretch")
else:
    st.info('Complete the profile and select Predict job role to view your results.')
st.divider()
st.caption('Job Role Predictor • Educational machine learning project')
