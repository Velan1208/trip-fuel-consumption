import streamlit as st
import pandas as pd
import plotly.express as px
from lightgbm import LGBMRegressor

FEATS = ['avg_speed','speed_std','idle_share','accel_per_km','brake_per_km','stops_per_km','km','temp_C','engine_L','weight_lb']

@st.cache_resource
def load():
    t = pd.read_csv('trips.csv')
    model = LGBMRegressor(n_estimators=400, learning_rate=0.03, verbose=-1)
    model.fit(t[FEATS], t['L_per_100km'])
    return t, model

t, model = load()
st.title('Trip Fuel Consumption of Petrol Cars')
tab1, tab2, tab3 = st.tabs(['Predict', 'Factors', 'Fuel-saving tips'])

with tab1:
    row = t[FEATS].median()
    row['avg_speed'] = st.slider('Average speed (km/h)', 10, 100, 35)
    row['accel_per_km'] = st.slider('Hard accelerations per km', 0.0, 4.0, 1.1)
    row['brake_per_km'] = st.slider('Hard brakings per km', 0.0, 4.0, 1.3)
    row['idle_share'] = st.slider('Idling time (%)', 0, 60, 18) / 100
    row['temp_C'] = st.slider('Outside temperature (C)', -20, 35, 12)
    row['engine_L'] = st.slider('Engine size (L)', 1.0, 5.0, 2.0)
    row['weight_lb'] = st.slider('Car weight (kg)', 900, 2700, 1600, 50) * 2.205
    fuel = model.predict(pd.DataFrame([row])[FEATS])[0]
    st.metric('Estimated fuel use', f'{fuel:.1f} L/100 km')
    st.caption(f'About {100/fuel:.1f} km per litre')

with tab2:
    f = pd.read_csv('factors.csv')
    st.plotly_chart(px.bar(f, x='importance', y='factor', orientation='h'))

with tab3:
    st.markdown("""- Avoid heavy traffic where you can.
- Accelerate gently.
- Look ahead and brake early.
- Switch off the engine during long waits.""")
    st.caption('Based on data from one US city. These are links, not proof of cause.')
