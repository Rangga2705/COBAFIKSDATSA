
import streamlit as st
import pandas as pd
import pickle
import numpy as np

with open('health_linear_regression_model.pkl', 'rb') as file:
    model = pickle.load(file)

st.title('Prediksi Health Score')
st.write('Masukkan parameter kesehatan Anda untuk memprediksi Health Score.')

# =====================
# INPUT (presisi dijaga)
# =====================
bmi = st.number_input(
    'BMI',
    min_value=10.0,
    max_value=60.0,
    step=0.001,
    format="%.3f"
)

exercise = st.number_input(
    'Frekuensi Olahraga (kali/minggu)',
    min_value=0,
    max_value=14,
    step=1
)

diet = st.number_input(
    'Diet Quality (0-100)',
    min_value=0.0,
    max_value=100.0,
    step=0.001,
    format="%.3f"
)

sleep = st.number_input(
    'Jam Tidur per Hari',
    min_value=0.0,
    max_value=15.0,
    step=0.001,
    format="%.3f"
)

# =====================
# DATAFRAME (nilai sama persis)
# =====================
input_data = pd.DataFrame({
    'BMI': [bmi],
    'Exercise_Frequency': [exercise],
    'Diet_Quality': [diet],
    'Sleep_Hours': [sleep]
})

st.subheader('Data yang Anda Masukkan:')
st.dataframe(
    input_data.style.format({
        'BMI': "{:.3f}",
        'Exercise_Frequency': "{:.0f}",
        'Diet_Quality': "{:.3f}",
        'Sleep_Hours': "{:.3f}"
    })
)

# =====================
# PREDIKSI (0–100)
# =====================
if st.button('Prediksi Health Score'):
    try:
        raw_prediction = model.predict(input_data)[0]
        final_prediction = np.clip(raw_prediction, 0, 100)

        st.subheader('Hasil Prediksi:')
        st.success(
            f"Health Score Anda diprediksi: **{final_prediction:.2f}**"
        )

    except Exception as e:
        st.error(f"Terjadi error saat prediksi: {e}")
