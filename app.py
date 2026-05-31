import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import plotly.express as px

st.set_page_config(
    page_title="PeopleIQ",
    page_icon="🧠",
    layout="wide"
)

# تدريب الموديل
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 200
    data = pd.DataFrame({
        'Salary': np.random.randint(3000, 20000, n),
        'Work_Hours': np.random.randint(6, 14, n),
        'Experience': np.random.randint(1, 20, n),
        'Performance': np.random.randint(1, 10, n),
        'Absences': np.random.randint(0, 10, n),
        'Resigned': np.random.randint(0, 2, n)
    })
    X = data.drop('Resigned', axis=1)
    y = data['Resigned']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model, data

model, data = train_model()

# Header
st.title("🧠 PeopleIQ")
st.subheader("Smart HR Analytics Platform")
st.divider()

# Sidebar
st.sidebar.title("🔍 Predict Resignation")
st.sidebar.write("Enter employee details:")

salary = st.sidebar.slider("Salary", 3000, 20000, 8000)
hours = st.sidebar.slider("Work Hours/Day", 6, 14, 8)
experience = st.sidebar.slider("Years of Experience", 1, 20, 5)
performance = st.sidebar.slider("Performance Score", 1, 10, 7)
absences = st.sidebar.slider("Monthly Absences", 0, 10, 2)

if st.sidebar.button("🔮 Predict", use_container_width=True):
    input_data = pd.DataFrame([[salary, hours, experience, performance, absences]],
                              columns=['Salary', 'Work_Hours', 'Experience', 
                                      'Performance', 'Absences'])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100

    st.sidebar.divider()
    if prediction == 1:
        st.sidebar.error(f"⚠️ High Risk: {probability:.1f}%")
    else:
        st.sidebar.success(f"✅ Low Risk: {probability:.1f}%")

# Dashboard
col1, col2, col3 = st.columns(3)
total = len(data)
resigned = len(data[data['Resigned'] == 1])
stayed = len(data[data['Resigned'] == 0])

col1.metric("👥 Total Employees", total)
col2.metric("✅ Stayed", stayed)
col3.metric("⚠️ Resigned", resigned)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Resignation by Performance")
    fig1 = px.histogram(data, x='Performance', color='Resigned',
                        barmode='group',
                        color_discrete_map={0: '#2ECC71', 1: '#E74C3C'})
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("💰 Salary Distribution")
    fig2 = px.histogram(data, x='Salary', color='Resigned',
                        barmode='overlay',
                        color_discrete_map={0: '#3498DB', 1: '#E74C3C'})
    st.plotly_chart(fig2, use_container_width=True)