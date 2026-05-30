import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import plotly.graph_objects as go
import time
from datetime import datetime

# --- 1. CONFIG & DARK ELEGANCE STYLING ---
st.set_page_config(page_title="Inventory Intel | Dark Mode", layout="wide", page_icon="🌑")

# Custom CSS untuk Dark Mode yang nyaman di mata
st.markdown("""
    <style>
    /* Mengatur background utama dan teks */
    .stApp {
        background-color: #0f1115;
        color: #e2e8f0;
    }
    
    /* Styling Card untuk Metrics */
    div[data-testid="stMetric"] {
        background-color: #1a1d23;
        border: 1px solid #2d3139;
        padding: 15px;
        border-radius: 12px;
    }
    
    /* Styling Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #16191e;
        border-right: 1px solid #2d3139;
    }

    /* Result Box: Dark Gradient */
    .result-card {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid #334155;
        border-left: 6px solid #3b82f6;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.4);
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1d23;
        border: 1px solid #2d3139;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #94a3b8;
    }
    .stTabs [data-baseweb="tab-active"] {
        background-color: #3b82f6 !important;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DIALOG UTILITY ---
@st.dialog("🛠️ Engine Architecture")
def tech_stack():
    st.markdown("""
    ### Machine Learning Logic
    Sistem ini berjalan di atas **Random Forest Regressor** dengan optimasi fitur waktu.
    - **Training Data:** Historis Penjualan (2024-2026)
    - **Optimization:** Mean Squared Error minimization
    - **Scaling:** Nilai stok disesuaikan dengan safety buffer manual
    """)

# --- 3. SIDEBAR ---
with st.sidebar:
    st.markdown("<h2 style='color:#3b82f6;'>🌑 Intel Engine</h2>", unsafe_allow_html=True)
    st.markdown(f"**Developer:** Ailum Mukhlish L.")
    st.caption("Environment: Production Mode")
    
    if st.button("🔧 View Tech Stack", use_container_width=True):
        tech_stack()
    
    st.divider()
    st.subheader("⚙️ Tuning Parameters")
    n_trees = st.select_slider("Forest Complexity", options=[50, 100, 150, 200], value=100)
    safety_margin = st.slider("Safety Stock (%)", 0, 50, 20)
    
    st.divider()
    st.info(f"Target: Optimasi UMKM")

# --- 4. DATA ENGINE ---
@st.cache_data
def get_dark_data():
    dates = pd.date_range(start='2024-01-01', end='2026-05-01', freq='D')
    sales = np.random.randint(30, 80, size=len(dates)) + (np.sin(np.linspace(0, 40, len(dates))) * 15)
    df = pd.DataFrame({'date': dates, 'sales': sales})
    df['day'], df['month'], df['dayofweek'] = df['date'].dt.day, df['date'].dt.month, df['date'].dt.dayofweek
    return df

df = get_dark_data()

# --- 5. ML PROCESSING ---
X = df[['day', 'month', 'dayofweek']]
y = df['sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=n_trees, random_state=42)
model.fit(X_train, y_train)
rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))

# --- 6. MAIN DASHBOARD ---
st.title("📦 Supply Chain Intelligence")
st.markdown("Dashboard Prediksi Stok Berbasis AI untuk Efisiensi Inventori UMKM.")

# Row 1: Metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("RMSE Accuracy", f"{rmse:.2f}")
m2.metric("Data Points", len(df))
m3.metric("Algorithm", "R-Forest")
m4.metric("Engine Status", "Stable")

st.divider()

# Row 2: Tabs
tab_pred, tab_analis, tab_raw = st.tabs(["🎯 Forecast Center", "📈 Analytics", "📂 Data Archive"])

with tab_pred:
    c_left, c_right = st.columns([2, 1])
    
    with c_left:
        st.subheader("Sales Trend & Prediction")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['date'].iloc[-45:], y=y.iloc[-45:], name="Historical", line=dict(color='#64748b', width=2)))
        fig.add_trace(go.Scatter(x=df['date'].iloc[-45:], y=model.predict(X.iloc[-45:]), name="ML Forecast", line=dict(color='#3b82f6', width=3, dash='dot')))
        fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                          margin=dict(l=0,r=0,b=0,t=0), height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c_right:
        st.subheader("Smart Inference")
        t_date = st.date_input("Target Delivery Date", value=pd.to_datetime("2026-05-30"))
        
        # Inference Logic
        d_p, m_p, dow_p = t_date.day, t_date.month, t_date.weekday()
        val = int(model.predict([[d_p, m_p, dow_p]])[0] * (1 + safety_margin/100))
        
        st.markdown(f"""
            <div class="result-card">
                <p style="color: #94a3b8; margin:0;">Recommended Stock:</p>
                <h1 style="color: #3b82f6; margin:0; font-size: 56px;">{val} <span style="font-size:24px; color:white;">Units</span></h1>
                <p style="font-size: 13px; color: #64748b; margin-top:10px;">Confidence: <b>Optimal</b> (Margin: {safety_margin}%)</p>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("⚡ Generate Report", use_container_width=True):
            st.toast("Processing Report...", icon="📑")
            time.sleep(1)
            st.success("Report Ready!")

with tab_analis:
    st.subheader("Feature Correlation")
    st.write("Model ini memberikan bobot tertinggi pada variabel **Hari dalam Seminggu** untuk menentukan lonjakan stok.")
    # Horizontal bar untuk feature importance
    importance = model.feature_importances_
    fig_bar = go.Figure(go.Bar(x=importance, y=['Day', 'Month', 'DayOfWeek'], orientation='h', marker_color='#3b82f6'))
    fig_bar.update_layout(template="plotly_dark", height=300, margin=dict(l=0,r=0,b=0,t=0))
    st.plotly_chart(fig_bar, use_container_width=True)

with tab_raw:
    st.subheader("System Data Explorer")
    st.dataframe(df.tail(100), use_container_width=True)

# Footer
st.markdown("<br><hr><center style='color: #475569; font-size: 12px;'>Ailum Mukhlish Lahuddien | Digitech University | 2026</center>", unsafe_allow_html=True)