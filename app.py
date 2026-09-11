import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os

st.set_page_config(page_title="Akıllı Churn & Fiyat Tahmini", layout="wide")

st.title("📊 Akıllı Müşteri Kayıp (Churn) & Fiyat Tahmin Paneli")
st.caption("AIE204 (Veritabanı) & AIE210/206 (ML & Optimizasyon) Bütünleşik Projesi")

# Sol Panel - Müşteri Bilgileri Girişi
st.sidebar.header("Müşteri Parametreleri")
tenure = st.sidebar.slider("Abonelik Süresi (Ay)", 1, 72, 12)
contract = st.sidebar.selectbox("Sözleşme Tipi", ["Monthly", "OneYear", "TwoYear"])
monthly_charges = st.sidebar.number_input("Aylık Ücret ($)", min_value=15.0, max_value=150.0, value=65.0)
internet = st.sidebar.selectbox("İnternet Hizmeti", ["DSL", "Fiber", "No"])
tech_support = st.sidebar.checkbox("Teknik Destek Var mı?")
tickets = st.sidebar.slider("Toplam Destek Bilet Sayısı", 0, 10, 2)
res_time = st.sidebar.number_input("Ortalama Çözüm Süresi (Saat)", min_value=0.0, max_value=72.0, value=12.0)

total_charges = tenure * monthly_charges

input_df = pd.DataFrame([{
    'tenure_months': tenure,
    'contract_type': contract,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'internet_service': internet,
    'tech_support': 1 if tech_support else 0,
    'total_support_tickets': tickets,
    'avg_resolution_time': res_time
}])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Veritabanı Analitik Görünüm")
    metrics_df = pd.DataFrame({
        'Sözleşme Tipi': ['Aylık', '1 Yıllık', '2 Yıllık'],
        'Kullanıcı Sayısı': [120, 85, 45],
        'Ortalama Churn Oranı (%)': [45, 12, 4]
    })
    fig = px.bar(metrics_df, x='Sözleşme Tipi', y='Ortalama Churn Oranı (%)', color='Sözleşme Tipi',
                 title="Sözleşme Türüne Göre Churn Dağılımı")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🎯 Canlı ML Tahmini")
    if st.button("Müşteri Riskini Hesapla", use_container_width=True):
        if os.path.exists('churn_model.pkl'):
            try:
                model = joblib.load('churn_model.pkl')
                prob = model.predict_proba(input_df)[0][1]
                st.metric(label="Churn Olasılığı", value=f"%{prob * 100:.1f}")
                
                if prob > 0.5:
                    st.error("⚠️ **Yüksek Kayıp Riski!** Müşteriye özel teklif sunulmalı.")
                else:
                    st.success("✅ **Düşük Risk.** Müşteri bağlılığı yüksek.")
            except Exception as e:
                st.error(f"Tahmin yapılırken hata oluştu: {e}")
        else:
            st.warning("⚠️ `churn_model.pkl` bulunamadı. Lütfen önce `train_model.py` dosyasını çalıştırın.")