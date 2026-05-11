import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Configuration page
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style matplotlib
plt.style.use('default')
sns.set_palette("husl")

@st.cache_resource
def load_model():
    """Charge le modèle et les artefacts"""
    try:
        model = joblib.load("customer-churn/churn_model.pkl")
        scaler = joblib.load("customer-churn/scaler.pkl")
        features = joblib.load("customer-churn/features.pkl")
        metrics = joblib.load("customer-churn/metrics.pkl")
        return model, scaler, features, metrics
    except Exception as e:
        st.error(f"❌ Erreur chargement: {e}")
        st.stop()
    """Charge le modèle et les artefacts"""
    try:
        model = joblib.load("customer-churn/churn_model.pkl")
        scaler = joblib.load("customer-churn/scaler.pkl")
        features = joblib.load("customer-churn/features.pkl")
        metrics = joblib.load("customer-churn/metrics.pkl")
        return model, scaler, features, metrics
    except:
        st.error("❌ Modèle non trouvé ! Exécutez d'abord train_model.py")
        st.stop()

# Chargement
model, scaler, features, metrics = load_model()

# ========================================

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("### Analysez le risque de départ de vos clients en 1 clic")
with col2:
    st.metric("ROC-AUC Score", f"{metrics['auc']:.3f}")

st.markdown("---")

# ========================================
# INPUTS - SIDEBAR
# ========================================
st.sidebar.header("📊 Profil du Client")

# Inputs numériques
tenure = st.sidebar.slider("👨‍👩‍👧 Tenure (mois)", 0, 72, 12, help="Durée d'abonnement")
monthly = st.sidebar.slider("💰 Facturation mensuelle ($)", 18.0, 120.0, 70.0)
total = st.sidebar.slider("💳 Total facturé ($)", 0.0, 9000.0, 1000.0)

# Inputs catégorielles
internet = st.sidebar.selectbox("🌐 Service Internet", 
                               ["DSL", "Fiber optic", "No"])
contract = st.sidebar.selectbox("📋 Type de contrat", 
                               ["Month-to-month", "One year", "Two year"])
payment = st.sidebar.selectbox("💳 Méthode paiement", 
                              ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

st.sidebar.markdown("---")
st.sidebar.info("""
**Interprétation des résultats :**
🟢 **< 30%** = Client fidèle
🟡 **30-60%** = Surveiller
🔴 **> 60%** = Action urgente
""")

# ========================================
# PRÉDICTION
# ========================================
if st.button("🚀 **ANALYSER LE RISQUE**", type="primary", use_container_width=True):
    
    # Préparation des données
    data_dict = {
        "tenure": float(tenure),
        "MonthlyCharges": float(monthly), 
        "TotalCharges": float(total),
        "AvgMonthlyCharge": float(total / max(tenure, 1)),
        "HighTenure": int(tenure > 24),
        "HighMonthly": int(monthly > 80),
        "InternetService": {"DSL": 0, "Fiber optic": 1, "No": 2}[internet],
        "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract],
        "PaymentMethod": {"Electronic check": 0, "Mailed check": 1, "Bank transfer": 2, "Credit card": 3}[payment]
    }
    
    # DataFrame avec TOUTES les features
    input_data = pd.DataFrame([data_dict])[features].fillna(0)
    
    # Prédiction
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    proba_churn = model.predict_proba(input_scaled)[0][1]
    
    # ========================================
    # RÉSULTATS PRINCIPAUX
    # ========================================
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎲 Probabilité de Churn", f"{proba_churn:.1%}")
    
    with col2:
        if proba_churn < 0.3:
            risk_level = "🟢 FAIBLE"
            color = "normal"
        elif proba_churn < 0.6:
            risk_level = "🟡 MOYEN" 
            color = "warning"
        else:
            risk_level = "🔴 ÉLEVÉ"
            color = "inverse"
        st.metric("⚠️ Niveau de Risque", risk_level, delta=None)
    
    with col3:
        churn_status = "✅CLIENT FIDÈLE" if prediction == 0 else "❌RISQUE DÉPART"
        st.metric("🔮 Prédiction Finale", churn_status)
    
    st.markdown("---")
    
    # ========================================
    # VISUALISATIONS
    # ========================================
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Jauge de Risque")
        
        # Jauge horizontale parfaite
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.clear()
        
        # Barre de risque
        bars = ax.barh(['Risque de Churn'], [proba_churn], height=0.7, 
                      color=['#ff6b6b' if proba_churn > 0.5 else '#4ecdc4'])
        
        # Fond
        ax.barh(['Risque de Churn'], [1.0], height=0.7, color='lightgray', alpha=0.4)
        
        # Labels et style
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probabilité de départ')
        ax.set_title('🔥 Niveau de risque du client', fontsize=14, fontweight='bold')
        
        # Texte sur la barre
        ax.text(proba_churn + 0.02, 0, f'{proba_churn:.1%}', 
                va='center', fontweight='bold', fontsize=16)
        
        # Grille
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("📈 Facteurs d'Influence")
        
        # Top 6 features
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).nlargest(6, 'importance').sort_values('importance')
        
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        bars2 = ax2.barh(range(len(importance_df)), importance_df['importance'], 
                        color=sns.color_palette("viridis", 6))
        
        ax2.set_yticks(range(len(importance_df)))
        ax2.set_yticklabels(importance_df['feature'])
        ax2.set_xlabel('Importance')
        ax2.set_title('🏆 Top 6 facteurs pour ce client')
        
        # Valeurs sur les barres
        for i, bar in enumerate(bars2):
            width = bar.get_width()
            ax2.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1%}', ha='left', va='center')
        
        plt.tight_layout()
        st.pyplot(fig2)
    
    # ========================================
    # RECOMMANDATIONS
    # ========================================
    st.markdown("---")
    st.subheader("💡 **Plan d'Action Recommandé**")
    
    if proba_churn < 0.3:
        st.success("✅ **CLIENT FIDÈLE** - Stratégie de rétention")
        col1, col2 = st.columns(2)
        with col1:
            st.write("• 🎁 Programme fidélité")
            st.write("• 📞 Feedback satisfaction")
        with col2:
            st.write("• ⭐ Offre spéciale")
            st.write("• 📧 Newsletter VIP")
            
    elif proba_churn < 0.6:
        st.warning("⚠️ **À SURVEILLER** - Actions préventives")
        col1, col2 = st.columns(2)
        with col1:
            st.write("• 📞 Appel de suivi")
            st.write("• 💰 Réduction 15%")
        with col2:
            st.write("• 📋 Upgrade contrat")
            st.write("• 🎯 Offre personnalisée")
            
    else:
        st.error("🚨 **URGENT** - Intervention immédiate")
        col1, col2 = st.columns(2)
        with col1:
            st.write("• ☎️ **Appel dans 24h**")
            st.write("• 💸 **Réduction 25%**")
        with col2:
            st.write("• 📜 **Nouveau contrat**")
            st.write("• 🎁 **Cadeau client**")
    
    # ========================================
    # RÉSUMÉ COMPLET
    # ========================================
    st.markdown("---")
    with st.expander("📋 **Profil Complet du Client**"):
        summary_df = pd.DataFrame(list(data_dict.items()), columns=['Critère', 'Valeur'])
        st.dataframe(summary_df, use_container_width=True)

# ========================================
# ANALYSE GLOBALE (toujours visible)
# ========================================
st.markdown("---")
st.subheader("🔍 **Analyse Globale - Top Facteurs de Churn**")

# Feature importance globale
global_importance = pd.DataFrame({
    'Facteur': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=True).tail(8)

fig_global, ax_global = plt.subplots(figsize=(12, 8))
bars_global = ax_global.barh(range(len(global_importance)), global_importance['Importance'], 
                           color=sns.color_palette("plasma", 8))

ax_global.set_yticks(range(len(global_importance)))
ax_global.set_yticklabels(global_importance['Facteur'])
ax_global.set_xlabel('Importance Relative')
ax_global.set_title('🏆 Les 8 facteurs les plus influents dans le dataset', fontsize=16, fontweight='bold')

for i, bar in enumerate(bars_global):
    width = bar.get_width()
    ax_global.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                  f'{width:.1%}', ha='left', va='center', fontweight='bold')

plt.tight_layout()
st.pyplot(fig_global)

# ========================================
# FOOTER
# ========================================
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("👨‍💻 Powered by RandomForest")
with col2:
    st.caption(f"✅ Précision: {metrics['test_acc']:.1%}")
with col3:
    st.caption("📊 Dataset: Telco Churn")
