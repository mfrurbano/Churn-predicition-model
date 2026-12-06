import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import re

st.set_page_config(page_title="Laboratório Preditivo de Churn (XGBoost)", layout="wide")

st.title("📊 Laboratório Preditivo: Análise de Churn com XGBoost")
st.markdown("""
Este aplicativo didático permite treinar um modelo de Gradient Boosting (**XGBoost**) para previsão de evasão (*churn*) 
e aplicar as pontuações sobre uma base ativa de clientes.
""")

# --- ABA 1: TREINAMENTO DO MODELO ---
st.header("1. Treinamento e Avaliação do Modelo (XGBoost)")

uploaded_train = st.file_uploader("Envie a base histórica de TREINO (formato CSV)", type=["csv"], key="train")

if uploaded_train is not None:
    df_train = pd.read_csv(uploaded_train)
    st.subheader("Pré-visualização dos dados de treino")
    st.dataframe(df_train.head())
    
    col_target = st.selectbox("Selecione a coluna ALVO (Churn / Evasão):", df_train.columns)
    cols_features = st.multiselect("Selecione as variáveis explicativas (Features):", 
                                   [c for c in df_train.columns if c != col_target])
    
    if st.button("🚀 Treinar Modelo XGBoost"):
        if not cols_features:
            st.error("Por favor, selecione ao menos uma variável explicativa.")
        else:
            # Separação de X e y
            X = df_train[cols_features].copy()
            y = df_train[col_target].copy()
            
            # Garantir que a variável ALVO seja numérica (0 e 1)
            if y.dtype == 'object' or isinstance(y.iloc[0], str):
                y = y.astype('category').cat.codes

            # Tratamento de variáveis categóricas (One-Hot Encoding)
            X = pd.get_dummies(X, drop_first=True)
            
            # Limpeza de nomes de colunas (exigência do XGBoost para evitar caracteres inválidos)
            regex = re.compile(r"\[|\]|<", re.IGNORECASE)
            X.columns = [regex.sub("_", col) if regex.search(col) else col for col in X.columns]

            # Divisão treino/teste (80/20)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Treinamento com XGBoost
            model = XGBClassifier(
                n_estimators=100, 
                learning_rate=0.1, 
                max_depth=4, 
                random_state=42, 
                eval_metric='logloss'
            )
            model.fit(X_train, y_train)
            
            # Salva o modelo e colunas na sessão
            st.session_state['model'] = model
            st.session_state['features'] = X_train.columns.tolist()
            st.session_state['raw_features'] = cols_features
            
            st.success("Modelo XGBoost treinado com sucesso!")
            
            # --- RELATÓRIO DE AVALIAÇÃO ---
            st.markdown("---")
            st.subheader("📈 Relatório de Desempenho do Modelo")
            
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if len(np.unique(y)) == 2 else None
            
            col_m1, col_m2 = st.columns(2)
            
            with col_m1:
                st.markdown("**Matriz de Confusão**")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_xlabel('Previsto')
                ax.set_ylabel('Real')
                st.pyplot(fig)
                
            with col_m2:
                if y_proba is not None:
                    auc = roc_auc_score(y_test, y_proba)
                    st.metric(label="Métrica ROC-AUC", value=f"{auc:.2%}")
                
                st.markdown("**Importância das Variáveis (Feature Importance)**")
                importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=True)
                fig_imp, ax_imp = plt.subplots(figsize=(5, 3))
                importances.plot(kind='barh', ax=ax_imp, color='#2b5c8f')
                st.pyplot(fig_imp)

# --- ABA 2: PREVISÃO NA BASE ATUAL ---
st.markdown("---")
st.header("2. Execução de Previsão na Base Atual")

if 'model' not in st.session_state:
    st.info("⚠️ Aguardando o treinamento do modelo na Etapa 1 para liberar as previsões.")
else:
    uploaded_new = st.file_uploader("Envie a base de clientes ATUAIS para pontuação (formato CSV)", type=["csv"], key="new")
    
    if uploaded_new is not None:
        df_new = pd.read_csv(uploaded_new)
        st.subheader("Base de Clientes Atuais")
        st.dataframe(df_new.head())
        
        col_id = st.selectbox("Selecione a coluna identificadora do cliente (ex: ID, CPF, Nome):", df_new.columns)
        
        if st.button("🔮 Gerar Previsões de Churn"):
            # Preparação dos dados novos
            X_new = df_new[st.session_state['raw_features']].copy()
            X_new = pd.get_dummies(X_new, drop_first=True)
            
            # Limpeza de colunas idêntica ao treino
            regex = re.compile(r"\[|\]|<", re.IGNORECASE)
            X_new.columns = [regex.sub("_", col) if regex.search(col) else col for col in X_new.columns]
            
            # Garantir alinhamento exato de colunas com a base de treino
            for col in st.session_state['features']:
                if col not in X_new.columns:
                    X_new[col] = 0
            X_new = X_new[st.session_state['features']]
            
            # Previsão de probabilidades via XGBoost
            probas = st.session_state['model'].predict_proba(X_new)[:, 1]
            
            # Montagem do DataFrame final
            df_result = df_new.copy()
            df_result['Probabilidade_Churn'] = np.round(probas * 100, 2)
            df_result['Classificacao_Risco'] = pd.qcut(df_result['Probabilidade_Churn'], q=3, labels=["Baixo", "Médio", "Alto"])
            
            # Ordenação decrescente por probabilidade
            df_result = df_result.sort_values(by='Probabilidade_Churn', ascending=False)
            
            st.subheader("🎯 Ranking Preditivo de Risco de Churn")
            st.dataframe(
                df_result[[col_id, 'Probabilidade_Churn', 'Classificacao_Risco'] + st.session_state['raw_features']],
                use_container_width=True
            )
            
            # Download do resultado
            csv_data = df_result.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Baixar Relatório de Riscos (CSV)",
                data=csv_data,
                file_name="previsao_churn_xgboost.csv",
                mime="text/csv"
            )
