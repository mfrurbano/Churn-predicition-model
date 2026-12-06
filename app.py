import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Laboratório Preditivo de Churn", layout="wide")

st.title("📊 Laboratório Preditivo: Análise de Churn com XGBoost")
st.markdown("""
Este aplicativo didático permite treinar um modelo de Gradient Boosting (**XGBoost**) para previsão de evasão (*churn*) 
e aplicar as pontuações sobre uma base ativa de clientes.
""")

# --- BARRA LATERAL: HIPERPARÂMETROS (Descomente para permitir ajuste em aula) ---
# st.sidebar.header("⚙️ Hiperparâmetros do XGBoost")
# learning_rate = st.sidebar.slider("Taxa de Aprendizado (Learning Rate):", min_value=0.01, max_value=0.50, value=0.10, step=0.01)
# max_depth = st.sidebar.slider("Profundidade Máxima (Max Depth):", min_value=1, max_value=10, value=4, step=1)

# Valores padrão caso os controles da sidebar permaneçam comentados:
learning_rate = 0.10
max_depth = 5

# --- ABA 1: TREINAMENTO DO MODELO ---
st.header("1. Treinamento e Avaliação do Modelo (XGBoost)")

uploaded_train = st.file_uploader("Envie a base histórica de TREINO (formato CSV)", type=["csv"], key="train")

if uploaded_train is not None:
    df_train = pd.read_csv(uploaded_train)
    st.subheader("Pré-visualização dos dados de treino")
    st.dataframe(df_train.head())

    # Identificação de colunas DENTRO do bloco em que o arquivo foi carregado
    target_matches = [c for c in df_train.columns if c.strip().lower() == 'churn']
    
    if not target_matches:
        st.error("⚠️ Coluna 'Churn' não foi encontrada na base enviada. Certifique-se de que a coluna de destino tem o cabeçalho 'Churn'.")
    else:
        col_target = target_matches[0]
        # Define como features todas as colunas exceto 'Churn' e 'customerID'
        cols_features = [c for c in df_train.columns if c != col_target and c.strip().lower() != 'customerid']
        
        # Identificação da coluna ID (se existir)
        id_matches = [c for c in df_train.columns if c.strip().lower() == 'customerid']
        col_id_train = id_matches[0] if id_matches else None

        if st.button("Treinar Modelo"):
            if not cols_features:
                st.error("Por favor, selecione ao menos uma variável explicativa.")
            else:
                # Separação de X e y
                X = df_train[cols_features].copy()
                y = df_train[col_target].copy()
                
                # Garantir que a variável ALVO seja numérica (0 e 1)
                if y.dtype == 'object' or isinstance(y.iloc[0], str):
                    y = y.astype('category').cat.codes

                # Tratamento de variáveis categóricas
                X_encoded = pd.get_dummies(X, drop_first=True)
                
                # Limpeza de nomes de colunas para o XGBoost
                regex = re.compile(r"\[|\]|<", re.IGNORECASE)
                X_encoded.columns = [regex.sub("_", col) if regex.search(col) else col for col in X_encoded.columns]

                # Divisão treino/teste (80/20) preservando índices originais
                X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
                
                # Treinamento com XGBoost
                model = XGBClassifier(
                    n_estimators=100, 
                    learning_rate=learning_rate, 
                    max_depth=max_depth, 
                    random_state=42, 
                    eval_metric='logloss'
                )
                model.fit(X_train, y_train)
                
                # Avaliação das métricas
                y_pred = model.predict(X_test)
                y_proba_test = model.predict_proba(X_test)[:, 1]
                
                cm = confusion_matrix(y_test, y_pred)
                acc = accuracy_score(y_test, y_pred)
                
                # Cálculo de Precisão, Recall e F1 para cada classe (0 = Retido, 1 = Churn)
                precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])
                
                df_metrics = pd.DataFrame({
                    'Situação / Classe': ['Clientes Retidos (0)', 'Clientes em Churn (1)'],
                    'Acurácia Geral': [f"{acc:.2%}", f"{acc:.2%}"],
                    'Precisão': [f"{p:.2%}" for p in precision],
                    'Recall (Sensibilidade)': [f"{r:.2%}" for r in recall],
                    'F1-Score': [f"{f:.2%}" for f in f1]
                })

                # MONTAGEM DA TABELA DA BASE DE TESTE (Resolução do erro KeyError)
                df_test_result = df_train.loc[X_test.index].copy()
                df_test_result['Probabilidade_Churn'] = np.round(y_proba_test * 100, 2)
                df_test_result = df_test_result.sort_values(by='Probabilidade_Churn', ascending=False)
                
                cols_show_test = []
                if col_id_train:
                    cols_show_test.append(col_id_train)
                cols_show_test.extend([col_target, 'Probabilidade_Churn'] + cols_features)
                
                # Salvar tudo no st.session_state
                st.session_state['model'] = model
                st.session_state['features'] = X_train.columns.tolist()
                st.session_state['raw_features'] = cols_features
                st.session_state['cm'] = cm
                st.session_state['df_metrics'] = df_metrics
                st.session_state['df_test_result'] = df_test_result[cols_show_test]
                st.session_state['trained'] = True

# --- EXIBIÇÃO PERSISTENTE DO RELATÓRIO DE TREINAMENTO ---
if st.session_state.get('trained', False):
    st.success("Modelo treinado e pronto para avaliação / uso!")
    st.markdown("---")
    st.subheader("📈 Relatório de Desempenho do Modelo")
    
    col_m1, col_m2 = st.columns([1, 2])
    
    with col_m1:
        st.markdown("**Matriz de Confusão**")
        cm = st.session_state['cm']
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retido', 'Churn'],
                    yticklabels=['Retido', 'Churn'])
        plt.ylabel('Real')
        plt.xlabel('Previsto')
        st.pyplot(fig)
        
    with col_m2:
        st.markdown("**Estatísticas do Treinamento por Classe**")
        st.dataframe(st.session_state['df_metrics'], use_container_width=True, hide_index=True)
        st.caption("Nota: A Acurácia é uma métrica global do modelo, enquanto Precisão, Recall e F1-Score avaliam a performance individual para cada situação do cliente.")

    # --- TABELA RANKEADA DA BASE DE TESTE ---
    st.markdown("---")
    st.subheader("📋 Ranking Preditivo na Amostra de Teste (20% dos dados históricos)")
    st.caption("Esta tabela exibe o comportamento do modelo sobre os clientes da base de validação, permitindo comparar o valor REAL com a PROBABILIDADE prevista.")
    st.dataframe(st.session_state['df_test_result'], use_container_width=True)
    
# --- ABA 2: PREVISÃO NA BASE ATUAL ---
st.markdown("---")
st.header("2. Execução de Previsão na Base Atual")

if 'model' not in st.session_state:
    st.info("⚠️ Aguardando o treinamento do modelo na Etapa 1 para liberar a execução das previsões.")
else:
    uploaded_new = st.file_uploader("Envie a base de clientes ATUAIS para pontuação (formato CSV)", type=["csv"], key="new")
    
    if uploaded_new is not None:
        df_new = pd.read_csv(uploaded_new)
        st.subheader("Pré-visualização da Base de Clientes Atuais")
        st.dataframe(df_new.head())
        
        # Identificação da coluna ID
        id_matches = [c for c in df_new.columns if c.strip().lower() == 'customerid']
        col_id = id_matches[0] if id_matches else df_new.columns[0]
        
        if st.button("🔮 Gerar Previsões de Churn"):
            # Preparação dos dados novos
            X_new = df_new[st.session_state['raw_features']].copy()
            X_new = pd.get_dummies(X_new, drop_first=True)
            
            # Limpeza de colunas
            regex = re.compile(r"\[|\]|<", re.IGNORECASE)
            X_new.columns = [regex.sub("_", col) if regex.search(col) else col for col in X_new.columns]
            
            # Alinhamento exato de colunas com o treino
            for col in st.session_state['features']:
                if col not in X_new.columns:
                    X_new[col] = 0
            X_new = X_new[st.session_state['features']]
            
            # Previsão de probabilidades
            probas = st.session_state['model'].predict_proba(X_new)[:, 1]
            
            # Montagem do resultado
            df_result = df_new.copy()
            df_result['Probabilidade_Churn'] = np.round(probas * 100, 2)
            
            # Ordenação decrescente
            df_result = df_result.sort_values(by='Probabilidade_Churn', ascending=False)
            
            st.subheader("🎯 Ranking Preditivo de Risco de Churn")
            st.dataframe(
                df_result[[col_id, 'Probabilidade_Churn'] + st.session_state['raw_features']],
                use_container_width=True
            )
            
            # Download
            csv_data = df_result.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Baixar Relatório de Riscos (CSV)",
                data=csv_data,
                file_name="previsao_churn_rankeado.csv",
                mime="text/csv"
            )
