# %%
import pandas as pd 

# %%
df = pd.read_csv('dados_concreto_-_Sheet1.csv')
df

# %%
df.head()

# %% [markdown]
# ## Indentificando dados ausentes

# %%
df.isnull().sum().sort_values(ascending=False)

# %% [markdown]
# ## Excluindo valores ausentes

# %%
shape_antes = df.shape
print(f'Linhas e colunas antes da exclusão: {shape_antes}')
df = df.dropna()
shape_depois = df.shape
print(f'Linhas e colunas depois da exclusão: {shape_depois}')
## Verificando se há duplicatas
duplicatas = df.duplicated().sum()
print(f'Duplicatas encontradas: {duplicatas}')

# Tratando duplicatas
df = df.drop_duplicates()

# Verificando se há valores discrepantes
print(df.describe())



# %% [markdown]
# ## Fatores associados a resistência do concreto

# %%
import matplotlib.pyplot as plt
import seaborn as sns


# %%
variaveis_numericas = df.select_dtypes(include=['float64', 'int64']).columns
correlacao = df[variaveis_numericas].corr()

plt.figure(figsize=(12, 8))
sns.heatmap(correlacao, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Matriz de Correlação')
plt.show()

# %% [markdown]
# ## Criando gráfico scatter entre resistencia e quantidade de concreto

# %%
plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='Cement', y='Concrete compressive strength')
plt.title('Relação entre Cement e Concrete compressive strength')
plt.xlabel('Cement')
plt.ylabel('Concrete compressive strength')
plt.show()

# %% [markdown]
# ## Correlação entre Água e Resistencia do Concreto

# %%
plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='Water', y='Concrete compressive strength')
plt.title('Relação entre Water e Concrete compressive strength')
plt.xlabel('Water')
plt.ylabel('Concrete compressive strength')
plt.show()

# %% [markdown]
# ## Calcular a resistência média do concreto por categoria de força

# %%
# Cálculo da média da resistência por categoria
media_resistencia = (
    df
    .groupby('Strength Category')['Concrete compressive strength']
    .mean()
    .sort_values()
)

# Criação do gráfico de barras horizontais
plt.figure(figsize=(8, 6))
sns.barplot(
    x=media_resistencia.values,
    y=media_resistencia.index,
    orient='h'
)

plt.title('Resistência Média do Concreto por Categoria')
plt.xlabel('Concrete Compressive Strength (média)')
plt.ylabel('Strength Category')
plt.show()


# %% [markdown]
# ## Aplicando OneHotEnconding Nas variaveis categoricas

# %%
# ==============================
# IMPORTAÇÕES
# ==============================
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# ==============================
# 1️⃣ VERIFICAÇÃO DE VALORES AUSENTES
# ==============================
print("Valores nulos antes do tratamento:")
print(df.isnull().sum())

# ==============================
# 2️⃣ IDENTIFICAÇÃO DAS COLUNAS
# ==============================

# Colunas numéricas
numeric_features = df.select_dtypes(include=['int64', 'float64']).columns

# Colunas categóricas
categorical_features = df.select_dtypes(include=['object', 'category']).columns

# ==============================
# 3️⃣ TRATAMENTO DE VALORES AUSENTES
# ==============================

# Numéricas → média
num_imputer = SimpleImputer(strategy='mean')
df[numeric_features] = num_imputer.fit_transform(df[numeric_features])

# Categóricas → valor mais frequente
cat_imputer = SimpleImputer(strategy='most_frequent')
df[categorical_features] = cat_imputer.fit_transform(df[categorical_features])

# ==============================
# 4️⃣ ONE-HOT ENCODING (scikit-learn)
# ==============================

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

encoded_data = encoder.fit_transform(df[categorical_features])

encoded_df = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(categorical_features),
    index=df.index
)

# ==============================
# 5️⃣ DATASET FINAL
# ==============================

df_final = pd.concat(
    [df.drop(columns=categorical_features), encoded_df],
    axis=1
)

# ==============================
# 6️⃣ VERIFICAÇÃO FINAL
# ==============================
print("\nValores nulos após o tratamento:")
print(df_final.isnull().sum())

print("\nShape do dataset final:")
print(df_final.shape)

df_final.head()


# %% [markdown]
# ## Construção e aplicação dos modelos

# %%
from sklearn.model_selection import train_test_split

# %%
X = df_encoded.drop(columns='Concrete compressive strength', axis=1)
y = df_encoded['Concrete compressive strength']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# %% [markdown]
# ## Random Forest Regressor

# %%
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)

print("Random Forest Regressor")
print("R²:", r2_rf)
print("MAE:", mae_rf)


# %% [markdown]
# ## Regressão Linear

# %%
from sklearn.linear_model import LinearRegression

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)

print("\nRegressão Linear")
print("R²:", r2_lr)
print("MAE:", mae_lr)


# %% [markdown]
# ## Comparação dos modelos

# %%
results = pd.DataFrame({
    'Modelo': ['Random Forest', 'Regressão Linear'],
    'R2': [r2_rf, r2_lr],
    'MAE': [mae_rf, mae_lr]
})

results


# %% [markdown]
# ## Importancia e predição

# %%
importances = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

importances.head(10)


# %%
novo_concreto = {
    'Cement': 550,
    'Blast Furnace Slag': 150,
    'Fly Ash': 0,
    'Water': 180,
    'Superplasticizer': 2.5,
    'Coarse Aggregate': 1000,
    'Fine Aggregate': 700,
    'Age': 25
}

novo_df = pd.DataFrame([novo_concreto])

# Aplicar mesma estrutura de colunas
novo_df = pd.get_dummies(novo_df)
novo_df = novo_df.reindex(columns=X.columns, fill_value=0)

# Predição
resistencia_predita = rf_model.predict(novo_df)

print("Resistência estimada do concreto:", resistencia_predita[0])



