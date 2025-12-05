# ============================================
# Análisis de deserción universitaria
# Dataset: datasetStudents.csv
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Lectura del dataset
# -----------------------------
# Ajusta la ruta si tu archivo está en otra carpeta
df = pd.read_csv("datasetStudents.csv", sep=";")

print("Dimensiones del dataset:", df.shape)
print("\nColumnas:")
print(df.columns.tolist())

print("\nValores únicos de la variable objetivo (Target):")
print(df["Target"].value_counts())

# -----------------------------
# 2. Estadísticos descriptivos generales
# -----------------------------
print("\nDescripción estadística general (numéricas):")
print(df.describe())

# Selección de variables clave para comparar por estado del estudiante
vars_clave = [
    "Previous qualification (grade)",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Age at enrollment"
]

print("\nDescripción por grupo (Target) para variables clave:")
group_stats = df.groupby("Target")[vars_clave].describe().round(2)
print(group_stats)

# -----------------------------
# 3. Visualización 1:
#    Distribución de la variable Target
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Target")
plt.title("Distribución de estados de los estudiantes")
plt.xlabel("Estado (Target)")
plt.ylabel("Cantidad")
plt.tight_layout()
plt.savefig("1")


# -----------------------------
# 4. Visualización 2:
#    Calificación previa vs Target
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,
            x="Target",
            y="Previous qualification (grade)")
plt.title("Calificación previa según estado del estudiante")
plt.xlabel("Estado (Target)")
plt.ylabel("Previous qualification (grade)")
plt.tight_layout()
plt.savefig("2")

# -----------------------------
# 5. Visualización 3:
#    Calificación de admisión vs Target
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,
            x="Target",
            y="Admission grade")
plt.title("Calificación de admisión según estado del estudiante")
plt.xlabel("Estado (Target)")
plt.ylabel("Admission grade")
plt.tight_layout()
plt.savefig("3")


# -----------------------------
# 6. Visualización 4:
#    Desempeño 1er semestre vs Target
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,
            x="Target",
            y="Curricular units 1st sem (grade)")
plt.title("Desempeño 1er semestre según estado del estudiante")
plt.xlabel("Estado (Target)")
plt.ylabel("Curricular units 1st sem (grade)")
plt.tight_layout()
plt.savefig("4")


# -----------------------------
# 7. Visualización 5:
#    Desempeño 2º semestre vs Target
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,
            x="Target",
            y="Curricular units 2nd sem (grade)")
plt.title("Desempeño 2º semestre según estado del estudiante")
plt.xlabel("Estado (Target)")
plt.ylabel("Curricular units 2nd sem (grade)")
plt.tight_layout()
plt.savefig("5")

# -----------------------------
# 8. Visualización 6:
#    Edad al ingreso por Target (distribución)
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,
            x="Target",
            y="Age at enrollment")
plt.title("Edad al ingreso según estado del estudiante")
plt.xlabel("Estado (Target)")
plt.ylabel("Age at enrollment")
plt.tight_layout()
plt.savefig("6")

# -----------------------------
# 9. Visualización 7:
#    Mapa de correlación de variables numéricas
# -----------------------------
# Selección automática de columnas numéricas
numeric_df = df.select_dtypes(include=["int64", "float64"])

plt.figure(figsize=(12, 9))
corr = numeric_df.corr()
sns.heatmap(corr,
            cmap="viridis",
            linewidths=0.5)
plt.title("Mapa de correlación (variables numéricas)")
plt.tight_layout()
plt.savefig("7")


