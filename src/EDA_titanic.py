import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Definición de la fuente de datos
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

# ==============================================================================
# 1. CARGA Y LIMPIEZA DE DATOS (DATA WRANGLING)
# ==============================================================================

# Cargar el dataset en un DataFrame de Pandas
df = pd.read_csv(URL)

# 1.1 Diagnóstico de valores nulos
# df.info() mostraría el resumen de columnas y tipos de datos
# El conteo de nulos revela las columnas a tratar: Age, Cabin, Embarked
print("\n--- Conteo de Nulos Antes de la Imputación ---")
print(df.isnull().sum())

# 1.2 Imputación de variables numéricas: 'Age'
# Se usa la mediana (28.0) en lugar de la media para evitar el sesgo de outliers (bebés/ancianos).
mediana_edad = df['Age'].median()
df['Age'].fillna(mediana_edad, inplace=True)

# 1.3 Imputación de variables categóricas: 'Embarked'
# Se usa la moda (el valor más frecuente) ya que es la mejor opción para pocos nulos en variables categóricas.
moda_embarked = df['Embarked'].mode()[0]
df['Embarked'].fillna(moda_embarked, inplace=True)

# 1.4 Manejo de columna con alta cantidad de nulos: 'Cabin'
# La columna se elimina por tener ~77% de valores faltantes.
df.drop('Cabin', axis=1, inplace=True)

# 1.5 Eliminación de duplicados
# Se eliminan filas idénticas (aunque el set del Titanic no suele tener duplicados completos)
df.drop_duplicates(inplace=True) 

# 1.6 Verificación de limpieza
print("\n--- Conteo de Nulos Después de la Limpieza ---")
print(df.isnull().sum())


# ==============================================================================
# 2. ANÁLISIS EXPLORATORIO DE DATOS (EDA) - VARIABLES CATEGRÓRICAS
# ==============================================================================

# 2.1 Visualización de la supervivencia por variables principales (Sexo, Clase, Puerto)
# Se usa plt.subplots para crear una figura con 3 gráficos de barras para comparación.
fig, axes = plt.subplots(1, 3, figsize=(18, 5)) 
sns.set_style('whitegrid')

# Gráfico 1: Supervivencia por Género
sns.barplot(x='Sex', y='Survived', data=df, ax=axes[0])
axes[0].set_title("1. Supervivencia por Género")
axes[0].set_ylabel("Tasa de Supervivencia Promedio") 
axes[0].set_xlabel("Género (Sex)")

# Gráfico 2: Supervivencia por Clase (Pclass)
sns.barplot(x='Pclass', y='Survived', data=df, ax=axes[1])
axes[1].set_title("2. Supervivencia por Clase (Pclass)")
axes[1].set_ylabel("") 
axes[1].set_xlabel("Clase de Pasajero (1ª, 2ª, 3ª)")

# Gráfico 3: Supervivencia por Puerto de Embarque (Embarked)
sns.barplot(x="Embarked", y="Survived", data=df, ax=axes[2])
axes[2].set_title("3. Supervivencia por Puerto de Embarque")
axes[2].set_ylabel("") 
axes[2].set_xlabel("Puerto de Embarque (S, C, Q)")

plt.tight_layout()
plt.show()


# ==============================================================================
# 3. ANÁLISIS EXPLORATORIO DE DATOS (EDA) - VARIABLES NUMÉRICAS
# ==============================================================================

# 3.1 Visualización de la distribución de Edad y Tarifa respecto a Supervivencia
fig, axes = plt.subplots(1, 2, figsize=(14, 5)) 

# Gráfico 4: Distribución de Edad vs. Supervivencia
# Se usa un histograma para ver la densidad de población de sobrevivientes (Sí/Azul) vs. fallecidos (No/Naranja).
sns.histplot(data=df, x='Age', hue='Survived', kde=True, bins=30, ax=axes[0]) 
axes[0].set_title('4. Distribución de Edad por Supervivencia')
axes[0].set_xlabel('Edad')
axes[0].set_ylabel('Conteo de Pasajeros')
axes[0].legend(title='Sobrevivió', labels=['No', 'Sí'])

# Gráfico 5: Distribución de Tarifa vs. Supervivencia
# Se limita el eje X a 100 para visualizar mejor el grueso de los datos.
sns.histplot(data=df, x='Fare', hue='Survived', kde=True, bins=50, ax=axes[1])
axes[1].set_title('5. Distribución de Tarifa (Fare) por Supervivencia')
axes[1].set_xlabel('Tarifa del Billete')
axes[1].set_ylabel('')
axes[1].set_xlim(0, 100) 
axes[1].legend(title='Sobrevivió', labels=['No', 'Sí'])

plt.tight_layout()
plt.show()


# ==============================================================================
# 4. INGENIERÍA DE CARACTERÍSTICAS Y ANÁLISIS CRUZADO AVANZADO
# ==============================================================================

# 4.1 Análisis cruzado: Supervivencia por Clase y Género
# Se comprueba la efectividad del protocolo "Mujeres y Niños Primero" en diferentes clases.
plt.figure(figsize=(8, 6))
sns.barplot(x='Pclass', y='Survived', hue='Sex', data=df)
plt.title('6. Tasa de Supervivencia por Clase y Género (Factores Cruzados)')
plt.xlabel('Clase de Pasajero (Pclass)')
plt.ylabel('Tasa de Supervivencia Promedio')
plt.legend(title='Género')
plt.show()


# 4.2 Creación de una nueva variable: Tamaño de la Familia (FamilyType)
# FamilySize es SibSp (hermanos/cónyuges) + Parch (padres/hijos) + 1 (el propio pasajero).
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Se categoriza FamilySize en tres tipos para analizar el impacto del tamaño del grupo.
def get_family_type(size):
    if size == 1:
        return 'Solo'
    elif size > 1 and size <= 4:
        return 'Pequeña'  # Tamaño óptimo de supervivencia
    else:
        return 'Grande'  # Grupos grandes

df['FamilyType'] = df['FamilySize'].apply(get_family_type)

# 4.3 Visualización de la Supervivencia por Tipo de Familia
plt.figure(figsize=(7, 5))
sns.barplot(x='FamilyType', y='Survived', data=df, 
            order=['Solo', 'Pequeña', 'Grande']) # Orden lógico de las categorías
plt.title('7. Tasa de Supervivencia por Tipo de Viaje/Familia')
plt.xlabel('Tipo de Viaje (Tamaño de Familia)')
plt.ylabel('Tasa de Supervivencia Promedio')
plt.show()