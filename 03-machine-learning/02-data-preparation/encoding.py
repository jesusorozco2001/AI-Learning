
import pandas as pd

from sklearn.preprocessing import OneHotEncoder

# 1. Crear un dataset de ejemplo
df = pd.DataFrame({
    "machine_type": ["A", "B", "C", "A", "B", "C", "A"],
    "production_units": [500, 700, 600, 800, 650, 750, 550],
    "energy_kwh": [5800, 7200, 6100, 8100, 6500, 7600, 5900]
})

# 2. Crear el encoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

# 3. Aprender las categorías y transformarlas
encoded = encoder.fit_transform(
    df[["machine_type"]]
)

# 4. Convertir el resultado en DataFrame
encoded_df = pd.DataFrame(
    encoded,
    columns=encoder.get_feature_names_out(["machine_type"]),
    index=df.index
)

# 5. Combinar las variables
df_encoded = pd.concat(
    [df.drop(columns=["machine_type"]), encoded_df],
    axis=1
)

# 6. Mostrar resultados
print("Dataset original:")
print(df)

print("\nCategorías aprendidas:")
print(encoder.categories_)

print("\nDataset codificado:")
print(df_encoded)
