import pandas as pd

datos = pd.DataFrame({
    "instalacion": ["A", "B", "C", "D", "E"],
    "consumo_kwh": [600, -50, None, 850,  "error"]
})

datos["consumo_kwh"] = pd.to_numeric(
    datos["consumo_kwh"],
    errors="coerce"
)

datos["valido"] = True

datos["valido"] = (
    datos["consumo_kwh"].notna()
    & (datos["consumo_kwh"] >= 0)
)

datos_validos = datos[datos["valido"] == True]
datos_invalidos = datos[datos["valido"] == False]

print(f"Datos válidos: {(datos_validos)}")
print(f"Datos inválidos: {(datos_invalidos)}")