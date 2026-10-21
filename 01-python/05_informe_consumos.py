
import pandas as pd

datos = pd.read_csv("consumos.csv")

# 1. Convertir consumo a numérico
datos["consumo_kwh"] = pd.to_numeric(
    datos["consumo_kwh"],
    errors="coerce"
)

# 2. Identificar consumos válidos
datos["valido"] = (
    datos["consumo_kwh"].notna()
    & (datos["consumo_kwh"] >= 0)
)

# 3. Calcular estadísticas de los datos válidos
consumos_validos = datos.loc[datos["valido"], "consumo_kwh"]

if not consumos_validos.empty:
    print("Consumo total:", consumos_validos.sum(), "kWh")
    print("Consumo medio:", consumos_validos.mean(), "kWh")
    print("Consumo máximo:", consumos_validos.max(), "kWh")
    print("Consumo mínimo:", consumos_validos.min(), "kWh")
else:
    print("No hay consumos válidos para analizar.")

# 4. Clasificar las instalaciones
datos["estado"] = "Normal"
datos.loc[datos["consumo_kwh"] > 700, "estado"] = "Elevado"
datos.loc[~datos["valido"], "estado"] = "Inválido"

# 5. Mostrar y exportar el informe
print(datos)

datos.to_csv("informe_consumos.csv", index=False)
