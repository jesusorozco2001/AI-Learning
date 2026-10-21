import pandas as pd

datos = pd.DataFrame({
    "zona": ["Norte", "Norte", "Sur", "Sur", "Norte"],
    "mes": ["Enero", "Febrero", "Enero", "Febrero", "Enero"],
    "consumo_kwh": [600, 700, 800, 900, 500]
})

grupos = datos.groupby(["zona", "mes"])["consumo_kwh"]

media_consumo = grupos.mean()
print(f"Media de consumo por zona y mes:\n{media_consumo}")