from pathlib import Path

# Obtener la carpeta donde está este script
BASE_DIR = Path(__file__).resolve().parent

# Ruta del informe
report_path = BASE_DIR / "technical_report.txt"

# Leer el contenido
with open(report_path, "r", encoding="utf-8") as file:
    report_text = file.read()

print(report_text)

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# Cargar API key
load_dotenv(BASE_DIR.parent / "APIs" / ".env")

client = OpenAI()

prompt = f"""
Analyze the following technical inspection report.

Extract the requested information.
Use only information explicitly stated in the report.
Do not invent missing values. Use null when information is unavailable.
Do not confuse possible causes with confirmed root causes.
The inspection_date must always use ISO 8601 format: YYYY-MM-DD.
For example, 25 November 2026 must be returned as 2026-11-25.

TECHNICAL REPORT:

{report_text}
"""

# JSON Schema
schema = {
    "type": "object",
    "properties": {
        "report_id": {
            "type": ["string", "null"]
        },
        "turbine_id": {
            "type": ["string", "null"]
        },
        "inspection_date": {
            "type": ["string", "null"]
        },
        "component": {
            "type": ["string", "null"]
        },
        "incident": {
            "type": ["string", "null"]
        },
        "temperature_c": {
            "type": ["number", "null"]
        },
        "alarm_threshold_c": {
            "type": ["number", "null"]
        },
        "power_kw": {
            "type": ["number", "null"]
        },
        "ambient_temperature_c": {
            "type": ["number", "null"]
        },
        "airflow_m3_h": {
            "type": ["number", "null"]
        },
        "possible_causes": {
            "type": "array",
            "items": {
                "type": "string"
            }
        },
        "confirmed_root_cause": {
            "type": "boolean"
        },
        "recommended_actions": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },
    "required": [
        "report_id",
        "turbine_id",
        "inspection_date",
        "component",
        "incident",
        "temperature_c",
        "alarm_threshold_c",
        "power_kw",
        "ambient_temperature_c",
        "airflow_m3_h",
        "possible_causes",
        "confirmed_root_cause",
        "recommended_actions"
    ],
    "additionalProperties": False
}

# Response generation
response = client.responses.create(
    model="gpt-5.5",
    input=prompt,
    text={
        "format": {
            "type": "json_schema",
            "name": "technical_report",
            "strict": True,
            "schema": schema
        }
    }
)

# It converts the JSON response into a Python dictionary
result = json.loads(response.output_text)

from datetime import datetime

# Validar fecha
try:
    datetime.strptime(result["inspection_date"], "%Y-%m-%d")
except ValueError:
    raise ValueError("La fecha debe tener formato YYYY-MM-DD")

# Validar temperaturas
for field in ["temperature_c", "alarm_threshold_c", "ambient_temperature_c"]:
    value = result[field]

    if value is not None and (
        not isinstance(value, (int, float)) or value <= 0
    ):
        raise ValueError(f"Valor no válido en {field}")

# Validar listas
for field in ["possible_causes", "recommended_actions"]:
    if not isinstance(result[field], list):
        raise ValueError(f"{field} debe ser una lista")

    if not all(isinstance(item, str) for item in result[field]):
        raise ValueError(f"Todos los elementos de {field} deben ser textos")

# Validar booleano
if not isinstance(result["confirmed_root_cause"], bool):
    raise ValueError("confirmed_root_cause debe ser booleano")

print("Validación completada correctamente.")

print(json.dumps(result, indent=4, ensure_ascii=False))

output_path = BASE_DIR / "extracted_data.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(result, file, indent=4, ensure_ascii=False)

print(f"Resultados guardados en: {output_path}")