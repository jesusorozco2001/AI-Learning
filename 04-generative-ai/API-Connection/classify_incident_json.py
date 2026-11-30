import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APIStatusError
)

# 1. Cargar API key
BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR.parent / "APIs" / ".env"
load_dotenv(dotenv_path=env_path)

# 2. Crear cliente
client = OpenAI()

# 3. Solicitar incidencia
incident = input("Introduce una incidencia: ").strip()

if not incident:
    print("Error: debes introducir una incidencia.")

else:
    # 4. Construir prompt
    prompt = f"""
    Clasifica esta incidencia industrial.

    Categorías permitidas:
    - Mecánica
    - Eléctrica
    - Instrumentación
    - Hidráulica

    Si no tienes información suficiente, utiliza
    "Información insuficiente".

    No inventes causas ni averías.

    Incidencia: {incident}
    """

    # 5. Enviar solicitud con esquema JSON
    try:
        response = client.responses.create(
            model="gpt-5.5",
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "incident_classification",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "category": {
                                "type": "string",
                                "enum": [
                                    "Mecánica",
                                    "Eléctrica",
                                    "Instrumentación",
                                    "Hidráulica",
                                    "Información insuficiente"
                                ]
                            },
                            "summary": {
                                "type": "string"
                            }
                        },
                        "required": ["category", "summary"],
                        "additionalProperties": False
                    }
                }
            }
        )

        # 6. Obtener respuesta
        result = json.loads(response.output_text)

        # 7. Mostrar información
        print("\nCategoría:", result["category"])
        print("Resumen:", result["summary"])

    except AuthenticationError:
        print("Error: API key incorrecta.")

    except RateLimitError:
        print("Error: límite de solicitudes alcanzado.")

    except APIConnectionError:
        print("Error: no se pudo conectar con OpenAI.")

    except APIStatusError as error:
        print("Error del servidor:", error.status_code)

print("\nConsumo de tokens:")
print("Input:", response.usage.input_tokens)
print("Output:", response.usage.output_tokens)
print("Total:", response.usage.total_tokens)