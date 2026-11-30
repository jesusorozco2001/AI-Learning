
import json
from openai import OpenAI

client = OpenAI()

# 1. Función que ejecutará Python
def obtener_produccion_media(turbina_id, horas):
    """
    Devuelve la producción media de una turbina.
    Simulamos una consulta a una base de datos.
    """

    datos = {
        "R80711": 850,
        "R80712": 920,
        "R80713": 780
    }

    if turbina_id not in datos:
        return {"error": "Turbina no encontrada"}

    return {
        "turbina_id": turbina_id,
        "horas_consultadas": horas,
        "produccion_media_kw": datos[turbina_id]
    }


# 2. Definimos la herramienta que el modelo puede utilizar
tools = [
    {
        "type": "function",
        "name": "obtener_produccion_media",
        "description": (
            "Consulta la producción media en kW "
            "de una turbina durante un número de horas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "turbina_id": {
                    "type": "string",
                    "description": "Identificador de la turbina"
                },
                "horas": {
                    "type": "integer",
                    "description": "Número de horas a consultar"
                }
            },
            "required": ["turbina_id", "horas"],
            "additionalProperties": False
        },
        "strict": True
    }
]


# 3. Enviamos la pregunta al modelo
response = client.responses.create(
    model="gpt-5.5",
    input=(
        "¿Cuál ha sido la producción media de la turbina "
        "R80711 durante las últimas 24 horas?"
    ),
    tools=tools
)


# 4. Comprobamos si el modelo solicita ejecutar una función
for item in response.output:

    if item.type == "function_call":

        function_name = item.name
        arguments = json.loads(item.arguments)

        if function_name == "obtener_produccion_media":
            resultado = obtener_produccion_media(**arguments)

            # 5. Enviamos el resultado al modelo
            final_response = client.responses.create(
                model="gpt-5.5",
                previous_response_id=response.id,
                input=[{
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(resultado)
                }],
                tools=tools
            )

            print(final_response.output_text)
