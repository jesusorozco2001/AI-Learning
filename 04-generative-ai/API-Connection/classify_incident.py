
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. Localizar y cargar el archivo .env
BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR.parent / "APIs" / ".env"

load_dotenv(dotenv_path=env_path)

# 2. Crear el cliente de OpenAI
client = OpenAI()   # Obtiene la API key de la variable OPEN_AI_KEY

incident = input("Introduce una incidencia: ")

prompt = f"""
Clasifica esta incidencia industrial.

Utiliza exclusivamente estas categorías:
- Mecánica
- Eléctrica
- Instrumentación
- Hidráulica

Si no tienes información suficiente, indícalo.

Incidencia: {incident}
"""

response = client.responses.create(
    model="gpt-5.5",
    input=prompt
)

print(response.output_text)
