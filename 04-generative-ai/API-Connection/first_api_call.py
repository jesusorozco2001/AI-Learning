from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. Localizar y cargar el archivo .env
BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR.parent / "APIs" / ".env"

load_dotenv(dotenv_path=env_path)

# 2. Crear el cliente de OpenAI
client = OpenAI()

# 3. Enviar una solicitud al modelo
response = client.responses.create(
    model="gpt-5.5",
    input="Explica brevemente qué es una bomba de calor industrial."
)

# 4. Mostrar la respuesta
print(response.output_text)