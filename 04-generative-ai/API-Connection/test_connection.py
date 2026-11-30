import os
from pathlib import Path
from dotenv import load_dotenv

# Obtener la carpeta donde está este script
BASE_DIR = Path(__file__).resolve().parent

# Localizar el archivo .env
env_path = BASE_DIR.parent / "APIs" / ".env"

# Cargar las variables
load_dotenv(dotenv_path=env_path)

# Obtener la API key
api_key = os.getenv("OPENAI_API_KEY")

# Comprobar
print("¿Existe el archivo .env?:", env_path.exists())

if api_key:
    print("API key cargada correctamente")
else:
    print("ERROR: No se ha encontrado la API key")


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
