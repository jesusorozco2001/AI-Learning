
from openai import OpenAI


def generate_answer(query, retrieved_documents):

    # Build LLM context
    context_parts = []

    for text, metadata in zip(
        retrieved_documents["documents"][0],
        retrieved_documents["metadatas"][0]
    ):
        context_parts.append(
            f"""
Documento: {metadata['document']}
Página: {metadata['page']}

Contenido:
{text}
"""
        )

    context = "\n---\n".join(context_parts)

    # Generate answer based on context
    client = OpenAI()

    response = client.responses.create(
        model="gpt-5.5",
        instructions="""
        Eres un asistente especializado en responder preguntas
        basadas en documentación proporcionada.

        Debes seguir estas instrucciones:

        1. Responde utilizando exclusivamente la información
           proporcionada en el contexto.

        2. No inventes información ni completes datos
           utilizando conocimientos externos.

        3. Si el contexto no contiene información suficiente,
           indica claramente que no puedes responder
           con la documentación disponible.

        4. Siempre que utilices información del contexto,
           cita el documento y la página correspondientes.

        5. No inventes referencias ni cites páginas
           que no hayas utilizado.

        6. Responde de forma clara, precisa y estructurada.
        """,
        input=f"""
CONTEXT:
{context}

QUESTION:
{query}
"""
    )

    return response.output_text
