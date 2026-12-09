
import numpy as np
from openai import OpenAI


def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def mmr_score(relevance, redundancy, lambda_param):

    return lambda_param * relevance - (1 - lambda_param) * redundancy


def retrieve_documents(query, collection, n_results=5, fetch_k=20):

    # Validate query
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    # Validate number of results
    if fetch_k <= 0:
        raise ValueError("fetch_k must be greater than zero")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero")

    total_documents = collection.count()

    if total_documents == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
            "ids": [[]]
        }

    fetch_k = min(fetch_k, total_documents)
    n_results = min(n_results, fetch_k)

    # Create embedding for the query
    client = OpenAI()

    query_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )

    query_embedding = query_response.data[0].embedding

    # Retrieve candidates from Chroma
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=fetch_k,
        include=["embeddings", "documents", "metadatas", "distances"]
    )

    # Calculate cosine similarity for each retrieved document
    candidates = []

    for i, embedding in enumerate(results["embeddings"][0]):

        similarity = cosine_similarity(query_embedding, embedding)

        candidates.append({
            "index": i,
            "similarity": similarity
        })

    # Select the first candidate based on relevance
    highest_similarity = float("-inf")
    selected_candidate = None

    for candidate in candidates:

        if candidate["similarity"] > highest_similarity:

            highest_similarity = candidate["similarity"]
            selected_candidate = candidate

    if selected_candidate is None:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
            "ids": [[]]
        }

    selected_indices = [selected_candidate["index"]]

    # Initialize remaining candidates
    candidate_indices = [
        candidate["index"]
        for candidate in candidates
        if candidate["index"] != selected_candidate["index"]
    ]

    # Set MMR parameter
    lambda_param = 0.5

    # Calculate initial MMR scores
    for candidate_index in candidate_indices:

        candidate_embedding = results["embeddings"][0][candidate_index]

        similarities_selected = []

        for selected_index in selected_indices:

            selected_embedding = results["embeddings"][0][selected_index]

            similarity = cosine_similarity(
                candidate_embedding,
                selected_embedding
            )

            similarities_selected.append(similarity)

        redundancy = max(similarities_selected)

        candidate_data = next(
            candidate for candidate in candidates
            if candidate["index"] == candidate_index
        )

        relevance = candidate_data["similarity"]

        candidate_data["mmr"] = mmr_score(
            relevance,
            redundancy,
            lambda_param
        )

    # Iterative MMR selection
    for _ in range(n_results - 1):

        highest_mmr = float("-inf")
        selected = None

        for candidate in candidates:

            if candidate["index"] not in selected_indices:

                if candidate["mmr"] > highest_mmr:

                    highest_mmr = candidate["mmr"]
                    selected = candidate["index"]

        if selected is None:
            break

        selected_indices.append(selected)
        candidate_indices.remove(selected)

        # Update MMR scores for remaining candidates
        for candidate_index in candidate_indices:

            candidate_embedding = results["embeddings"][0][candidate_index]

            similarities_selected = []

            for selected_index in selected_indices:

                selected_embedding = results["embeddings"][0][selected_index]

                similarity = cosine_similarity(
                    candidate_embedding,
                    selected_embedding
                )

                similarities_selected.append(similarity)

            redundancy = max(similarities_selected)

            candidate_data = next(
                candidate for candidate in candidates
                if candidate["index"] == candidate_index
            )

            relevance = candidate_data["similarity"]

            candidate_data["mmr"] = mmr_score(
                relevance,
                redundancy,
                lambda_param
            )

    # Retrieve selected documents and metadata
    selected_results = {
        "documents": [[results["documents"][0][i] for i in selected_indices]],
        "metadatas": [[results["metadatas"][0][i] for i in selected_indices]],
        "distances": [[results["distances"][0][i] for i in selected_indices]],
        "ids": [[results["ids"][0][i] for i in selected_indices]]
    }

    return selected_results


def filter_results(results, threshold):

    documents_filtered = []
    metadatas_filtered = []
    distances_filtered = []

    for i in range(len(results["distances"][0])):

        if results["distances"][0][i] <= threshold:

            documents_filtered.append(results["documents"][0][i])
            metadatas_filtered.append(results["metadatas"][0][i])
            distances_filtered.append(results["distances"][0][i])

    results_filtered = {
        "documents": [documents_filtered],
        "metadatas": [metadatas_filtered],
        "distances": [distances_filtered],
        "ids": [[
            results["ids"][0][i]
            for i in range(len(results["distances"][0]))
            if results["distances"][0][i] <= threshold
        ]]
    }

    return results_filtered
