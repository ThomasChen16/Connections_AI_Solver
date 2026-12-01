import numpy as np

# Converting embeddings into a cosine similarity matrix
def similarity_matrix(words: list[str], model) -> np.ndarray:
    # Normalized embeddings to 16x16 matrix
    embeddings = model.encode(words, normalize_embeddings=True)
    
    # Convert embeddings into an NumPy array
    embeddings = np.asarray(embeddings)
    
    # Calculate the cosine similarity matrix by multiplying the embeddings with their transpose
    return embeddings @ embeddings.T