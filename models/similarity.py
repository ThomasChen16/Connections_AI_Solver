import numpy as np

# Converting embeddings into a cosine similarity matrix
def similarity_matrix(words: list[str], model) -> np.ndarray:
    # Normalized embeddings to 16x16 matrix
    embeddings = model.encode(words, normalize_embeddings=True)
    
    # Convert embeddings into an NumPy array
    embeddings = np.asarray(embeddings)
    
    # Calculate the cosine similarity matrix by multiplying the embeddings with their transpose
    return embeddings @ embeddings.T


# Calculate each word's similarity z-scores relative to its other words
def relative_similarity(similarity: np.ndarray) -> np.ndarray:
    # `similarity` is an n-by-n matrix, so n is its number of rows (words).
    n = similarity.shape[0]
    
    relative = np.zeros((n, n), dtype=float)
    
    for i in range(n):
        # Exclude the word's similarity to itself
        scores = np.delete(similarity[i], i)
        
        # Calculate mean and std of the scores
        mean = np.mean(scores)
        std = np.std(scores)
        
        # Prevent division of 0
        if std < 1e-8:
            continue
        
        # Calculate z-score
        relative[i] = (similarity[i] - mean) / std
    
    # Make the matrix symmetric
    relative = (relative + relative.T) / 2
    
    # Remove self-similarity
    np.fill_diagonal(relative, 0)
    
    return relative
        
        