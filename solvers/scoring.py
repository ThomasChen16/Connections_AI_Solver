from itertools import combinations

COHESION_WEIGHT = 0.2

# Calculate the average pairwise similarity for a given group of words
def group_score(group, similarity):
    # Get all pairwise simialrity scores
    scores = [
        similarity[i][j]
        for i, j in combinations(group, 2)
    ]
    
    # Calculate average and minimum similarity
    mean_score = sum(scores) / len(scores)
    min_score = min(scores)
    
    # Combine average similarity and group cohension
    # New scoring function to bias it more towards stronger relationships with all words in the group rather than just pairs
    return (
        (1 - COHESION_WEIGHT) * mean_score + COHESION_WEIGHT * min_score
    )
    
    pairs = list(combinations(group, 2))
    
    # Calculate the total similarity for all pairs in the group
    # Similarity matrix where similarity[i][j] represents the similarity between the i-th and j-th word in the group
    total = sum(
        similarity[i][j] for i, j in pairs
    )
    
    # Return the average similarity for the group
    return total / len(pairs)