# Compare predicted groups to correct groups and return the number of correctly predicted groups
def evaluate_groups(predicted_groups, correct_groups, words):
    correct_count = 0
    
    # Convert correct_groups to a set of words (order doesn't matter)
    actual_groups = [
        set(group['words'])
        for group in correct_groups
    ]
    
    # Convert predicted_groups to a set of words (order doesn't matter)
    for group in predicted_groups:
        predicted_words = set(
            words[i] for i in group
        )
    
        # Count the number of correctly predicted groups
        if predicted_words in actual_groups:
            correct_count += 1
    
    return correct_count
    
    