# Investiagte embedding quality, scoring effectiveness, and experimental results
import numpy as np
from itertools import combinations

from experiment import load_dataset, save_results

from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.similarity import similarity_matrix

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve
from solvers.scoring import group_score

from evaluation import evaluate_groups

# Experiment 1: Ground truth vs. predicted groups
# Determines whether the search algorithm is working correctly and whether the scoring function favors incorrect solutions
def ground_truth_score(words, correct_groups, similarity):
    total_score = 0
    
    # Calculate the total similarity score for all correct groups
    for group in correct_groups:
        # Generate a tuple of indices for the words in the group
        indices = tuple(
            words.index(word) for word in group['words']
        )
        
        # Calculate the score for the group using the similarity matrix
        total_score += group_score(indices, similarity)
    
    return total_score

# Compare the similarity scores of the ground truth groups and the predicted groups
def compare_scores(puzzle, model, model_name, lowercase=False):
    words = puzzle['words']
    correct_groups = puzzle['groups']
    
    # Use normalized words only for embeddings; keep original words for scoring and evaluation.
    input_words = [word.lower() for word in words] if lowercase else words
    
    similarity = similarity_matrix(input_words, model)
    
    # Ground-truth score
    truth_score = ground_truth_score(words, correct_groups, similarity)
    
    # Greedy solver score
    greedy_result = greedy_groups(words, similarity)
    
    greedy_predictions = [
        group for group, score in greedy_result
    ]
    
    greedy_score = sum(
        score for group, score in greedy_result
    )
    
    # Constraint-based solver score
    remaining_words = tuple(range(len(words)))
    
    constraint_score, constraint_groups = solve(remaining_words, similarity)
    
    # Allow a tiny rounding difference in the solver scores.
    tolerance = 1e-6

    # The exact constraint solver should not score worse than the greedy solver.
    assert constraint_score >= greedy_score - tolerance, \
        "Constraint score is lower than greedy score"

    # The exact solver should also not score worse than the correct solution.
    assert constraint_score >= truth_score - tolerance, \
        "Constraint score is lower than ground-truth score"
        
        
    # Evaluate the number of correctly predicted groups
    greedy_correct = evaluate_groups(
        greedy_predictions, correct_groups, words
    )
    
    constraint_correct = evaluate_groups(
        constraint_groups, correct_groups, words
    )
    
    return {
        "puzzle_id": puzzle["id"],
        "model": model_name,
        "ground_truth_score": float(truth_score),
        "greedy_score": float(greedy_score),
        "constraint_score": float(constraint_score),
        "greedy_correct": greedy_correct,
        "constraint_correct": constraint_correct,
        "score_gap": float(constraint_score - truth_score),
        "input_format": "Lowercase" if lowercase else "Uppercase"
    }


# Experiment 2: Uppercase vs. Lowercase
# Determine whether changing the input from APPLE to apple improves embedding quality and grouping accuracy
def compare_upper_lower(puzzle, model, model_name):
    # Compare scores for uppercase input
    upper_results = compare_scores(puzzle, model, model_name, lowercase=False)
    
    # Compare scores for lowercase input
    lower_results = compare_scores(puzzle, model, model_name, lowercase=True)
    
    return [upper_results, lower_results]

# Summarize the results of the uppercase vs. lowercase comparison
def summarize_upper_lower(results):
    for model_name in ["MiniLM", "Qwen3"]:
        for input_format in ["Uppercase", "Lowercase"]:
            
            # Filter results for the current model and input format
            filtered_results = [
                result for result in results
                if result["model"] == model_name and result["input_format"] == input_format
            ]
            
            if not filtered_results:
                continue
            
            total_puzzles = len(filtered_results)
            total_groups = total_puzzles * 4  # Each puzzle has 4 groups
            
            # Total number of correctly predicted groups across these puzzles
            greedy_correct = sum(result["greedy_correct"] for result in filtered_results)
            constraint_correct = sum(result["constraint_correct"] for result in filtered_results)
            
            # Number of solved puzzles
            greedy_solved = sum(
                result["greedy_correct"] == 4
                for result in filtered_results
            )
            
            constraint_solved = sum(
                result["constraint_correct"] == 4
                for result in filtered_results
            )
            
            # Print
            print(f"\nModel: {model_name}")
            print(f"Input Format: {input_format}")
            print(f"Total Puzzles: {total_puzzles}")

            print(f"Greedy Group Accuracy: "
                  f"{greedy_correct / total_groups:.2%}")

            print(f"Constraint Group Accuracy: "
                  f"{constraint_correct / total_groups:.2%}")

            print(f"Greedy Puzzle Accuracy: "
                  f"{greedy_solved / total_puzzles:.2%}")

            print(f"Constraint Puzzle Accuracy: "
                  f"{constraint_solved / total_puzzles:.2%}")
        

# Experiment 3: Positive vs negative pair similarity
# Measure how efffectively each embedding model distinguishes words belonging to the same category from words belonging to different categories
# Assign category to word
def create_category_map(correct_groups):
    category_map = {}
    
    # Assign category label to the word
    for index, group in enumerate(correct_groups):
        for word in group["words"]:
            category_map[word] = index
    
    return category_map

# Gen
def analyze_pair_similarity(puzzle, model, model_name):
    words = puzzle["words"]
    correct_group = puzzle["groups"]
    
    # Generate the simialrity_matrix
    similarity = similarity_matrix(words, model)
    
    # Map each word to its correct category
    category_map = create_category_map(correct_group)
    
    positive_pairs = []
    negative_pairs = []
    
    # Generate every unique pair fo words indicies
    for i, j in combinations(range(len(words)), 2):
        
        # Get the pairwise similarity score between words[i] and words[j]
        score = similarity[i][j]
        
        # Determine whether both words belong to the same category
        if category_map[words[i]] == category_map[words[j]]:
            positive_pairs.append(score)
        else:
            negative_pairs.append(score)
            
    # Verify the expected number of pairs
    assert len(positive_pairs) == 24
    assert len(negative_pairs) == 96
    
    # Calculate mean similarities
    positive_mean = np.mean(positive_pairs)
    negative_mean = np.mean(negative_pairs)
    
    return {
        "puzzle_id": puzzle["id"],
        "model": model_name,
        "positive_mean": float(positive_mean),
        "negative_mean": float(negative_mean),
        "positive_std": float(np.std(positive_pairs)),
        "negative_std": float(np.std(negative_pairs)),
        "separation_gap": float(positive_mean - negative_mean)
    }
            
# Summarize the results of the same category score vs different category scores
def summarize_pair_similarity(results):
    for model_name in ["MiniLM", "Qwen3"]:
        # Filter results for the current model and input format
        filtered_results = [
            result for result in results
            if result["model"] == model_name
        ]
        
        if not filtered_results:
            continue
        
        # Get the positive mean score for model
        positive_mean = np.mean([
            result["positive_mean"]
            for result in filtered_results
        ])
        
        # Get the negative mean score for model
        negative_mean = np.mean([
            result["negative_mean"]
            for result in filtered_results
        ])
        
        # Difference
        separation_gap = positive_mean - negative_mean
        
        # Get the std for positive and negative for model
        positive_std = np.mean([
            result["positive_std"]
            for result in filtered_results
        ])
        
        negative_std = np.mean([
            result["negative_std"]
            for result in filtered_results
        ])
        
        # Print results
        print(f"\nModel: {model_name}")
        print(f"Total Puzzles: {len(filtered_results)}")
        print(f"Positive Mean: {positive_mean:.4f}")
        print(f"Negative Mean: {negative_mean:.4f}")
        print(f"Average Positive Std: {positive_std:.4f}")
        print(f"Average Negative Std: {negative_std:.4f}")
        print(f"Separation Gap: {separation_gap:.4f}")
        
        
# Experiment 1 run to generate results       
def run_score_analysis(dataset, models):
    all_results = []
        
    # Run each puzzle with each model with both solvers
    for model_name, model in models.items():
        print(f"\nAnalyzing {model_name}...")
        
        # Enumerate with starting value 1 because puzzle IDs start from 1
        for number, puzzle in enumerate(dataset, 1):
            # Run the comparison of scores for the current puzzle and model
            result = compare_scores(puzzle, model, model_name)
        
            # Append to the results list
            all_results.append(result)
            
            # Print the result for the current puzzle 
            print(f"\nPuzzle {number}/{len(dataset)}")
            print(f"Ground Truth: {result['ground_truth_score']:.4f}")
            print(f"Greedy Score: {result['greedy_score']:.4f}")
            print(f"Constraint Score: {result['constraint_score']:.4f}")
            print(f"Score Gap: {result['score_gap']:.4f}")
            print(f"Greedy Correct: {result['greedy_correct']}/4")
            print(f"Constraint Correct: {result['constraint_correct']}/4")
            
            # Save the results in a CSV file to avoid losing data if the program crashes
            save_results(all_results, f'results/score_analysis_{len(dataset)}.csv')

# Experiment 2 run to generate results
def run_capitalization_analysis(dataset, models):
    all_results = []
            
    # Run each puzzle with each model with both solvers
    for model_name, model in models.items():
        print(f"\nAnalyzing {model_name}...")
        
        # Enumerate with starting value 1 because puzzle IDs start from 1
        for number, puzzle in enumerate(dataset, 1):
            print(f"Puzzle {number}/{len(dataset)}")
            
            # Run the comparison of scores for the current puzzle and model
            results = compare_upper_lower(puzzle, model, model_name)
        
            # Extend to the results list
            all_results.extend(results)
            
            # Save the results in a CSV file to avoid losing data if the program crashes
            save_results(all_results, f'results/capitalization_analysis_{len(dataset)}.csv')
        
    summarize_upper_lower(all_results)
    
# Experim,ent 3 run to generate results
def run_pair_analysis(dataset, models):
    all_results = []
    
    # Rune ach puzzle with each modelw ith bot solvers
    for model_name, model in models.items():
        print(f"\nAnalyzing {model_name}...")
        
        # Enumerate with starting value 1 because puzzle IDs start from 1
        for number, puzzle in enumerate(dataset, 1):
            print(f"Puzzle {number}/{len(dataset)}")
            
            # Run the pair similarity score for the current puzzle and model
            result = analyze_pair_similarity(
                puzzle, model, model_name
            )
            
            # Append to the results list
            all_results.append(result)
            
            # Save the results in a CSV file to avoid losing data if the program crashes
            save_results(all_results, f'results/pair_analysis_{len(dataset)}.csv')
    
    summarize_pair_similarity(all_results)
            
def main():
    # Load the dataset of puzzles
    dataset = load_dataset("data/puzzles.json")
    dataset = dataset[:100]
    
    # Load the models
    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3()
    }
    
    # Select experiment to run
    # run_score_analysis(dataset, models)
    # run_capitalization_analysis(dataset, models)
    run_pair_analysis(dataset, models)
    
if __name__ == "__main__":
    main()    