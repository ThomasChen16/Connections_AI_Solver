import time

from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.similarity import similarity_matrix, relative_similarity

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve
import solvers.scoring as scoring

from evaluation import evaluate_groups

from experiment import load_dataset, save_results

BEST_CONFIGS = {
    ("MiniLM", "Greedy"): {
        "use_relative": False,
        "cohesion_weight": 0.5
    },
    ("MiniLM", "Constraint-Based"): {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    ("Qwen3", "Greedy"): {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    ("Qwen3", "Constraint-Based"): {
        "use_relative": False,
        "cohesion_weight": 0.0
    }
}

# Tuning weights for scoring
def tune_puzzle(puzzle, model, model_name, weights, use_relative=False):
    words = puzzle["words"]
    correct_groups = puzzle["groups"]
    results = []
    
    # Generate the similarity matrix once
    similarity = similarity_matrix(words, model)
    
    # Apply relative simiarity if True
    if use_relative:
        similarity = relative_similarity(similarity)
    
    original_weight = scoring.COHESION_WEIGHT
    
    try:
        # Tune the cohesion weight by testing each supplied weight below.
        for weight in weights:
            scoring.COHESION_WEIGHT = weight
            
            # Run greedy solver
            start = time.perf_counter()
            greedy_result = greedy_groups(words, similarity)
            greedy_time = time.perf_counter() - start
            
            greedy_predictions = [
                group for group, score in greedy_result
            ]
            
            greedy_correct_count = evaluate_groups(
                greedy_predictions, correct_groups, words
            )
            
            # Run constraint-based solver
            remaining_words = tuple(range(len(words)))
            start = time.perf_counter()
            
            _, constraint_groups = solve(remaining_words, similarity)
            
            constraint_time = time.perf_counter() - start
            
            constraint_correct_count = evaluate_groups(
                constraint_groups, correct_groups, words
            )
            
            # Store results for both solvers
            for solver_name, correct, solver_time in [
                ("Greedy", greedy_correct_count, greedy_time),
                ("Constraint-Based", constraint_correct_count, constraint_time)
            ]:
                results.append({
                    "puzzle_id": puzzle["id"],
                    "model": model_name,
                    "solver": solver_name,
                    "cohesion_weight": weight,
                    "correct_groups": correct,
                    "group_accuracy": correct / 4,
                    "puzzle_solved": correct == 4,
                    "solver_time": solver_time,
                    "similarity_type": "Relative" if use_relative else "Cosine"
                })
            
    finally:
        scoring.COHESION_WEIGHT = original_weight
    
    return results

# Summarize the results of model, solver, and cohension weight
def summarize_tuning(results, weights):
    for model_name in ["MiniLM", "Qwen3"]:
        for solver_name in ["Greedy", "Constraint-Based"]:
            print(f"\nModel: {model_name}, Solver: {solver_name}")
            
            # For each weight
            for weight in weights:
                # Filter results by model, solver, and cohesion weight
                filtered_results = [
                    result for result in results
                    if result["model"] == model_name
                    and result["solver"] == solver_name
                    and result["cohesion_weight"] == weight
                ]
                
                if not filtered_results:
                    continue
                
                total = len(filtered_results)
                    
                correct_count = sum(
                    result["correct_groups"]
                    for result in filtered_results
                )
                
                solved = sum(
                    result["puzzle_solved"]
                    for result in filtered_results
                )

                avg_time = sum(
                    result["solver_time"]
                    for result in filtered_results
                ) / total
                
                # Print results
                print(
                    f"Weight: {weight:.1f} | "
                    f"Groups: {correct_count}/{total * 4} "
                    f"({correct_count / (total * 4):.2%}) | "
                    f"Puzzles: {solved}/{total} "
                    f"({solved / total:.2%}) | "
                    f"Avg solver time: {avg_time:.6f}s"
                )

# Run the cohension tuning with the weights
def run_cohesion_tuning(dataset, models, weights):
    all_results = []
    
    for model_name, model in models.items():
        print(f"\nTuning {model_name}...")
        
        # Enumerate with starting value 1 because puzzle IDs start from 1
        for number, puzzle in enumerate(dataset, 1):
            print(f"Puzzle {number}/{len(dataset)}")
            
            # Run the comparison of scores for the current puzzle and model
            results = tune_puzzle(puzzle, model, model_name, weights)
        
            # Extend to the results list
            all_results.extend(results)
            
            # Save the results in a CSV file to avoid losing data if the program crashes
            save_results(all_results, f'results/cohesion_tuning_{len(dataset)}.csv')
        
    summarize_tuning(all_results, weights)
    
# Run the relative tunning z-score
def run_relative_tuning(dataset, models, weights):
    all_results = []
    
    for model_name, model in models.items():
            print(f"\nRelative tuning {model_name}...")
            
            # Enumerate with starting value 1 because puzzle IDs start from 1
            for number, puzzle in enumerate(dataset, 1):
                print(f"Puzzle {number}/{len(dataset)}")
                
                # Run the comparison of scores for the current puzzle and model
                results = tune_puzzle(puzzle, model, model_name, weights, use_relative=True)
            
                # Extend to the results list
                all_results.extend(results)
                
                # Save the results in a CSV file to avoid losing data if the program crashes
                save_results(all_results, f'results/relative_tuning_{len(dataset)}.csv')
            
    summarize_tuning(all_results, weights)
    
def main():
    # Load the dataset of puzzles
    dataset = load_dataset("data/puzzles.json")
    dataset = dataset[:100]
    
    # Load the models
    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3()
    }

    #weights = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    weights = [0.0, 0.5]

    #run_cohesion_tuning(dataset, models, weights)
    run_relative_tuning(dataset, models, weights)


if __name__ == "__main__":
    main()