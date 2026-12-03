# Collect accuracy, similarity score, and execultion times for each model and solver combination
import json
import csv
import time
from pathlib import Path

from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.similarity import similarity_matrix

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve

from evaluation import evaluate_groups

# Load dataset
def load_dataset(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

# Test the models and solvers with dataset
def run_puzzle(puzzle, model, model_name):
    words = puzzle['words']
    correct_groups = puzzle['groups']
    
    results = []
    
    # Measure embedding generation time
    start_time = time.perf_counter()
    
    # Generate the similarity matrix for the words
    similarity = similarity_matrix(words, model)
    
    # Measure embedding generation time
    embedding_time = time.perf_counter() - start_time
    
    # Run greedy baseline solver
    start_time = time.perf_counter()
    
    greedy_results = greedy_groups(words, similarity)
        
    # Measure greedy solver time
    greedy_time = time.perf_counter() - start_time
    
    # Extract group and score from greedy results
    greedy_predictions = [
        group for group, score in greedy_results
    ]
    
    greedy_score = sum(
        score for group, score in greedy_results
    )
    
    # Evaluate greedy predictions
    greedy_correct_count = evaluate_groups(greedy_predictions, correct_groups, words)
    
    # Run constraint-based solver
    # Generate a tuple of indices for the remaining words
    remaining_words = tuple(range(len(words)))
    
    start_time = time.perf_counter()
    
    # Run the constraint-based solver to find the best groups
    constraint_score, constraint_groups = solve(remaining_words, similarity)
    
    # Measure constraint-based solver time
    constraint_time = time.perf_counter() - start_time
    
    # Evaluate constraint-based predictions
    constraint_correct_count = evaluate_groups(constraint_groups, correct_groups, words)
        
    # Store greedy results
    results.append({
        "puzzle_id": puzzle["id"],
        "model": model_name,
        "solver": "Greedy",
        "correct_groups": greedy_correct_count,
        "group_accuracy": greedy_correct_count / 4,
        "puzzle_solved": greedy_correct_count == 4,
        "similarity_score": float(greedy_score),
        "embedding_time": embedding_time,
        "solver_time": greedy_time
    })
    
    # Store contraint-based results
    results.append({
        "puzzle_id": puzzle["id"],
        "model": model_name,
        "solver": "Constraint-Based",
        "correct_groups": constraint_correct_count,
        "group_accuracy": constraint_correct_count / 4, # 4 groups in total
        "puzzle_solved": constraint_correct_count == 4, # Boolean if all 4 groups are correct
        "similarity_score": float(constraint_score),
        "embedding_time": embedding_time,
        "solver_time": constraint_time   
    })
    
    return results

# Save results to a CSV file
def save_results(results, file_path):
    # Check if results is empty to prevent writing an empty CSV file
    if not results:
        return
    
    # Create the directory of it doesn't exist
    Path(file_path).parent.mkdir(
        parents=True, exist_ok=True
    )
    
    # Write results to CSV
    with open(file_path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)
    
# Calculate the results for each model
def print_summary(results):
    configurations = [
        ("MiniLM", "Greedy"),
        ("MiniLM", "Constraint-Based"),
        ("Qwen3", "Greedy"),
        ("Qwen3", "Constraint-Based")
    ]
    
    for model_name, solver_name in configurations:
        # Filter if the model and solver match the current configuration
        filtered_results = [
            result for result in results
            if result["model"] == model_name and result["solver"] == solver_name
        ]
        
        # If not continue
        if not filtered_results:
            continue
        

        # Total number of results for the current configuration is equal to the number of puzzles in the dataset.
        total_puzzles = len(filtered_results)
        
        # Total up the number of correct groups
        correct_groups = sum(result["correct_groups"] for result in filtered_results)
        
        # Total up the number of puzzles (All 4 groups correct) solved
        puzzles_solved = sum(result["puzzle_solved"] for result in filtered_results)
        
        # Calculate accuracy
        group_accuracy = correct_groups / (total_puzzles * 4) # 4 groups in total
        puzzle_accuracy = puzzles_solved / total_puzzles if total_puzzles > 0 else 0
        
        # Calculate average solver time per puzzle
        avg_solver_time = sum(
            result["solver_time"] for result in filtered_results
        ) / total_puzzles
        
        # Calculate average embedding time per puzzle
        avg_embedding_time = sum(
            result["embedding_time"] for result in filtered_results
        ) / total_puzzles
        
        # Print all the calcuations for model and solver combination
        print(f"\nModel: {model_name}, Solver: {solver_name}")
        print(f" Total Puzzles: {total_puzzles}")
        print(f" Correct Groups: {correct_groups} / {total_puzzles * 4}") # Compare to total puzzles groups
        print(f" Puzzles Solved: {puzzles_solved} / {total_puzzles}") # Compare to total puzzles
        print(f" Group accuracy: {group_accuracy:.2%}")
        print(f" Puzzle accuracy: {puzzle_accuracy:.2%}")
        print(f" Average Solver Time: {avg_solver_time:.6f} seconds")
        print(f" Average Embedding Time: {avg_embedding_time:.6f} seconds")
        
        
        

def main():
    # Load the dataset from puzzles.json
    dataset = load_dataset('data/puzzles.json')
    
    # Start with 100 puzzles for testing
    dataset = dataset[:100]
    
    print(f"Testing {len(dataset)} puzzles")
    
    # Load the models
    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3()
    }
    
    all_results = []
    
    # Run each puzzle with each model with both solvers
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        
        # Enumerate with starting value 1 because puzzle IDs start from 1
        for number, puzzle in enumerate(dataset, 1):
            print(f"Puzzle {number}/{len(dataset)} "
                  f"ID: {puzzle['id']}"
                 )
            
            # Run the puzzle with the current model
            results = run_puzzle(puzzle, model, model_name)
        
            # Add the results
            # Extend because two solvers are used for each puzzle
            all_results.extend(results)
            
            # Print the results for the current puzzle (Simple first)
            for result in results:
                print(
                    f"{result['solver']}"
                    f" Correct Groups: {result['correct_groups']}/4"
                    f" Solver Time: {result['solver_time']:.6f} seconds"
                )
            
            # Save the results in a CSV file to avoid losing data if the program crashes
            save_results(all_results, f'results/cohension_02_{len(dataset)}.csv')
            
    print_summary(all_results)
    
    print("\nResults saved successfully")
    

if __name__ == "__main__":
    main()    