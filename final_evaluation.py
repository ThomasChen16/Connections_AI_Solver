import json
import csv
import time
from pathlib import Path

from config import BEST_CONFIGS, BASELINE_CONFIG, DEVELOPMENT_SIZE

from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.similarity import similarity_matrix, relative_similarity

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve

from evaluation import evaluate_groups

def load_dataset(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)

def prepare_dataset():
    dataset = load_dataset("data/puzzles.json")

    # Exclude the first 100 development puzzles
    dataset = dataset[DEVELOPMENT_SIZE:]

    print(f"Final evaluation puzzles: {len(dataset)}")

    return dataset

def evaluate_puzzle(
    puzzle, similarity, embedding_time,
    model_name, solver_name, config, is_baseline
):
    import solvers.scoring as scoring

    words = puzzle["words"]
    correct_groups = puzzle["groups"]

    # Work with a copy so configurations don't affect each other
    similarity = similarity.copy()

    # Apply relative similarity if enabled
    if config["use_relative"]:
        similarity = relative_similarity(similarity)

    # Temporarily apply the selected cohesion weight
    original_weight = scoring.COHESION_WEIGHT
    scoring.COHESION_WEIGHT = config["cohesion_weight"]

    try:
        start_time = time.perf_counter()

        if solver_name == "Greedy":
            solver_results = greedy_groups(words, similarity)

            predicted_groups = [
                group for group, score in solver_results
            ]

            total_score = sum(
                score for group, score in solver_results
            )

        else:
            remaining_words = tuple(range(len(words)))

            total_score, predicted_groups = solve(
                remaining_words,
                similarity,
                use_cache=not is_baseline
            )

        solver_time = time.perf_counter() - start_time

    finally:
        scoring.COHESION_WEIGHT = original_weight

    correct_count = evaluate_groups(
        predicted_groups, correct_groups, words
    )

    return {
        "puzzle_id": puzzle["id"],
        "model": model_name,
        "solver": solver_name,
        "configuration": "Baseline" if is_baseline else "Improved",
        "correct_groups": correct_count,
        "group_accuracy": correct_count / 4,
        "puzzle_solved": correct_count == 4,
        "similarity_score": float(total_score),
        "embedding_time": embedding_time,
        "solver_time": solver_time
    }

def run_evaluation(dataset, models):
    all_results = []

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        for number, puzzle in enumerate(dataset, 1):
            print(
                f"\nPuzzle {number}/{len(dataset)} "
                f"ID: {puzzle['id']}"
            )

            # Generate the similarity matrix only once
            start_time = time.perf_counter()

            similarity = similarity_matrix(
                puzzle["words"], model
            )

            embedding_time = time.perf_counter() - start_time

            # Evaluate both solvers
            for solver_name in ["Greedy", "Constraint-Based"]:

                improved_config = BEST_CONFIGS[
                    (model_name, solver_name)
                ]

                # Baseline configuration
                baseline_result = evaluate_puzzle(
                    puzzle,
                    similarity,
                    embedding_time,
                    model_name,
                    solver_name,
                    BASELINE_CONFIG,
                    True
                )

                # Improved configuration
                improved_result = evaluate_puzzle(
                    puzzle,
                    similarity,
                    embedding_time,
                    model_name,
                    solver_name,
                    improved_config,
                    False
                )

                all_results.extend([
                    baseline_result,
                    improved_result
                ])

            # Save after completing all four conditions
            save_results(
                all_results,
                "results/final_evaluation.csv"
            )

    return all_results



def save_results(results, file_path):
    if not results:
        return

    Path(file_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


def print_summary(results):
    configurations = [
        ("MiniLM", "Greedy"),
        ("MiniLM", "Constraint-Based"),
        ("Qwen3", "Greedy"),
        ("Qwen3", "Constraint-Based")
    ]

    for model_name, solver_name in configurations:
        print(f"\n{'=' * 45}")
        print(f"Model: {model_name} | Solver: {solver_name}")
        print(f"{'=' * 45}")

        for config_name in ["Baseline", "Improved"]:

            filtered = [
                result for result in results
                if result["model"] == model_name
                and result["solver"] == solver_name
                and result["configuration"] == config_name
            ]

            if not filtered:
                continue

            total = len(filtered)

            correct_groups = sum(
                result["correct_groups"] for result in filtered
            )

            solved = sum(
                result["puzzle_solved"] for result in filtered
            )

            avg_solver_time = sum(
                result["solver_time"] for result in filtered
            ) / total

            avg_embedding_time = sum(
                result["embedding_time"] for result in filtered
            ) / total

            print(f"\n{config_name}:")
            print(f"  Correct groups: {correct_groups}/{total * 4}")
            print(f"  Group accuracy: {correct_groups / (total * 4):.2%}")
            print(f"  Puzzles solved: {solved}/{total}")
            print(f"  Puzzle accuracy: {solved / total:.2%}")
            print(f"  Average solver time: {avg_solver_time:.6f}s")
            print(f"  Average embedding time: {avg_embedding_time:.6f}s")


def main():
    dataset = prepare_dataset()

    print("\nLoading models...")

    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3()
    }

    print("\nStarting final evaluation...")

    results = run_evaluation(dataset, models)

    save_results(results, "results/final_evaluation.csv")

    print_summary(results)

    print("\nFinal evaluation complete!")
    print("Results saved to results/final_evaluation.csv")


if __name__ == "__main__":
    main()
