import csv
import time
from pathlib import Path

from config import BEST_CONFIGS, BASELINE_CONFIG, DEVELOPMENT_SIZE

from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.qwen3_instruct import load_model_qwen3_instruct

from models.similarity import similarity_matrix, relative_similarity

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve

from evaluation import evaluate_groups


from final_evaluation import (
    load_dataset,
    prepare_dataset,
    evaluate_puzzle,
    save_results,
    print_summary
)

def load_models():
    print("\nLoading models...")

    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3(),
        "Qwen3-Instruct": load_model_qwen3_instruct()
    }

    return models

INSTRUCT_CONFIGS = {
    "Greedy": {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    "Constraint-Based": {
        "use_relative": False,
        "cohesion_weight": 0.0
    }
}

def run_instruct_evaluation(dataset, models):
    all_results = []

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        for number, puzzle in enumerate(dataset, 1):
            print(
                f"\nPuzzle {number}/{len(dataset)} "
                f"ID: {puzzle['id']}"
            )

            # Generate similarity matrix
            start_time = time.perf_counter()

            similarity = similarity_matrix(
                puzzle["words"], model
            )

            embedding_time = time.perf_counter() - start_time

            # Evaluate both solvers
            for solver_name in ["Greedy", "Constraint-Based"]:

                if model_name == "Qwen3-Instruct":
                    improved_config = INSTRUCT_CONFIGS[solver_name]
                else:
                    improved_config = BEST_CONFIGS[
                        (model_name, solver_name)
                    ]

                # Baseline evaluation
                baseline_result = evaluate_puzzle(
                    puzzle,
                    similarity,
                    embedding_time,
                    model_name,
                    solver_name,
                    BASELINE_CONFIG,
                    True
                )

                # Improved evaluation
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

            # Save results after each puzzle
            save_results(
                all_results,
                "results/instruct_evaluation.csv"
            )

    return all_results

def print_instruct_summary(results):
    configurations = [
        ("MiniLM", "Greedy"),
        ("MiniLM", "Constraint-Based"),
        ("Qwen3", "Greedy"),
        ("Qwen3", "Constraint-Based"),
        ("Qwen3-Instruct", "Greedy"),
        ("Qwen3-Instruct", "Constraint-Based")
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
    models = load_models()

    print("\nStarting instruction-based evaluation...")

    results = run_instruct_evaluation(dataset, models)

    save_results(results, "results/instruct_evaluation.csv")
    print_instruct_summary(results)

    print("\nInstruction-based evaluation complete!")
    print("Results saved to results/instruct_evaluation.csv")


if __name__ == "__main__":
    main()