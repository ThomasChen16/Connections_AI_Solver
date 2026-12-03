import time

from experiment import load_dataset, save_results
from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.similarity import similarity_matrix
from solvers.constraint_solver import solve
import solvers.scoring as scoring

# Benchmarks cached versus uncached solving, verifies matching results, and
# returns per-puzzle runtime and speedup metrics.
def benchmark_cache(puzzle, model):
    words = puzzle["words"]
    # Build similarity data once so both runs use identical inputs.
    similarity = similarity_matrix(words, model)
    remaining_words = tuple(range(len(words)))

    results = {}

    # Alternate the order to reduce timing bias between runs.
    if puzzle["id"] % 2 == 0:
        cache_options = [True, False]
    else:
        cache_options = [False, True]

    for use_cache in cache_options:
        start = time.perf_counter()

        # Solve once with the selected cache setting.
        score, groups = solve(
            remaining_words,
            similarity,
            use_cache=use_cache
        )

        runtime = time.perf_counter() - start

        results[use_cache] = {
            "score": score,
            "groups": groups,
            "runtime": runtime
        }

    original = results[False]
    cached = results[True]

    # Check that enabling the cache does not change the result.
    assert abs(original["score"] - cached["score"]) < 1e-6
    assert original["groups"] == cached["groups"]

    original_time = original["runtime"]
    cached_time = cached["runtime"]

    return {
        "puzzle_id": puzzle["id"],
        "original_time": original_time,
        "cached_time": cached_time,
        "speedup": original_time / cached_time,
        "runtime_reduction": (
            (original_time - cached_time) / original_time
        ),
        "predictions_match": True
    }


def summarize_cache(results):
    # Calculate average runtimes and count matching predictions.
    total = len(results)

    avg_original = sum(
        result["original_time"] for result in results
    ) / total

    avg_cached = sum(
        result["cached_time"] for result in results
    ) / total

    matching = sum(
        result["predictions_match"] for result in results
    )

    speedup = avg_original / avg_cached
    reduction = (avg_original - avg_cached) / avg_original

    print("\nCache Benchmark Summary")
    print(f"Puzzles evaluated: {total}")
    print(f"Matching predictions: {matching}/{total}")
    print(f"Average original time: {avg_original:.6f}s")
    print(f"Average cached time: {avg_cached:.6f}s")
    print(f"Overall speedup: {speedup:.2f}x")
    print(f"Runtime reduction: {reduction:.2%}")


def main():
    # Load the dataset of puzzles
    dataset = load_dataset("data/puzzles.json")
    dataset = dataset[:100]

    # Load the models
    models = {
        "MiniLM": load_model_minilm(),
        "Qwen3": load_model_qwen3()
    }

    all_results = []

    original_weight = scoring.COHESION_WEIGHT

    try:
        # Disable cohesion scoring to focus this test on cache behavior.
        scoring.COHESION_WEIGHT = 0.0
        for model_name, model in models.items():
            print(f"\nBenchmarking {model_name}...")
            # Enumerate with starting value 1 because puzzle IDs start from 1
            for number, puzzle in enumerate(dataset, 1):
                result = benchmark_cache(puzzle, model)
                all_results.append(result)

                print(
                    f"Puzzle {number}/{len(dataset)} | "
                    f"Speedup: {result['speedup']:.2f}x"
                )

                save_results(
                    all_results,
                    f"results/cache_benchmark_{len(dataset)}.csv"
                )
    finally:
        # Restore the original setting, including if benchmarking fails.
        scoring.COHESION_WEIGHT = original_weight

    # Report aggregate timing and prediction results.
    summarize_cache(all_results)


if __name__ == "__main__":
    main()