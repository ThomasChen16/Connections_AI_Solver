import pandas as pd
import matplotlib.pyplot as plt


# Load evaluation results
final_df = pd.read_csv("results/final_evaluation.csv")
instruct_df = pd.read_csv("results/instruct_evaluation.csv")

# Keep only MiniLM from the final evaluation
final_df = final_df[final_df["model"] == "MiniLM"]

# Keep only Qwen3-Instruct from the instruct evaluation
instruct_df = instruct_df[instruct_df["model"] == "Qwen3-Instruct"]

# Combine the results
df = pd.concat([final_df, instruct_df], ignore_index=True)

# Rename Qwen3-Instruct to Qwen3
df["model"] = df["model"].replace({
    "Qwen3-Instruct": "Qwen3"
})

# Rename Improved configuration to Tuned
df["configuration"] = df["configuration"].replace({
    "Improved": "Tuned"
})

print("Evaluation results loaded successfully!")
print("Total records:", len(df))

# Calculate average group accuracy
group_accuracy = (
    df.groupby(["model", "solver", "configuration"])["group_accuracy"]
    .mean()
    .reset_index()
)

# Create the graph
plt.figure(figsize=(12, 6))

for (model, solver), data in group_accuracy.groupby(["model", "solver"]):
    plt.plot(
        data["configuration"],
        data["group_accuracy"] * 100,
        marker="o",
        label=f"{model} - {solver}"
    )

plt.title("Group Accuracy by Model and Solver")
plt.xlabel("Configuration")
plt.ylabel("Group Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/group_accuracy.png", dpi=300)
plt.close()
# Calculate puzzle accuracy
puzzle_accuracy = (
    df.groupby(["model", "solver", "configuration"])["puzzle_solved"]
    .mean()
    .reset_index()
)

# Create the graph
plt.figure(figsize=(12, 6))

for (model, solver), data in puzzle_accuracy.groupby(["model", "solver"]):
    plt.plot(
        data["configuration"],
        data["puzzle_solved"] * 100,
        marker="o",
        label=f"{model} - {solver}"
    )

plt.title("Puzzle Accuracy by Model and Solver")
plt.xlabel("Configuration")
plt.ylabel("Puzzle Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/puzzle_accuracy.png", dpi=300)
plt.close()

# Calculate average group accuracy by model and solver
comparison = (
    df.groupby(["model", "solver", "configuration"])["group_accuracy"]
    .mean()
    .reset_index()
)

# Create grouped bar chart
plt.figure(figsize=(12, 6))

comparison["label"] = (
    comparison["model"] + " - " + comparison["solver"]
)

comparison.pivot(
    index="label",
    columns="configuration",
    values="group_accuracy"
).plot(kind="bar", figsize=(12, 6))

plt.title("Baseline vs. Tuned Configuration")
plt.xlabel("Model and Solver")
plt.ylabel("Group Accuracy")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Configuration")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("results/configuration_comparison.png", dpi=300)
plt.close()

# Calculate average runtime by model and solver
runtime_comparison = (
    df.groupby(["model", "solver"])[
        ["embedding_time", "solver_time"]
    ]
    .mean()
    .reset_index()
)

# Calculate total runtime
runtime_comparison["total_runtime"] = (
    runtime_comparison["embedding_time"]
    + runtime_comparison["solver_time"]
)

# Create runtime comparison plot
plt.figure(figsize=(12, 6))

runtime_comparison["label"] = (
    runtime_comparison["model"]
    + " - "
    + runtime_comparison["solver"]
)

plt.bar(
    runtime_comparison["label"],
    runtime_comparison["total_runtime"]
)

plt.title("Average Runtime by Model and Solver")
plt.xlabel("Model and Solver")
plt.ylabel("Average Runtime (seconds)")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("results/runtime_comparison.png", dpi=300)
plt.close()

print("Runtime comparison graph saved!")
print("Models included:", df["model"].unique())