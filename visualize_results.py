import pandas as pd
import matplotlib.pyplot as plt

# Load evaluation results
df = pd.read_csv("results/instruct_evaluation.csv")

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
plt.ylabel("Group Accuracy (%)")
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
plt.ylabel("Puzzle Accuracy (%)")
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

plt.title("Baseline vs. Improved Configuration")
plt.xlabel("Model and Solver")
plt.ylabel("Group Accuracy (%)")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Configuration")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("results/configuration_comparison.png", dpi=300)
plt.close()