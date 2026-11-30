import json

with open("data/puzzles.json", "r") as file:
    puzzles = json.load(file)

ids = [puzzle["id"] for puzzle in puzzles]

print("Number of puzzles:", len(puzzles))
print("Highest puzzle ID:", max(ids))
print("Missing IDs:", len(set(range(1, max(ids) + 1)) - set(ids)))