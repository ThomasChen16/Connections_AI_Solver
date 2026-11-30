
from datasets import load_dataset
import json

# Download/load the dataset
ds = load_dataset("eric27n/NYT-Connections")

data = ds["train"]

# Organize rows by puzzle ID
puzzles = {}

for row in data:
    game_id = row["Game ID"]

    if game_id not in puzzles:
        puzzles[game_id] = {
            "id": game_id,
            "date": row["Puzzle Date"],
            "words": [],
            "groups": {}
        }

    # Add the word
    puzzles[game_id]["words"].append(row["Word"])

    # Organize words by category
    category = row["Group Name"]

    if category not in puzzles[game_id]["groups"]:
        puzzles[game_id]["groups"][category] = []

    puzzles[game_id]["groups"][category].append(row["Word"])


# Convert groups into the desired JSON format
final_puzzles = []

for puzzle in puzzles.values():

    groups = []

    for category, words in puzzle["groups"].items():
        groups.append({
            "category": category,
            "words": words
        })

    final_puzzles.append({
        "id": puzzle["id"],
        "date": puzzle["date"],
        "words": puzzle["words"],
        "groups": groups
    })


# Save the converted dataset
with open("data/puzzles.json", "w") as file:
    json.dump(final_puzzles, file, indent=4)


print(f"Converted {len(final_puzzles)} puzzles!")

