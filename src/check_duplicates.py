import json

with open("data/puzzles.json", "r") as file:
    puzzles = json.load(file)

for puzzle in puzzles:
    if None in puzzle["words"]:
        print("Puzzle ID:", puzzle["id"])
        print("Words:", puzzle["words"])
        print()