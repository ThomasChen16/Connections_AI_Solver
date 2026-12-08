import json

# Load puzzles from the JSON file
def load_puzzles():
    with open("data/puzzles.json", "r") as file:
        puzzles = json.load(file)

    return puzzles


# Validate that a puzzle contains exactly 16 valid, unique words
def validate_puzzle(puzzle):
    words = puzzle.get("words", [])

    return (
        len(words) == 16
        and all(isinstance(word, str) and word.strip() for word in words)
        and len(set(words)) == 16
    )


# Dataset information
if __name__ == "__main__":
    puzzles = load_puzzles()

    ids = [puzzle["id"] for puzzle in puzzles]

    print("Number of puzzles:", len(puzzles))
    print("Highest puzzle ID:", max(ids))
    print("Missing IDs:", len(set(range(1, max(ids) + 1)) - set(ids)))