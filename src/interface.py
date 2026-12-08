from models.minilm import load_model_minilm
from models.qwen3 import load_model_qwen3
from models.qwen3_instruct import load_model_qwen3_instruct

from models.similarity import similarity_matrix, relative_similarity

from solvers.greedy_solver import greedy_groups
from solvers.constraint_solver import solve
import streamlit as st
from dataset import load_puzzles, validate_puzzle
from solvers import scoring

# Page configuration
st.set_page_config(
    page_title="Connections AI Solver",
    page_icon="🧩",
    layout="centered"
)

# Title
st.title("🧩 Connections AI Solver")
st.write("An AI system that identifies hidden relationships between words.")

st.divider()

# Load puzzles
puzzles = load_puzzles()

# Keep only valid puzzles
puzzles = [p for p in puzzles if validate_puzzle(p)]

# Puzzle selection
puzzle_ids = [p["id"] for p in puzzles]

selected_id = st.selectbox(
    "Select a puzzle:",
    puzzle_ids
)

# Find selected puzzle
selected_puzzle = next(
    p for p in puzzles if p["id"] == selected_id
)


# Display words
st.subheader("Puzzle Words")

words = selected_puzzle["words"]

# Display 4 columns
columns = st.columns(4)

for i, word in enumerate(words):
    with columns[i % 4]:
        st.button(
            word,
            key=f"word_{selected_id}_{i}",
            disabled=True,
            use_container_width=True
        )

st.divider()

# Model selection
st.subheader("AI Model")

selected_model = st.selectbox(
    "Choose an embedding model:",
    ["MiniLM", "Qwen3", "Qwen3-Instruct"]
)
# Solver selection
st.subheader("Solver")

selected_solver = st.selectbox(
    "Choose a solving algorithm:",
    ["Greedy", "Constraint-Based"]
)


# Load the selected embedding model
@st.cache_resource
def load_selected_model(model_name):
    if model_name == "MiniLM":
        return load_model_minilm()
    elif model_name == "Qwen3":
        return load_model_qwen3()
    elif model_name == "Qwen3-Instruct":
        return load_model_qwen3_instruct()


# Solver configurations
BEST_CONFIGS = {
    ("MiniLM", "Greedy"): {
        "use_relative": False,
        "cohesion_weight": 0.5
    },
    ("MiniLM", "Constraint-Based"): {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    ("Qwen3", "Greedy"): {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    ("Qwen3", "Constraint-Based"): {
        "use_relative": False,
        "cohesion_weight": 0.0
    },
    ("Qwen3-Instruct", "Greedy"): {
        "use_relative": True,
        "cohesion_weight": 0.0
    },
    ("Qwen3-Instruct", "Constraint-Based"): {
        "use_relative": False,
        "cohesion_weight": 0.0
    }
}
# AI solver section
st.subheader("AI Predictions")




if st.button("Run AI Solver", use_container_width=True):
    try:
        with st.spinner("Loading model and solving puzzle..."):

            # Load selected model
            model = load_selected_model(selected_model)

            # Generate similarity matrix
            similarity = similarity_matrix(words, model)

            # Get selected configuration
            config = BEST_CONFIGS[(selected_model, selected_solver)]

            # Apply relative similarity if needed
            if config["use_relative"]:
                similarity = relative_similarity(similarity)

            # Update scoring weight
            scoring.COHESION_WEIGHT = config["cohesion_weight"]

            # Run selected solver
            if selected_solver == "Greedy":
                results = greedy_groups(words, similarity)
                predicted_groups = [group for group, score in results]
            else:
                _, predicted_groups = solve(
                    tuple(range(len(words))),
                    similarity
                )

        # Compare predictions with correct answers
        correct_groups = [
            set(group["words"])
            for group in selected_puzzle["groups"]
        ]

        predicted_word_groups = [
            set(words[index] for index in group)
            for group in predicted_groups
        ]

        correct_count = sum(
            predicted in correct_groups
            for predicted in predicted_word_groups
        )

        accuracy = correct_count / len(correct_groups) * 100

        # Display predictions
        st.success("Puzzle solved!")
        st.subheader("Predicted Groups")

        for i, group in enumerate(predicted_groups):
            predicted_words = set(words[index] for index in group)

            matching_category = next(
                (
                    correct_group["category"]
                    for correct_group in selected_puzzle["groups"]
                    if predicted_words == set(correct_group["words"])
                ),
                None
            )

            st.write(f"**Group {i + 1}**")
            st.write(", ".join(words[index] for index in group))

            if matching_category:
                st.success(f"Correct! Category: {matching_category}")
            else:
                st.error("Incorrect group")

        # Display accuracy
        st.subheader("Accuracy")

        metric_columns = st.columns(2)

        with metric_columns[0]:
            st.metric("Correct Groups", f"{correct_count}/4")

        with metric_columns[1]:
            st.metric("Group Accuracy", f"{accuracy:.2f}%")

                # Display correct answers
        with st.expander("View Correct Answers"):
            for group in selected_puzzle["groups"]:
                st.write(f"**{group['category']}**")
                st.write(", ".join(group["words"]))

    except Exception as e:
        st.error(f"An error occurred: {e}")
