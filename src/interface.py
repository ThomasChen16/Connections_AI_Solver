
import streamlit as st
from dataset import load_puzzles, validate_puzzle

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

# AI solver section
st.subheader("AI Predictions")

st.write("The AI's predicted groups will appear here.")

if st.button("Run AI Solver", use_container_width=True):
    st.info("AI solver has not been connected yet.")
