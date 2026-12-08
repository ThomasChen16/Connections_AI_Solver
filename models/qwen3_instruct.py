
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

TASK = "Identify semantic relationships and shared categories among words in a word association puzzle."

def get_detailed_instruct(task_description, query):
    return f"Instruct: {task_description}\nQuery: {query}"


class Qwen3InstructEmbedding:

    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("NRP_API_KEY"),
            base_url="https://ellm.nrp-nautilus.io/v1"
        )

    def encode(self, words, normalize_embeddings=True):
        # Add task instructions to each word
        input_texts = [
            get_detailed_instruct(TASK, word)
            for word in words
        ]

        # Request embeddings from NRP
        response = self.client.embeddings.create(
            model="qwen3-embedding",
            input=input_texts
        )

        # Convert embeddings into a NumPy array
        embeddings = np.array(
            [item.embedding for item in sorted(
                response.data, key=lambda item: item.index
            )],
            dtype=np.float32
        )

        # Normalize each embedding vector
        if normalize_embeddings:
            norms = np.linalg.norm(
                embeddings, axis=1, keepdims=True
            )
            embeddings = embeddings / np.maximum(norms, 1e-12)

        return embeddings


def load_model_qwen3_instruct():
    return Qwen3InstructEmbedding()
