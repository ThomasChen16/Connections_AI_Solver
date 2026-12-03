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
    }
}

BASELINE_CONFIG = {
    "use_relative": False,
    "cohesion_weight": 0.0
}

DEVELOPMENT_SIZE = 100