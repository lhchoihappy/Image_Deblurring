"""Thin orchestrator: runs the implemented stages in order."""
from P100_data_preparation import P100_main

STAGES = [("P100", P100_main.main)]

if __name__ == "__main__":
    for name, stage in STAGES:
        print(f"=== {name} ===")
        stage([])
