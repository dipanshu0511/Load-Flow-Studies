"""
data_loader.py
----------------
This module handles loading and validating input data for Load Flow Analysis.
It supports reading from CSV/JSON formats and returns structured Python objects
for use in the power flow algorithms.

Author: Ace
Project: Load Flow Analysis
"""

import os
import pandas as pd
import json

class DataLoader:
    """
    DataLoader is responsible for:
    1. Loading system data (buses, lines, generators) from files.
    2. Validating the integrity and consistency of data.
    3. Returning structured dictionaries for further processing.
    """

    def __init__(self, data_dir="data/"):
        self.data_dir = data_dir

    def load_csv(self, filename: str) -> pd.DataFrame:
        """Load CSV file into a pandas DataFrame."""
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"CSV file {filename} not found in {self.data_dir}")
        df = pd.read_csv(filepath)
        if df.empty:
            raise ValueError(f"CSV file {filename} is empty.")
        return df

    def load_json(self, filename: str) -> dict:
        """Load JSON file into a Python dictionary."""
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"JSON file {filename} not found in {self.data_dir}")
        with open(filepath, "r") as f:
            data = json.load(f)
        if not data:
            raise ValueError(f"JSON file {filename} is empty.")
        return data

    def validate_bus_data(self, bus_df: pd.DataFrame):
        """Validate bus data for required columns and correctness."""
        required_columns = ["BusID", "Type", "Pd", "Qd", "V", "Theta"]
        for col in required_columns:
            if col not in bus_df.columns:
                raise ValueError(f"Missing required column in bus data: {col}")
        if bus_df["BusID"].duplicated().any():
            raise ValueError("Duplicate BusID found in bus data.")
        return True

    def validate_line_data(self, line_df: pd.DataFrame):
        """Validate transmission line data."""
        required_columns = ["FromBus", "ToBus", "R", "X", "B"]
        for col in required_columns:
            if col not in line_df.columns:
                raise ValueError(f"Missing required column in line data: {col}")
        return True

    def get_system_data(self):
        """
        Load and validate all system data.
        Returns a dictionary with buses, lines, and generators.
        """
        # Load bus, line, generator data (assume CSV for now)
        bus_df = self.load_csv("bus_data.csv")
        line_df = self.load_csv("line_data.csv")
        gen_df = self.load_csv("gen_data.csv")

        # Validate
        self.validate_bus_data(bus_df)
        self.validate_line_data(line_df)

        # Convert into structured dictionary
        system_data = {
            "buses": bus_df.to_dict(orient="records"),
            "lines": line_df.to_dict(orient="records"),
            "generators": gen_df.to_dict(orient="records"),
        }
        return system_data


# Example usage
if __name__ == "__main__":
    loader = DataLoader(data_dir="data/")
    system_data = loader.get_system_data()
    print("System Data Loaded Successfully!")
    print(json.dumps(system_data, indent=2))
