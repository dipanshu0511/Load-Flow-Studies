"""
ybus_builder.py
----------------
This module builds the bus admittance matrix (Ybus) for a given power system.
It uses line data (R, X, B) to compute series admittances and shunt elements.

Author: Ace
Project: Load Flow Analysis
"""

import numpy as np
import pandas as pd

class YBusBuilder:
    """
    YBusBuilder is responsible for constructing the bus admittance matrix.
    It processes line data (R, X, B) and creates a complex-valued NxN Ybus matrix.
    """

    def __init__(self, bus_data: pd.DataFrame, line_data: pd.DataFrame):
        self.bus_data = bus_data
        self.line_data = line_data
        self.n_buses = len(bus_data)

    def build_ybus(self) -> np.ndarray:
        """
        Construct the Ybus matrix using line parameters.

        Returns
        -------
        Ybus : np.ndarray
            Complex NxN bus admittance matrix
        """

        # Initialize Ybus with zeros
        Ybus = np.zeros((self.n_buses, self.n_buses), dtype=complex)

        # Process each transmission line
        for _, row in self.line_data.iterrows():
            from_bus = int(row["FromBus"]) - 1  # zero-based index
            to_bus = int(row["ToBus"]) - 1
            R = float(row["R"])
            X = float(row["X"])
            B = float(row["B"])

            # Series admittance
            z = complex(R, X)
            if z == 0:
                raise ValueError(f"Line {from_bus+1}-{to_bus+1} has zero impedance!")
            y = 1 / z

            # Line charging (shunt admittance per line end)
            b_shunt = complex(0, B / 2.0)

            # Self admittance updates
            Ybus[from_bus, from_bus] += y + b_shunt
            Ybus[to_bus, to_bus] += y + b_shunt

            # Mutual admittance updates
            Ybus[from_bus, to_bus] -= y
            Ybus[to_bus, from_bus] -= y

        return Ybus

    def print_ybus(self, Ybus: np.ndarray):
        """Pretty-print the Ybus matrix."""
        print("Ybus Matrix (in p.u.):")
        for i in range(self.n_buses):
            row_str = "  ".join([f"{Ybus[i, j]:.4f}" for j in range(self.n_buses)])
            print(f"Bus {i+1}: {row_str}")


# Example usage
if __name__ == "__main__":
    # Sample test with 3-bus system
    bus_df = pd.DataFrame({
        "BusID": [1, 2, 3],
        "Type": ["Slack", "PV", "PQ"],
        "Pd": [0, 0, 90],
        "Qd": [0, 0, 30],
        "V": [1.06, 1.045, 1.0],
        "Theta": [0, 0, 0]
    })

    line_df = pd.DataFrame({
        "FromBus": [1, 1, 2],
        "ToBus": [2, 3, 3],
        "R": [0.02, 0.08, 0.06],
        "X": [0.06, 0.24, 0.18],
        "B": [0.03, 0.025, 0.02]
    })

    ybus_builder = YBusBuilder(bus_df, line_df)
    Ybus = ybus_builder.build_ybus()
    ybus_builder.print_ybus(Ybus)
