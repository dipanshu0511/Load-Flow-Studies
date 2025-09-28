"""
results_processor.py
--------------------
This module processes and presents the results from Load Flow Analysis.
It handles formatting, exporting to files, and computing useful summaries.

Author: Ace
Project: Load Flow Analysis
"""

import pandas as pd
import json
import os

class ResultsProcessor:
    """
    Handles formatting, summarizing, and exporting power flow results.
    """

    def __init__(self, results: dict, output_dir: str = "outputs/"):
        """
        Parameters
        ----------
        results : dict
            Dictionary containing solver results (from power_flow_solver).
        output_dir : str
            Directory path to save exported results.
        """
        self.results = results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def summarize_buses(self) -> pd.DataFrame:
        """
        Summarize bus voltages and power injections.

        Returns
        -------
        DataFrame : Bus summary
        """
        bus_data = self.results.get("bus_results", [])
        return pd.DataFrame(bus_data)

    def summarize_lines(self) -> pd.DataFrame:
        """
        Summarize line power flows.

        Returns
        -------
        DataFrame : Line summary
        """
        line_data = self.results.get("line_results", [])
        return pd.DataFrame(line_data)

    def summarize_system(self) -> dict:
        """
        Summarize overall system performance.

        Returns
        -------
        dict : System-level results (losses, convergence, iterations)
        """
        return {
            "Total Real Power Loss (p.u.)": self.results.get("total_loss_pu", None),
            "Converged": self.results.get("converged", None),
            "Iterations": self.results.get("iterations", None),
        }

    def export_to_csv(self):
        """Export results to CSV files in the output directory."""
        self.summarize_buses().to_csv(os.path.join(self.output_dir, "bus_results.csv"), index=False)
        self.summarize_lines().to_csv(os.path.join(self.output_dir, "line_results.csv"), index=False)

        # Export system summary
        summary_df = pd.DataFrame([self.summarize_system()])
        summary_df.to_csv(os.path.join(self.output_dir, "system_summary.csv"), index=False)

    def export_to_json(self):
        """Export results to a single JSON file."""
        export_data = {
            "bus_results": self.results.get("bus_results", []),
            "line_results": self.results.get("line_results", []),
            "system_summary": self.summarize_system(),
        }
        with open(os.path.join(self.output_dir, "results.json"), "w") as f:
            json.dump(export_data, f, indent=2)

    def print_summary(self):
        """Pretty print all results for quick inspection."""
        print("\n=== Load Flow Results ===\n")

        # Bus results
        print("Bus Results:")
        print(self.summarize_buses().to_string(index=False))

        # Line results
        print("\nLine Results:")
        print(self.summarize_lines().to_string(index=False))

        # System summary
        print("\nSystem Summary:")
        for k, v in self.summarize_system().items():
            print(f"{k}: {v}")


# Example usage
if __name__ == "__main__":
    # Dummy results (normally from solver)
    sample_results = {
        "bus_results": [
            {"Bus": 1, "Type": "Slack", "V_mag_pu": 1.06, "Angle_deg": 0.0, "P_injected_pu": 0.43, "Q_injected_pu": 0.46},
            {"Bus": 2, "Type": "PV", "V_mag_pu": 1.045, "Angle_deg": 0.18, "P_injected_pu": 0.50, "Q_injected_pu": -0.06},
            {"Bus": 3, "Type": "PQ", "V_mag_pu": 0.985, "Angle_deg": -4.45, "P_injected_pu": -0.90, "Q_injected_pu": -0.30}
        ],
        "line_results": [
            {"From": 1, "To": 2, "P_from_to_pu": 0.026, "Q_from_to_pu": 0.256, "loss_pu": 0.001},
            {"From": 1, "To": 3, "P_from_to_pu": 0.406, "Q_from_to_pu": 0.206, "loss_pu": 0.015},
            {"From": 2, "To": 3, "P_from_to_pu": 0.525, "Q_from_to_pu": 0.189, "loss_pu": 0.017}
        ],
        "total_loss_pu": 0.033,
        "converged": True,
        "iterations": 4
    }

    processor = ResultsProcessor(sample_results, output_dir="outputs/")
    processor.print_summary()
    processor.export_to_csv()
    processor.export_to_json()