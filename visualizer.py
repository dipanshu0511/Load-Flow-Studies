"""
visualizer.py
----------------
This module generates visualizations for Load Flow Analysis results.
Includes voltage profile plots, power flow arrows, and loss bar plots.

Author: Ace
Project: Load Flow Analysis
"""

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import os


class Visualizer:
    """
    Visualization class for Load Flow Analysis results.
    Uses matplotlib and networkx for plotting.
    """

    def __init__(self, bus_df: pd.DataFrame, line_df: pd.DataFrame, results: dict, output_dir="outputs/plots/"):
        self.bus_df = bus_df
        self.line_df = line_df
        self.results = results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_voltage_profile(self, save=True):
        """Plot bus voltage magnitudes (p.u.) vs bus number."""
        bus_results = pd.DataFrame(self.results.get("bus_results", []))

        plt.figure(figsize=(8, 5))
        plt.plot(bus_results["Bus"], bus_results["V_mag_pu"], marker="o", linestyle="-", color="b")
        plt.axhline(y=1.0, color="r", linestyle="--", label="Nominal Voltage (1.0 p.u.)")
        plt.title("Voltage Profile of the System")
        plt.xlabel("Bus Number")
        plt.ylabel("Voltage Magnitude (p.u.)")
        plt.grid(True)
        plt.legend()
        if save:
            plt.savefig(os.path.join(self.output_dir, "voltage_profile.png"), dpi=300)
        plt.show()

    def plot_power_flow_network(self, save=True):
        """Plot power flow arrows on a network diagram."""
        G = nx.DiGraph()

        # Add buses as nodes
        for _, bus in self.bus_df.iterrows():
            G.add_node(bus["BusID"], type=bus["Type"])

        # Add lines with power flow as edge labels
        line_results = pd.DataFrame(self.results.get("line_results", []))
        for _, line in line_results.iterrows():
            from_bus = line["From"]
            to_bus = line["To"]
            P_flow = line["P_from_to_pu"]
            G.add_edge(from_bus, to_bus, weight=P_flow)

        pos = nx.spring_layout(G, seed=42)  # Layout for visualization
        plt.figure(figsize=(8, 6))

        # Draw buses
        nx.draw_networkx_nodes(G, pos, node_size=700, node_color="lightblue", edgecolors="black")

        # Draw edges with arrows scaled by power flow magnitude
        edge_widths = [abs(G[u][v]["weight"]) * 5 for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, width=edge_widths, arrows=True, arrowstyle="->")

        # Add labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
        edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

        plt.title("Power Flow Diagram (Arrows indicate direction and magnitude)")
        if save:
            plt.savefig(os.path.join(self.output_dir, "power_flow_network.png"), dpi=300)
        plt.show()

    def plot_line_losses(self, save=True):
        """Plot bar chart of real power losses on each line."""
        line_results = pd.DataFrame(self.results.get("line_results", []))

        plt.figure(figsize=(8, 5))
        plt.bar([f"{row['From']}-{row['To']}" for _, row in line_results.iterrows()],
                line_results["loss_pu"], color="orange")
        plt.title("Line Real Power Losses")
        plt.xlabel("Line (From-To)")
        plt.ylabel("Loss (p.u.)")
        plt.grid(True, axis="y")
        if save:
            plt.savefig(os.path.join(self.output_dir, "line_losses.png"), dpi=300)
        plt.show()

    def plot_system_summary(self, save=True):
        """Pie chart of total system power distribution (loads vs losses)."""
        system_summary = self.results.get("system_summary", {})
        total_loss = system_summary.get("Total Real Power Loss (p.u.)", 0.0)

        # Estimate: Sum of |P| injections minus losses = load served
        bus_results = pd.DataFrame(self.results.get("bus_results", []))
        total_gen = bus_results[bus_results["P_injected_pu"] > 0]["P_injected_pu"].sum()
        total_load = -bus_results[bus_results["P_injected_pu"] < 0]["P_injected_pu"].sum()

        data = [total_gen, total_load, total_loss]
        labels = ["Generation", "Load", "Losses"]

        plt.figure(figsize=(6, 6))
        plt.pie(data, labels=labels, autopct="%1.1f%%", startangle=140, colors=["lightgreen", "lightcoral", "gold"])
        plt.title("System Power Distribution")
        if save:
            plt.savefig(os.path.join(self.output_dir, "system_summary.png"), dpi=300)
        plt.show()


# Example usage
if __name__ == "__main__":
    # Minimal test (dummy results)
    bus_df = pd.DataFrame({
        "BusID": [1, 2, 3],
        "Type": ["Slack", "PV", "PQ"]
    })

    line_df = pd.DataFrame({
        "FromBus": [1, 1, 2],
        "ToBus": [2, 3, 3],
        "R": [0.02, 0.08, 0.06],
        "X": [0.06, 0.24, 0.18],
        "B": [0.03, 0.025, 0.02]
    })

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
        "system_summary": {"Total Real Power Loss (p.u.)": 0.033}
    }

    viz = Visualizer(bus_df, line_df, sample_results)
    viz.plot_voltage_profile()
    viz.plot_power_flow_network()
    viz.plot_line_losses()
    viz.plot_system_summary()