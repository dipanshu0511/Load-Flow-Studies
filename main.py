# main.py
"""
Main pipeline for Load Flow Analysis Project
-------------------------------------------
Orchestrates: data loading -> Ybus build (optional) -> NR solver -> results processing -> visualization.

Author: Ace
"""

import os
import argparse
import json
from datetime import datetime

import pandas as pd

# Local imports (assumes these modules are in src/ and package path is set accordingly)
from data_loader import DataLoader
from ybus_builder import YBusBuilder
from power_flow_solver import NewtonRaphsonSolver
from results_processor import ResultsProcessor
from visualizer import Visualizer


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def normalize_system_data_from_dfs(bus_df: pd.DataFrame, line_df: pd.DataFrame, gen_df: pd.DataFrame = None):
    """
    Create a `system_data` dict with keys 'buses' and 'branches' expected by the solver.
    Accepts pandas DataFrames and maps columns to the flexible dictionary format used by the solver.
    """
    # Prepare bus records: ensure required columns exist. We'll keep original columns but ensure canonical names exist.
    bus_records = []
    for _, row in bus_df.iterrows():
        rec = {}
        # required id
        rec['bus'] = int(row.get('BusID', row.get('bus', row.get('bus_i', None))))
        rec['type'] = row.get('Type', row.get('type', 'PQ'))
        # loads (allow Pd/P_load)
        rec['P_load'] = float(row.get('Pd', row.get('P_load', row.get('Pload', 0.0))))
        rec['Q_load'] = float(row.get('Qd', row.get('Q_load', row.get('Qload', 0.0))))
        # voltage specification (if present)
        if 'V' in row and not pd.isna(row['V']):
            rec['V_set'] = float(row['V'])
        elif 'V_set' in row and not pd.isna(row['V_set']):
            rec['V_set'] = float(row['V_set'])
        # Q limits if present
        if 'Qmin' in row and not pd.isna(row['Qmin']):
            rec['Qmin'] = float(row['Qmin'])
        if 'Qmax' in row and not pd.isna(row['Qmax']):
            rec['Qmax'] = float(row['Qmax'])
        # append (generator info maybe in gen_df)
        bus_records.append(rec)

    # If gen_df provided, merge P_gen/Q_gen into bus records by bus id
    if gen_df is not None:
        # build mapping bus->(Pgen,Qgen)
        gen_map = {}
        for _, g in gen_df.iterrows():
            bid = int(g.get('BusID', g.get('bus', g.get('bus_i', None))))
            gen_map[bid] = {
                'P_gen': float(g.get('P_gen', g.get('Pg', 0.0))),
                'Q_gen': float(g.get('Q_gen', g.get('Qg', 0.0))),
            }
        # update bus_records
        for rec in bus_records:
            bid = rec['bus']
            if bid in gen_map:
                rec.update(gen_map[bid])
            else:
                rec.setdefault('P_gen', 0.0)
                rec.setdefault('Q_gen', 0.0)
    else:
        # no gen_df, set P_gen and Q_gen = 0 default. Some bus_df might already contain generation fields.
        for i, rec in enumerate(bus_records):
            if 'P_gen' not in rec:
                # check if bus_df had a P_gen column
                row = bus_df.iloc[i]
                pgen = row.get('P_gen', row.get('Pg', None))
                qgen = row.get('Q_gen', row.get('Qg', None))
                rec['P_gen'] = float(pgen) if (pgen is not None and not pd.isna(pgen)) else 0.0
                rec['Q_gen'] = float(qgen) if (qgen is not None and not pd.isna(qgen)) else 0.0

    # Branch records: ensure FromBus/ToBus/R/X exist
    branch_records = []
    for _, row in line_df.iterrows():
        rec = {}
        rec['FromBus'] = int(row.get('FromBus', row.get('from', row.get('fbus'))))
        rec['ToBus'] = int(row.get('ToBus', row.get('to', row.get('tbus'))))
        rec['R'] = float(row.get('R', 0.0))
        rec['X'] = float(row.get('X', 0.0))
        rec['B'] = float(row.get('B', row.get('B_shunt', 0.0) or 0.0))
        # optional fields
        if 'tap' in row and not pd.isna(row['tap']):
            rec['tap'] = float(row['tap'])
        if 'shift' in row and not pd.isna(row['shift']):
            rec['shift'] = float(row['shift'])
        branch_records.append(rec)

    return {'buses': bus_records, 'branches': branch_records}


def run_pipeline(args):
    # prepare paths
    data_dir = args.data_dir
    out_dir = ensure_dir(args.output_dir)
    plots_dir = ensure_dir(os.path.join(out_dir, "plots"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # instantiate DataLoader
    loader = DataLoader(data_dir=data_dir)

    # load CSVs (flexible naming)
    try:
        # Prefer get_system_data if available
        try:
            system_raw = loader.get_system_data()
            # map keys: expect data_loader to return 'buses','lines','generators' or similar
            bus_df = pd.DataFrame(system_raw.get('buses', []))
            if 'lines' in system_raw:
                line_df = pd.DataFrame(system_raw.get('lines', []))
            elif 'branches' in system_raw:
                line_df = pd.DataFrame(system_raw.get('branches', []))
            else:
                # fallback to reading explicit CSVs
                bus_df = loader.load_csv("bus_data.csv")
                line_df = loader.load_csv("line_data.csv")
            # generator data optional
            gen_df = pd.DataFrame(system_raw.get('generators', [])) if system_raw.get('generators') else None
        except AttributeError:
            # fallback to manual CSV reading
            bus_df = loader.load_csv("bus_data.csv")
            line_df = loader.load_csv("line_data.csv")
            try:
                gen_df = loader.load_csv("gen_data.csv")
            except FileNotFoundError:
                gen_df = None
    except Exception as e:
        print(f"ERROR: Failed to load data files from {data_dir}: {e}")
        raise

    print(f"[MAIN] Loaded {len(bus_df)} buses and {len(line_df)} lines.")

    # Optional: build Ybus for debug/verification using ybus_builder
    try:
        ybuilder = YBusBuilder(bus_df, line_df)
        Ybus = ybuilder.build_ybus()
        print("[MAIN] Ybus built successfully (for verification).")
    except Exception as e:
        print(f"[MAIN] Warning: Ybus build failed: {e}")
        Ybus = None

    # Normalize system_data to pass into the solver
    system_data = normalize_system_data_from_dfs(bus_df, line_df, gen_df)

    # Run Newton-Raphson solver
    solver = NewtonRaphsonSolver(
        system_data=system_data,
        base_mva=args.base_mva,
        data_format=args.data_format,
        tol=args.tol,
        max_iter=args.max_iter,
        enforce_q_limits=not args.disable_q_limits,
        verbose=args.verbose,
    )

    print("[MAIN] Starting Newton-Raphson solver...")
    result = solver.run()
    print(f"[MAIN] Solver finished. Converged: {result.converged}, Iterations: {result.iterations}")

    # Prepare results dict in format expected by ResultsProcessor / Visualizer
    bus_results = result.bus_df.to_dict(orient='records')
    # branch_df: format normalised to keys expected by visualizer/results processor
    branch_df = result.branch_df.copy()
    # our branch_df columns were ['from','to',...]; rename to consistent capitals for Visualizer sample
    branch_df_renamed = branch_df.rename(columns={'from': 'From', 'to': 'To'})

    results_dict = {
        'bus_results': bus_results,
        'line_results': branch_df_renamed.to_dict(orient='records'),
        'total_loss_pu': result.total_loss_pu,
        'converged': result.converged,
        'iterations': result.iterations,
        'system_summary': {
            'Total Real Power Loss (p.u.)': result.total_loss_pu,
            'Converged': result.converged,
            'Iterations': result.iterations
        }
    }

    # Save raw solver outputs (CSV + JSON) using ResultsProcessor
    rp = ResultsProcessor({
        'bus_results': results_dict['bus_results'],
        'line_results': results_dict['line_results'],
        'total_loss_pu': results_dict['total_loss_pu'],
        'converged': results_dict['converged'],
        'iterations': results_dict['iterations']
    }, output_dir=out_dir)

    rp.export_to_csv()
    rp.export_to_json()
    print(f"[MAIN] Results exported to {out_dir} (CSV & JSON).")

    # Save solver DataFrames as well
    result.bus_df.to_csv(os.path.join(out_dir, f"bus_results_{timestamp}.csv"), index=False)
    result.branch_df.to_csv(os.path.join(out_dir, f"branch_results_{timestamp}.csv"), index=False)

    # Visualization
    # Visualizer expects bus_df and line_df DataFrames as originally loaded (with BusID / FromBus etc.)
    try:
        viz = Visualizer(bus_df=bus_df, line_df=line_df, results=results_dict, output_dir=plots_dir)
        viz.plot_voltage_profile(save=True)
        viz.plot_power_flow_network(save=True)
        viz.plot_line_losses(save=True)
        viz.plot_system_summary(save=True)
        print(f"[MAIN] Plots saved to {plots_dir}")
    except Exception as e:
        print(f"[MAIN] Warning: visualization failed: {e}")

    # Final message
    print("[MAIN] Pipeline complete. Check the 'results' folder for outputs and 'results/plots' for images.")


def parse_args():
    p = argparse.ArgumentParser(description="Load Flow Analysis Pipeline (Newton-Raphson)")
    p.add_argument("--data-dir", default="data/", help="Directory containing input CSVs (bus_data.csv, line_data.csv, gen_data.csv optional)")
    p.add_argument("--output-dir", default="results/", help="Directory to write CSV/JSON outputs and plots")
    p.add_argument("--base-mva", type=float, default=100.0, help="Base MVA (required if data_format='mw')")
    p.add_argument("--data-format", choices=["pu", "mw"], default="pu", help="Input power units: 'pu' or 'mw'")
    p.add_argument("--tol", type=float, default=1e-8, help="Newton-Raphson tolerance")
    p.add_argument("--max-iter", type=int, default=50, help="Maximum NR iterations")
    p.add_argument("--disable-q-limits", action="store_true", help="Disable PV bus Q-limit enforcement (for debugging)")
    p.add_argument("--verbose", action="store_true", help="Enable verbose solver logging")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
