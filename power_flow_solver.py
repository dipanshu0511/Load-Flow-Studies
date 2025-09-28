# power_flow_solver.py
"""
Newton-Raphson AC Power Flow Solver (dense)
-------------------------------------------
Author : Dipanshu Tripathi (for Load Flow Analysis project)
Purpose: Implement a robust Newton-Raphson load-flow solver supporting Slack/PV/PQ buses,
         PV Q-limit enforcement (PV->PQ), detailed output tables and branch flows.

Usage (high-level):
    solver = NewtonRaphsonSolver(system_data, base_mva=100.0, data_format='pu', tol=1e-8)
    result = solver.run()
    # result.bus_df, result.branch_df, result.total_loss_pu, result.converged, result.iterations

Expectations for `system_data`:
    - system_data is a dict with at least two keys: 'buses' and 'branches'.
    - system_data['buses'] should be an iterable of mappings (dict-like) with keys:
        bus id: 'bus' or 'BusID' (int)
        type: 'type' or 'Type' (str: 'SLACK'|'PV'|'PQ') (case-insensitive)
        P_gen / Pg / Pgen (float)           -- optional (defaults 0)
        Q_gen / Qg / Qgen (float)           -- optional (defaults 0)
        P_load / Pd / Pload (float)         -- optional (defaults 0)
        Q_load / Qd / Qload (float)         -- optional (defaults 0)
        V_set / V / Vspec (float)           -- optional; required for PV/SLACK
        Qmin, Qmax (floats)                 -- optional; used for PV limit enforcement
    - system_data['branches'] should be iterable of mappings with keys:
        FromBus / from / fbus (int)
        ToBus   / to   / tbus (int)
        R (float)  - series resistance (p.u. or ohm converted externally)
        X (float)  - series reactance
        B (float)  - total line shunt susceptance (optional, defaults 0)
        tap (float) - optional transformer tap (default 1.0)  <-- NOT used deeply in flow calc here
Notes:
    - By default `data_format='pu'` (i.e. power data already in p.u.). If your bus powers are in MW/MVAr,
      set data_format='mw' and provide `base_mva` so conversions are applied.
    - This implementation uses a dense Jacobian (numpy) and is best for small-to-medium systems.
      For large systems prefer a sparse implementation (scipy.sparse).
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

# -----------------------------
# Result container
# -----------------------------
@dataclass
class LoadFlowResult:
    bus_df: pd.DataFrame
    branch_df: pd.DataFrame
    V: np.ndarray              # complex voltages (p.u.)
    P_injected: np.ndarray     # P injections (p.u.)
    Q_injected: np.ndarray     # Q injections (p.u.)
    total_loss_pu: float
    converged: bool
    iterations: int
    mismatch_history: List[float]


# -----------------------------
# Helper utilities
# -----------------------------
def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    """Try several possible keys in dict and return the first match (case-insensitive)."""
    for k in keys:
        if k in d:
            return d[k]
    # try case-insensitive match
    low_map = {kk.lower(): kk for kk in d.keys()}
    for k in keys:
        lk = k.lower()
        if lk in low_map:
            return d[low_map[lk]]
    return default


def _normalize_bus_records(buses: List[Dict[str, Any]], data_format: str, base_mva: float):
    """
    Turn arbitrary bus dicts into aligned arrays indexed by internal index 0..n-1.
    Returns:
        - bus_index_map: dict {bus_id -> idx}
        - arrays: type_list, P_gen_pu, Q_gen_pu, P_load_pu, Q_load_pu, V_spec (or None), Qmin_pu, Qmax_pu
    """
    # collect bus ids and sort them to have deterministic ordering
    bus_ids = []
    for rec in buses:
        bid = _safe_get(rec, ['bus', 'BusID', 'bus_i', 'bus_id'])
        if bid is None:
            raise ValueError("Each bus record must contain a bus id ('bus' or 'BusID').")
        bus_ids.append(int(bid))
    unique_ids = sorted(set(bus_ids))
    idx_map = {bid: idx for idx, bid in enumerate(unique_ids)}
    n = len(unique_ids)

    # prepare arrays
    type_list = ['PQ'] * n
    P_gen = np.zeros(n, dtype=float)
    Q_gen = np.zeros(n, dtype=float)
    P_load = np.zeros(n, dtype=float)
    Q_load = np.zeros(n, dtype=float)
    V_spec = [None] * n
    Qmin = np.full(n, -np.inf, dtype=float)
    Qmax = np.full(n,  np.inf, dtype=float)

    for rec in buses:
        bid = int(_safe_get(rec, ['bus', 'BusID', 'bus_i', 'bus_id']))
        i = idx_map[bid]
        # bus type
        btype = _safe_get(rec, ['type', 'Type'], default='PQ')
        btype = str(btype).strip().upper()
        if btype in ('SLACK', 'SWING', 'Slack'.upper()):
            type_list[i] = 'SLACK'
        elif btype in ('PV', 'GEN', 'PV_BUS'):
            type_list[i] = 'PV'
        else:
            type_list[i] = 'PQ'

        # generations and loads (accept multiple key names)
        pg = _safe_get(rec, ['P_gen', 'Pg', 'Pgen', 'P_Gen', 'P'], 0.0)
        qg = _safe_get(rec, ['Q_gen', 'Qg', 'Qgen', 'Q_Gen', 'Q'], 0.0)
        pd = _safe_get(rec, ['P_load', 'Pd', 'Pload', 'P_D'], 0.0)
        qd = _safe_get(rec, ['Q_load', 'Qd', 'Qload', 'Q_D'], 0.0)

        # convert to floats
        P_gen[i] = float(pg) if pg is not None else 0.0
        Q_gen[i] = float(qg) if qg is not None else 0.0
        P_load[i] = float(pd) if pd is not None else 0.0
        Q_load[i] = float(qd) if qd is not None else 0.0

        # voltage spec
        vset = _safe_get(rec, ['V_set', 'V', 'Vspec', 'V_sp'], None)
        V_spec[i] = (float(vset) if vset is not None else None)

        # Q limits
        qmin = _safe_get(rec, ['Qmin', 'Q_min'], None)
        qmax = _safe_get(rec, ['Qmax', 'Q_max'], None)
        if qmin is not None:
            Qmin[i] = float(qmin)
        if qmax is not None:
            Qmax[i] = float(qmax)

    # convert MW->p.u. if data_format == 'mw'
    if data_format.lower() == 'mw':
        if base_mva is None or base_mva <= 0:
            raise ValueError("base_mva must be provided and > 0 when data_format='mw'.")
        P_gen = P_gen / base_mva
        Q_gen = Q_gen / base_mva
        P_load = P_load / base_mva
        Q_load = Q_load / base_mva
        Qmin = Qmin / base_mva
        Qmax = Qmax / base_mva

    # return
    return idx_map, unique_ids, type_list, P_gen, Q_gen, P_load, Q_load, V_spec, Qmin, Qmax


def _build_ybus_from_branches(branches: List[Dict[str, Any]], idx_map: Dict[int, int], n: int):
    """
    Build a dense Ybus (complex numpy array) from branch list.
    Branch record expects fields: FromBus/ToBus (ids), R, X, B (optional), tap (optional).
    Note: This is a minimal builder for series R+jX and half-shunt B/2. Transformer tap supported minimally.
    """
    Y = np.zeros((n, n), dtype=complex)
    for rec in branches:
        fb = int(_safe_get(rec, ['FromBus', 'from', 'fbus', 'f'], None))
        tb = int(_safe_get(rec, ['ToBus',   'to',   'tbus', 't'], None))
        if fb is None or tb is None:
            raise ValueError("Branch record must contain FromBus and ToBus (keys: FromBus/ToBus).")
        if fb not in idx_map or tb not in idx_map:
            raise ValueError(f"Branch references unknown bus ids: {fb} - {tb}")

        i = idx_map[fb]
        j = idx_map[tb]
        R = float(_safe_get(rec, ['R', 'r'], 0.0))
        X = float(_safe_get(rec, ['X', 'x'], 0.0))
        B = float(_safe_get(rec, ['B', 'b', 'B_shunt'], 0.0))  # total B (can be zero)
        tap = float(_safe_get(rec, ['tap', 'ratio'], 1.0))
        shift = float(_safe_get(rec, ['shift', 'phase_shift'], 0.0))

        z = complex(R, X)
        if z == 0:
            raise ValueError(f"Zero impedance for branch {fb}-{tb} not allowed.")
        y = 1.0 / z

        # Minimal transformer tap handling: assume tap is magnitude only (no complex shift)
        # More advanced modelling can be added in ybus_builder module later.
        if tap == 0:
            raise ValueError("Transformer tap cannot be zero.")
        a = tap  # scalar

        # off-nominal tap: modify self and mutual accordingly
        # using simple model: Yii += (y / (a*a)) + j*B/2 ; Yjj += y + j*B/2 ; Yij -= y / a ; Yji -= y / a
        Y[i, i] += y / (a * a) + 1j * (B / 2.0)
        Y[j, j] += y + 1j * (B / 2.0)
        Y[i, j] -= y / a
        Y[j, i] -= y / a

    return Y


# -----------------------------
# Newton-Raphson solver class
# -----------------------------
class NewtonRaphsonSolver:
    def __init__(
        self,
        system_data: Dict[str, Any],
        base_mva: float = 100.0,
        data_format: str = "pu",
        tol: float = 1e-8,
        max_iter: int = 50,
        enforce_q_limits: bool = True,
        verbose: bool = False,
    ):
        """
        system_data: dict with 'buses' and 'branches' collections (see module docstring)
        base_mva: required if data_format == 'mw'
        data_format: 'pu' or 'mw'
        """
        self.system_data = system_data
        self.base_mva = base_mva
        self.data_format = data_format
        self.tol = tol
        self.max_iter = max_iter
        self.enforce_q_limits = enforce_q_limits
        self.verbose = verbose

        # Parsed fields (filled by _prepare)
        self.idx_map = None
        self.unique_bus_ids = None
        self.n = 0
        self.types = None
        self.P_spec = None
        self.Q_spec = None
        self.V_spec = None
        self.Qmin = None
        self.Qmax = None
        self.Y = None

        # runtime state
        self.V = None         # complex voltages
        self.Vmag = None
        self.angles = None

        # bookkeeping for PV->PQ conversions
        self._pv_set = None   # set of indices currently PV

        # prepare data
        self._prepare()

    def _prepare(self):
        # extract and normalize bus records
        buses = self.system_data.get('buses', [])
        branches = self.system_data.get('branches', [])
        if not buses:
            raise ValueError("No buses found in system_data['buses'].")

        idx_map, unique_ids, types, P_gen, Q_gen, P_load, Q_load, V_spec, Qmin, Qmax = \
            _normalize_bus_records(buses, data_format=self.data_format, base_mva=self.base_mva)

        self.idx_map = idx_map
        self.unique_bus_ids = unique_ids
        self.n = len(unique_ids)
        self.types = types
        # net specified injections (generation - load) in p.u.
        P_spec = P_gen - P_load
        Q_spec = Q_gen - Q_load

        self.P_spec = P_spec
        self.Q_spec = Q_spec
        self.V_spec = V_spec
        self.Qmin = Qmin
        self.Qmax = Qmax

        # build Ybus (dense) from branch list
        self.Y = _build_ybus_from_branches(branches, idx_map, self.n)

        # initial state: flat start except V_spec for PV/SLACK
        self.Vmag = np.ones(self.n, dtype=float)
        self.angles = np.zeros(self.n, dtype=float)  # radians
        for bid, idx in self.idx_map.items():
            v = V_spec[idx]
            if v is not None:
                self.Vmag[idx] = float(v)
        # ensure slack bus voltage exists: find slack bus
        slack_indices = [i for i, t in enumerate(self.types) if t == 'SLACK']
        if len(slack_indices) == 0:
            # If no explicit slack, choose bus 0 as slack and set V_spec
            if self.V_spec[0] is None:
                self.V_spec[0] = 1.0
                self.Vmag[0] = 1.0
            self.types[0] = 'SLACK'
            slack_indices = [0]

        # set complex voltages
        self.V = self.Vmag * np.exp(1j * self.angles)

        # initialize PV set
        self._pv_set = set(i for i, t in enumerate(self.types) if t == 'PV')

    def _get_non_slack_and_pq_lists(self):
        slack_buses = [i for i, t in enumerate(self.types) if t == 'SLACK']
        pv_buses = [i for i, t in enumerate(self.types) if t == 'PV']
        pq_buses = [i for i, t in enumerate(self.types) if t == 'PQ']
        non_slack = [i for i in range(self.n) if i not in slack_buses]
        return slack_buses, pv_buses, pq_buses, non_slack

    def run(self) -> LoadFlowResult:
        """Run the Newton-Raphson iterations and return LoadFlowResult."""
        Y = self.Y
        G = Y.real
        B = Y.imag

        slack_buses, pv_buses, pq_buses, non_slack = self._get_non_slack_and_pq_lists()

        # map indices for unknowns
        angle_idx_map = {bus: idx for idx, bus in enumerate(non_slack)}
        pq_idx_map = {bus: idx for idx, bus in enumerate(pq_buses)}

        n_angles = len(non_slack)
        n_pq = len(pq_buses)

        mismatch_history = []
        converged = False
        iterations = 0

        for it in range(self.max_iter):
            iterations = it + 1
            # compute S = V * conj(Y @ V)
            S = self.V * np.conj(Y.dot(self.V))
            P_calc = S.real
            Q_calc = S.imag

            # build mismatch vector: ΔP for non-slack, ΔQ for PQ buses
            mismatch = []
            for i in non_slack:
                mismatch.append(self.P_spec[i] - P_calc[i])
            for i in pq_buses:
                mismatch.append(self.Q_spec[i] - Q_calc[i])
            mismatch = np.array(mismatch, dtype=float)
            max_mis = np.max(np.abs(mismatch)) if mismatch.size > 0 else 0.0
            mismatch_history.append(max_mis)

            if self.verbose:
                print(f"[NR] Iter {it+1:2d}  max|mismatch| = {max_mis:.3e}")

            # check convergence
            if max_mis < self.tol:
                converged = True
                break

            # Build Jacobian blocks
            H = np.zeros((n_angles, n_angles), dtype=float)
            N = np.zeros((n_angles, n_pq), dtype=float) if n_pq > 0 else np.zeros((n_angles, 0))
            M = np.zeros((n_pq, n_angles), dtype=float) if n_pq > 0 else np.zeros((0, n_angles))
            L = np.zeros((n_pq, n_pq), dtype=float) if n_pq > 0 else np.zeros((0, 0))

            # fill H, N, M, L according to textbook formulas
            for ii, i in enumerate(non_slack):
                for jj, j in enumerate(non_slack):
                    if i == j:
                        H[ii, jj] = -Q_calc[i] - (self.Vmag[i]**2) * B[i, i]
                    else:
                        H[ii, jj] = self.Vmag[i] * self.Vmag[j] * (G[i, j] * math.sin(self.angles[i] - self.angles[j]) - B[i, j] * math.cos(self.angles[i] - self.angles[j]))

                for jj, j in enumerate(pq_buses):
                    if i == j:
                        # diagonal N_ii
                        if self.Vmag[i] != 0:
                            N[ii, jj] = (P_calc[i] / self.Vmag[i]) + self.Vmag[i] * G[i, i]
                        else:
                            N[ii, jj] = 0.0
                    else:
                        N[ii, jj] = self.Vmag[i] * (G[i, j] * math.cos(self.angles[i] - self.angles[j]) + B[i, j] * math.sin(self.angles[i] - self.angles[j]))

            for ii, i in enumerate(pq_buses):
                for jj, j in enumerate(non_slack):
                    if i == j:
                        M[ii, jj] = P_calc[i] - (self.Vmag[i]**2) * G[i, i]
                    else:
                        M[ii, jj] = -self.Vmag[i] * self.Vmag[j] * (G[i, j] * math.cos(self.angles[i] - self.angles[j]) + B[i, j] * math.sin(self.angles[i] - self.angles[j]))

                for jj, j in enumerate(pq_buses):
                    if i == j:
                        if self.Vmag[i] != 0:
                            L[ii, jj] = (Q_calc[i] / self.Vmag[i]) - self.Vmag[i] * B[i, i]
                        else:
                            L[ii, jj] = 0.0
                    else:
                        L[ii, jj] = self.Vmag[i] * (G[i, j] * math.sin(self.angles[i] - self.angles[j]) - B[i, j] * math.cos(self.angles[i] - self.angles[j]))

            # Assemble Jacobian
            if n_pq > 0:
                top = np.hstack((H, N))
                bottom = np.hstack((M, L))
                J = np.vstack((top, bottom))
            else:
                J = H

            # Solve for state update dx
            try:
                dx = np.linalg.solve(J, mismatch)
            except np.linalg.LinAlgError:
                # try small regularization
                if self.verbose:
                    print("[NR] Jacobian singular — attempting regularization.")
                eps = 1e-8
                J_reg = J + eps * np.eye(J.shape[0])
                try:
                    dx = np.linalg.solve(J_reg, mismatch)
                except np.linalg.LinAlgError:
                    raise RuntimeError("Jacobian is singular and regularization failed. Aborting NR solver.")

            # update angles (non-slack) and Vmag (PQ)
            for idx, bus in enumerate(non_slack):
                self.angles[bus] += dx[idx]
            for idx, bus in enumerate(pq_buses):
                self.Vmag[bus] += dx[n_angles + idx]

            # update complex voltages
            self.V = self.Vmag * np.exp(1j * self.angles)

            # PV Q-limit enforcement (if enabled)
            if self.enforce_q_limits and len(pv_buses) > 0:
                to_convert = []
                for pv in list(pv_buses):  # copy list
                    # compute current reactive injection Q_calc[pv]
                    Qpv = Q_calc[pv]
                    if Qpv < self.Qmin[pv] - 1e-12:
                        if self.verbose:
                            print(f"[NR] PV bus {pv} Q={Qpv:.6f} < Qmin={self.Qmin[pv]:.6f} -> convert PV->PQ and set Q={self.Qmin[pv]:.6f}")
                        # set Q_spec to Qmin and convert
                        self.Q_spec[pv] = self.Qmin[pv]
                        self.types[pv] = 'PQ'
                        to_convert.append(pv)
                    elif Qpv > self.Qmax[pv] + 1e-12:
                        if self.verbose:
                            print(f"[NR] PV bus {pv} Q={Qpv:.6f} > Qmax={self.Qmax[pv]:.6f} -> convert PV->PQ and set Q={self.Qmax[pv]:.6f}")
                        self.Q_spec[pv] = self.Qmax[pv]
                        self.types[pv] = 'PQ'
                        to_convert.append(pv)
                if to_convert:
                    # update lists & mappings for the next iteration
                    slack_buses, pv_buses, pq_buses, non_slack = self._get_non_slack_and_pq_lists()
                    angle_idx_map = {bus: idx for idx, bus in enumerate(non_slack)}
                    pq_idx_map = {bus: idx for idx, bus in enumerate(pq_buses)}
                    n_angles = len(non_slack)
                    n_pq = len(pq_buses)
                    # continue next iteration with updated bus types

        # end iterations

        # Final computed injections and voltages
        S_final = self.V * np.conj(self.Y.dot(self.V))
        P_final = S_final.real
        Q_final = S_final.imag

        # Compute branch flows and losses (simple line model)
        branch_rows = []
        total_loss = 0.0
        branches = self.system_data.get('branches', [])
        for rec in branches:
            fb = int(_safe_get(rec, ['FromBus', 'from', 'fbus', 'f']))
            tb = int(_safe_get(rec, ['ToBus', 'to', 'tbus', 't']))
            i = self.idx_map[fb]
            j = self.idx_map[tb]
            R = float(_safe_get(rec, ['R', 'r'], 0.0))
            X = float(_safe_get(rec, ['X', 'x'], 0.0))
            z = complex(R, X)
            y = 1.0 / z
            I_ij = (self.V[i] - self.V[j]) * y
            S_ij = self.V[i] * np.conj(I_ij)
            I_ji = (self.V[j] - self.V[i]) * y
            S_ji = self.V[j] * np.conj(I_ji)
            loss = (S_ij + S_ji).real
            total_loss += loss
            branch_rows.append({
                'from': fb, 'to': tb,
                'P_from_to_pu': S_ij.real, 'Q_from_to_pu': S_ij.imag,
                'P_to_from_pu': S_ji.real, 'Q_to_from_pu': S_ji.imag,
                'loss_pu': loss
            })

        # build bus dataframe
        bus_rows = []
        for idx, bid in enumerate(self.unique_bus_ids):
            bus_rows.append({
                'Bus': bid,
                'Type': self.types[idx],
                'V_mag_pu': float(np.round(np.abs(self.V[idx]), 8)),
                'Angle_deg': float(np.round(np.degrees(self.angles[idx]), 8)),
                'P_injected_pu': float(np.round(P_final[idx], 8)),
                'Q_injected_pu': float(np.round(Q_final[idx], 8)),
                'P_spec_pu': float(np.round(self.P_spec[idx], 8)),
                'Q_spec_pu': float(np.round(self.Q_spec[idx], 8)),
            })

        bus_df = pd.DataFrame(bus_rows)
        branch_df = pd.DataFrame(branch_rows)[['from', 'to', 'P_from_to_pu', 'Q_from_to_pu', 'P_to_from_pu', 'Q_to_from_pu', 'loss_pu']]

        result = LoadFlowResult(
            bus_df=bus_df,
            branch_df=branch_df,
            V=self.V,
            P_injected=P_final,
            Q_injected=Q_final,
            total_loss_pu=float(total_loss),
            converged=converged,
            iterations=iterations,
            mismatch_history=mismatch_history
        )
        return result


# -----------------------------
# Example quick-run (if executed directly)
# -----------------------------
if __name__ == "__main__":
    # Minimal demonstration with a small 3-bus system (p.u.)
    sample_system = {
        "buses": [
            {"bus": 1, "type": "SLACK", "P_gen": 0.0, "Q_gen": 0.0, "P_load": 0.0, "Q_load": 0.0, "V_set": 1.06},
            {"bus": 2, "type": "PV",    "P_gen": 0.5, "Q_gen": 0.0, "P_load": 0.0, "Q_load": 0.0, "V_set": 1.045, "Qmin": -0.5, "Qmax": 0.5},
            {"bus": 3, "type": "PQ",    "P_gen": 0.0, "Q_gen": 0.0, "P_load": 0.9, "Q_load": 0.30}
        ],
        "branches": [
            {"FromBus": 1, "ToBus": 2, "R": 0.02, "X": 0.06, "B": 0.0},
            {"FromBus": 1, "ToBus": 3, "R": 0.08, "X": 0.24, "B": 0.0},
            {"FromBus": 2, "ToBus": 3, "R": 0.06, "X": 0.18, "B": 0.0}
        ]
    }
    solver = NewtonRaphsonSolver(sample_system, base_mva=100, data_format='pu', tol=1e-8, verbose=True)
    res = solver.run()
    print("Converged:", res.converged, "Iterations:", res.iterations)
    print(res.bus_df.to_string(index=False))
    print("\nBranch results:\n", res.branch_df.to_string(index=False))
    print("\nTotal loss (p.u.):", res.total_loss_pu)