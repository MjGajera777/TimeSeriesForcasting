"""Lightweight Software-Only Digital Twin & Wireless Mesh Simulator.

Simulates multi-node rural agriculture telemetry (packet loss, multi-hop latency,
node battery drain, and forecast-aware irrigation/pump dispatch) consuming
calibrated forecast intervals from `agri_pilot_demo.py`.

All telemetry and mesh metrics are SYNTHETIC / PLACEHOLDER (no physical
LoRa/ESP32 hardware is attached in this branch).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .agri_pilot_demo import run_agri_pilot_demo


@dataclass(frozen=True)
class MeshNodeSpec:
    """Configuration for a simulated wireless mesh sensor/actuator node."""

    node_id: str
    role: str  # "sensor", "relay", "actuator", "gateway"
    hops_to_gateway: int
    base_link_loss: float  # per-hop packet loss probability
    battery_wh: float
    idle_w: float
    tx_w: float
    initial_soc_pct: float = 85.0


DEFAULT_FARM_MESH: tuple[MeshNodeSpec, ...] = (
    MeshNodeSpec("soil_node_north", "sensor", hops_to_gateway=2, base_link_loss=0.04, battery_wh=18.5, idle_w=0.04, tx_w=0.45),
    MeshNodeSpec("soil_node_south", "sensor", hops_to_gateway=2, base_link_loss=0.05, battery_wh=18.5, idle_w=0.04, tx_w=0.45),
    MeshNodeSpec("weather_station", "relay", hops_to_gateway=1, base_link_loss=0.02, battery_wh=37.0, idle_w=0.08, tx_w=0.55),
    MeshNodeSpec("pump_controller", "actuator", hops_to_gateway=1, base_link_loss=0.02, battery_wh=74.0, idle_w=0.15, tx_w=0.65),
)


def simulate_mesh_and_twin(
    forecast_df: pd.DataFrame,
    nodes: Sequence[MeshNodeSpec] = DEFAULT_FARM_MESH,
    gateway_battery_kwh: float = 12.0,
    gateway_init_soc_pct: float = 65.0,
    min_soc_guard_pct: float = 25.0,
    pump_kw: float = 1.5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run hourly digital-twin energy balance + wireless mesh telemetry simulation."""
    rng = np.random.default_rng(seed)
    n_steps = len(forecast_df)

    # 1. Wireless mesh telemetry simulation per node & hour
    node_soc = {n.node_id: n.initial_soc_pct for n in nodes}
    mesh_rows: list[dict[str, object]] = []

    for step_idx, row in forecast_df.iterrows():
        ts = row["timestamp"]
        for node in nodes:
            # Multi-hop delivery probability: (1 - p_hop)^hops
            p_deliver = (1.0 - node.base_link_loss) ** max(1, node.hops_to_gateway)
            delivered = bool(rng.random() < p_deliver)
            retries = 0 if delivered else int(rng.integers(1, 4))
            latency_ms = float(
                35.0 * node.hops_to_gateway + 18.0 * retries + rng.normal(8.0, 3.0)
            )
            latency_ms = max(10.0, latency_ms)

            # Hourly energy draw (idle + short TX duty cycle + retries)
            tx_duty = 0.02 * (1 + retries)
            energy_wh = node.idle_w * (1.0 - tx_duty) + node.tx_w * tx_duty
            node_soc[node.node_id] = max(0.0, node_soc[node.node_id] - 100.0 * energy_wh / node.battery_wh)

            mesh_rows.append(
                {
                    "timestamp": ts,
                    "node_id": node.node_id,
                    "role": node.role,
                    "hops": node.hops_to_gateway,
                    "delivered": delivered,
                    "retries": retries,
                    "latency_ms": latency_ms,
                    "node_soc_pct": node_soc[node.node_id],
                }
            )

    mesh_df = pd.DataFrame(mesh_rows)

    # 2. Gateway Digital Twin & Forecast-Aware Pump Dispatch
    gw_soc = gateway_init_soc_pct
    twin_rows: list[dict[str, object]] = []
    for step_idx, row in forecast_df.iterrows():
        ts = row["timestamp"]
        p10_kw = float(row["pred_p10_kw"])
        p50_kw = float(row["pred_p50_kw"])
        p90_kw = float(row["pred_p90_kw"])
        actual_kw = float(row["actual_solar_kw"])
        base_load_kw = float(row["load_kw"])

        # Uncertainty-aware dispatch rule (mirrors 10_actions.tex conservative margin):
        # Dispatch irrigation pump if lower-bound solar (p10) covers pump or SoC has safe headroom.
        soc_headroom = gw_soc > (min_soc_guard_pct + 15.0)
        solar_margin_ok = p10_kw >= 0.65 * pump_kw
        if gw_soc <= min_soc_guard_pct:
            action = "SHED_LOAD_BATTERY_GUARD"
            dispatched_pump_kw = 0.0
        elif solar_margin_ok or (soc_headroom and p50_kw >= 0.50 * pump_kw):
            action = "DISPATCH_PUMP"
            dispatched_pump_kw = pump_kw
        else:
            action = "HOLD_LOW_SOLAR_MARGIN"
            dispatched_pump_kw = 0.0

        total_load_kw = base_load_kw + dispatched_pump_kw
        net_kw = actual_kw - total_load_kw
        gw_soc = float(np.clip(gw_soc + 100.0 * net_kw / gateway_battery_kwh, 10.0, 98.0))

        twin_rows.append(
            {
                "timestamp": ts,
                "actual_solar_kw": actual_kw,
                "pred_p10_kw": p10_kw,
                "pred_p50_kw": p50_kw,
                "pred_p90_kw": p90_kw,
                "total_load_kw": total_load_kw,
                "pump_action": action,
                "gateway_soc_pct": gw_soc,
            }
        )

    twin_df = pd.DataFrame(twin_rows)
    summary = {
        "n_steps": float(n_steps),
        "mesh_pdr": float(mesh_df["delivered"].mean()),
        "mesh_latency_p95_ms": float(np.percentile(mesh_df["latency_ms"], 95)),
        "min_node_soc_pct": float(mesh_df["node_soc_pct"].min()),
        "pump_dispatch_hours": float((twin_df["pump_action"] == "DISPATCH_PUMP").sum()),
        "battery_guard_hours": float((twin_df["pump_action"] == "SHED_LOAD_BATTERY_GUARD").sum()),
        "final_gateway_soc_pct": float(twin_df["gateway_soc_pct"].iloc[-1]),
    }
    return mesh_df, twin_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run software-only digital twin & wireless mesh simulation.")
    parser.add_argument("--days", type=int, default=14, help="Days for upstream synthetic forecast demo.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    demo_res = run_agri_pilot_demo(days=args.days, seed=args.seed)
    forecast_df = demo_res["forecast_df"]
    _, _, summary = simulate_mesh_and_twin(forecast_df, seed=args.seed)

    print("=== [SYNTHETIC / PLACEHOLDER] Digital Twin & Wireless Mesh Sim ===")
    print(f"Simulated horizon      : {int(summary['n_steps'])} hours ({len(DEFAULT_FARM_MESH)} mesh nodes)")
    print(f"Mesh packet delivery   : {summary['mesh_pdr'] * 100.0:.2f}%")
    print(f"Mesh latency (p95)     : {summary['mesh_latency_p95_ms']:.1f} ms")
    print(f"Min node battery SoC   : {summary['min_node_soc_pct']:.2f}%")
    print(f"Pump dispatch hours    : {int(summary['pump_dispatch_hours'])} / {int(summary['n_steps'])}")
    print(f"Battery guard events   : {int(summary['battery_guard_hours'])}")
    print(f"Final gateway SoC      : {summary['final_gateway_soc_pct']:.2f}%")


if __name__ == "__main__":
    main()
