"""
Electricity Tariff Comparison for Building HVAC Control

This module compares different Hydro-Québec electricity tariffs to evaluate:
1. Total energy costs under each pricing scheme
2. Heating energy consumed during peak (challenge) periods
3. MPC behavior under different price signals
4. Economic incentives for demand response

Tariffs Compared:
- Tarif D: Simple flat rate (no demand response incentive)
- Tarif Flex D: Critical Peak Pricing (CPP) with fixed peak rates
- Tarif Adaptive Flex D: Temperature-dependent peak pricing (higher rates when colder)

The simulation uses the same MPC + Kalman filter approach from actor.py but runs
it three times in parallel with different price schedules, allowing direct comparison
of controller behavior and costs.

Key Metrics:
- Total cost ($): Sum of energy charges over simulation period
- Peak energy (kWh): Heating energy used during challenge windows
- Cold energy (kWh): Heating energy used when extremely cold
- Indoor comfort: How well temperature tracks setpoint

Usage:
    $ cd scripts
    $ python compare_tariffs.py

Output:
    - Prints cost and energy statistics
    - Displays multi-panel comparison plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import load_data, out_of_season
from tariffs import TarifD, TarifFlexD, TarifAdaptiveFlexD
from actor import run_simulation, kalman_2r2c, JaxNoise


def build_price_schedule(df, tariff, energy_column="average_energy_consumed"):
    """
    Build marginal electricity price schedule using a tariff object.

    For each row in the DataFrame, calculates the marginal price ($/kWh) the
    customer would pay for an additional kWh of consumption, accounting for:
    - Time-of-use (winter vs summer)
    - Tiered pricing (tier 1 vs tier 2 based on cumulative consumption)
    - Peak pricing (challenge flag)
    - Temperature-dependent pricing (for adaptive tariffs)

    Args:
        df: DataFrame with columns:
            - energy_column: Energy consumption (kWh)
            - sample_duration: Time step duration
            - timestamp_local: Timestamp for seasonal detection
            - challenge_flag: CPP event indicator
            - average_outside_temperature: For adaptive pricing
        tariff: Tariff object (TarifD, TarifFlexD, or TarifAdaptiveFlexD)
        energy_column: Column name containing energy consumption

    Returns:
        np.array: Marginal price ($/kWh) for each timestep
    """
    # Extract relevant data
    energy = df[energy_column].to_numpy()  # Energy consumption per timestep
    dt_hours = (df["sample_duration"] / pd.Timedelta(hours=1)).to_numpy()  # Timestep duration

    # Tier thresholds are daily (kWh/day), scale by actual duration
    thresholds = tariff.tier1_threshold * (dt_hours / 24.0)

    # Extract time and environmental data
    months = df["timestamp_local"].dt.month.to_numpy()
    is_peak = df["challenge_flag"].astype(bool).to_numpy()  # CPP event flag
    temps = df["average_outside_temperature"].to_numpy()

    # Build schedule row by row
    schedule = []
    for e, month, peak, temp, th in zip(energy, months, is_peak, temps, thresholds):
        # Determine if current timestep is in winter months
        in_winter = month in getattr(tariff, "winter_months", [12, 1, 2, 3])

        # Calculate marginal rate based on tariff type and conditions
        if isinstance(tariff, TarifD):
            # Simple tiered pricing (no CPP, no seasonal variation)
            rate = tariff.tier1_rate if e < th else tariff.tier2_rate

        elif isinstance(tariff, TarifAdaptiveFlexD):
            # Temperature-dependent CPP with seasonal variation
            if in_winter:
                if peak:
                    # Peak rate increases as temperature drops
                    rate = float(tariff.peak_rate_for_temp(temp))
                else:
                    # Normal winter tiered pricing
                    rate = tariff.winter_tier1_rate if e < th else tariff.winter_tier2_rate
            else:
                # Summer tiered pricing (no peaks in summer)
                rate = tariff.summer_tier1_rate if e < th else tariff.summer_tier2_rate

        else:  # TarifFlexD
            # Fixed CPP with seasonal variation
            if in_winter:
                if peak:
                    # Fixed peak rate during challenges
                    rate = tariff.winter_peak_rate
                else:
                    # Normal winter tiered pricing
                    rate = tariff.winter_tier1_rate if e < th else tariff.winter_tier2_rate
            else:
                # Summer tiered pricing
                rate = tariff.summer_tier1_rate if e < th else tariff.summer_tier2_rate

        schedule.append(rate)

    return np.array(schedule)


def load_subset():
    """
    Load a challenging winter subset for tariff comparison.

    Replicates the data selection logic from actor.py:
    - Filters to winter months only (removes out-of-season data)
    - Focuses on substation C
    - Finds extremely cold CPP events (T_out < -29°C)
    - Takes 48 hours before the 3rd such event for context

    This ensures we're testing tariffs on a realistic, challenging scenario
    where demand response incentives matter most.

    Returns:
        pd.DataFrame: Filtered and indexed data subset
    """
    data = load_data()

    # Filter to winter months and substation C
    data = data[~out_of_season(data["timestamp_local"]) & (data["substation"] == "C")]

    # Find extremely cold CPP events (challenging for HVAC)
    interest = np.where((data["challenge_flag"] == 1) & (data["average_outside_temperature"] < -29))[0]

    # Take 48 hours before the 3rd event (provides context before challenge)
    if len(interest) >= 3:
        data = data.iloc[interest[2] - 48 :]

    return data.reset_index(drop=True)


def simulate_tariffs(df, n_steps=96):
    """
    Run MPC simulation under three different tariffs for comparison.

    Simulates the same building with the same weather and initial conditions
    under three pricing schemes. This allows direct comparison of:
    - How MPC responds to different price signals
    - Total costs under each tariff
    - Energy shifting behavior during peaks
    - Comfort maintenance across tariffs

    Args:
        df: DataFrame with weather, pricing, and setpoint data
        n_steps: Number of hours to simulate (default: 96 = 4 days)

    Returns:
        tuple: (results, schedules, total_costs, n_steps, T_out, Q_solar, T_set, df_slice)
            - results: Dict of simulation outputs per tariff
            - schedules: Price schedules per tariff
            - total_costs: Total energy cost per tariff
            - n_steps: Actual simulation length (may be < requested due to data availability)
            - T_out, Q_solar, T_set: Input sequences
            - df_slice: Data subset used for simulation
    """
    horizon = 12  # must stay in sync with actor.run_simulation
    if len(df) < horizon + 1:
        raise ValueError("Not enough data to simulate.")
    # ensure we always have horizon lookahead available
    n_steps = max(1, min(n_steps, len(df) - horizon))
    seq_len = n_steps + horizon

    params_2r2c = [
        8 * 2 / 3,  # R_out
        8 * 1 / 3,  # R_in
        3 * 3 / 4,  # C_wall
        3 * 1 / 4,  # C_in
        2.0,  # g_wall
        1.0,  # g_direct
        1.0,  # eta
    ]
    filt = kalman_2r2c(params_2r2c)
    noise = JaxNoise(42)

    df_slice = df.iloc[:seq_len]
    T_out = np.array(df_slice["average_outside_temperature"])
    Q_solar = np.array(df_slice["average_solar_radiance"]) / 1000.0
    T_set = np.array(df_slice["average_temperature_setpoint"])
    T_in_true = float(df_slice["average_inside_temperature"].iloc[0])

    tarifs = {
        "Tarif D": TarifD(),
        "Tarif Flex D": TarifFlexD(),
        "Tarif Adaptive Flex D": TarifAdaptiveFlexD(),
    }
    schedules = {name: build_price_schedule(df_slice, tariff) for name, tariff in tarifs.items()}

    results = {}
    total_costs = {}
    for name, schedule in schedules.items():
        T_hist, T_est_hist, P_hist, loss_hist, real_loss_dt = run_simulation(
            filt,
            noise,
            T_out,
            Q_solar,
            schedule,
            T_set,
            T_in_true,
            n_steps,
        )
        results[name] = {
            "T_history": T_hist,
            "T_est_history": T_est_hist,
            "P_heat_history": P_hist,
            "loss_history": loss_hist,
            "real_loss_dt": real_loss_dt,
            "price_schedule": schedule,
        }
        # Compute total energy cost over the simulated horizon
        if hasattr(tarifs[name], "calculate_cost_from_dataframe"):
            costs = tarifs[name].calculate_cost_from_dataframe(df_slice.iloc[:n_steps], energy_column="total_energy_consumed")
            total_costs[name] = float(costs.sum())
        else:
            costs = [
                tarifs[name].calculate_cost(row["total_energy_consumed"], dt_hours=1.0)
                for _, row in df_slice.iloc[:n_steps].iterrows()
            ]
            total_costs[name] = float(np.sum(costs))
    return results, schedules, total_costs, n_steps, T_out, Q_solar, T_set, df_slice


def compute_peak_energy(df_slice, sim_results, n_steps):
    """Compute total heating energy used during challenge windows for each tariff.

    Uses simulated heating power (kW) and per-row sample duration to integrate kWh
    only over rows where `challenge_flag` is true.
    """

    dt_hours = (df_slice["sample_duration"] / pd.Timedelta(hours=1)).to_numpy()
    if not np.isfinite(dt_hours).all():
        dt_hours = np.nan_to_num(dt_hours, nan=1.0, posinf=1.0, neginf=1.0)

    challenge_mask = df_slice["challenge_flag"].astype(bool).to_numpy()
    peak_energy = {}
    for name, res in sim_results.items():
        # P_heat_history has shape (n_steps, horizon); take the applied control column 0.
        p_heat = np.asarray(res["P_heat_history"]).reshape(-1, res["P_heat_history"].shape[-1])[:n_steps, 0]
        energy_kwh = p_heat * dt_hours[:n_steps]
        peak_energy[name] = float(np.sum(energy_kwh[challenge_mask[:n_steps]]))
    return peak_energy


def compute_cold_energy(df_slice, sim_results, n_steps, temp_threshold=-30.0):
    """Compute total heating energy when outdoor temperature is below threshold."""
    dt_hours = (df_slice["sample_duration"] / pd.Timedelta(hours=1)).to_numpy()
    if not np.isfinite(dt_hours).all():
        dt_hours = np.nan_to_num(dt_hours, nan=1.0, posinf=1.0, neginf=1.0)

    cold_mask = (df_slice["average_outside_temperature"].to_numpy() < temp_threshold)
    cold_energy = {}
    for name, res in sim_results.items():
        p_heat = np.asarray(res["P_heat_history"]).reshape(-1, res["P_heat_history"].shape[-1])[:n_steps, 0]
        energy_kwh = p_heat * dt_hours[:n_steps]
        cold_energy[name] = float(np.sum(energy_kwh[cold_mask[:n_steps]]))
    return cold_energy


def plot_comparison(df, sim_results, schedules, n_steps, T_out, Q_solar, T_set):
    time = np.arange(n_steps)
    challenge_mask = df["challenge_flag"].astype(bool).to_numpy()[:n_steps]

    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)

    # Prices
    ax = axes[0]
    for name, sched in schedules.items():
        ax.plot(time, sched[:n_steps], label=name, linewidth=2)
    ax.fill_between(time, 0, 1, where=challenge_mask, color="red", alpha=0.08, transform=ax.get_xaxis_transform(), label="Challenge")
    ax.set_ylabel("$/kWh")
    ax.set_title("Tariff price signals")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Challenge periods
    ax = axes[1]
    ax.step(time, challenge_mask.astype(int), where="post", label="Challenge flag")
    ax.set_ylabel("Challenge")
    ax.set_yticks([0, 1])
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Outside temperature
    ax = axes[2]
    ax.plot(time, T_out[:n_steps], label="T_out", color="black")
    ax.set_ylabel("T_out (°C)")
    ax.set_title("Outdoor temperature")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Indoor temperature trajectories
    ax = axes[3]
    for name, res in sim_results.items():
        ax.plot(time, res["T_history"][:n_steps, 0], label=name)
    ax.plot(time, T_set[:n_steps], label="Setpoint", linestyle="--", color="black", alpha=0.7)
    ax.set_ylabel("T_in (°C)")
    ax.set_title("Indoor temperature under each tariff")
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    # Energy consumed (heating power)
    ax = axes[4]
    for name, res in sim_results.items():
        ax.plot(time, res["P_heat_history"][:n_steps, 0], label=name)
    ax.set_ylabel("P_heat (kW)")
    ax.set_xlabel("Time (hours)")
    ax.set_title("Heating power under each tariff")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    df = load_subset()
    results, schedules, total_costs, n_steps, T_out, Q_solar, T_set, df_slice = simulate_tariffs(df)
    peak_energy = compute_peak_energy(df_slice, results, n_steps)
    print("\n=== Total cost over simulated horizon ===")
    for name, cost in total_costs.items():
        print(f"{name}: ${cost:.2f}")
    print("\n=== Heating energy during challenge windows ===")
    for name, e_kwh in peak_energy.items():
        print(f"{name}: {e_kwh:.2f} kWh")
    plot_comparison(df, results, schedules, n_steps, T_out, Q_solar, T_set)


if __name__ == "__main__":
    main()
