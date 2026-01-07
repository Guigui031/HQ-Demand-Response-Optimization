"""
Full Winter Tariff Comparison Demo

This script runs the complete tariff comparison analysis over an entire winter season,
demonstrating:
1. How to compare multiple electricity tariffs (Tarif D, Flex D, Adaptive Flex D)
2. MPC-based building control under different pricing schemes
3. Economic and operational metrics for demand response evaluation

Unlike compare_tariffs.py which focuses on a short challenging period, this script
processes the full winter dataset to show seasonal trends and aggregate impacts.

Key Features:
- Filters data to winter months only (heating season)
- Runs MPC simulation for each tariff across entire season
- Computes total costs, peak energy usage, and extreme cold performance
- Generates multi-panel comparison plots

Usage:
    $ cd scripts
    $ python run_demo.py

Expected Output:
    - Cost comparison across tariffs for full winter
    - Energy usage during CPP events
    - Energy usage during extreme cold (<-30°C)
    - Visualization of temperature trajectories and heating power

Runtime: Several minutes (depends on dataset size and MPC horizon)
"""

from data import load_data, out_of_season
from compare_tariffs import (
    simulate_tariffs,
    plot_comparison,
    compute_peak_energy,
    compute_cold_energy,
)
import numpy as np

# ============================================================================
# Data Loading and Filtering
# ============================================================================

# Load full Hydro-Québec dataset
df = load_data()

# Filter to winter heating season only (removes spring/summer/fall)
# This focuses the analysis on when demand response matters most
df = df[~out_of_season(df["timestamp_local"])]

# Filter to single substation for consistency
# Substation C was used in other experiments for validation
df = df[df["substation"] == "C"]

# Sort by time and reset index for clean sequential processing
df = df.sort_values("timestamp_local").reset_index(drop=True)

# Optional: Focus on specific challenging event window
# Uncomment to analyze just around a specific extreme cold CPP event
# interest = np.where((df['challenge_flag'] == 1) & (df['average_outside_temperature'] < -29))[0]
# df = df.iloc[interest[2]-48:interest[2]]

# ============================================================================
# Run Tariff Comparison Simulation
# ============================================================================

# Simulate MPC control under all three tariffs across full winter
# n_steps = len(df)-12 ensures we have lookahead for MPC horizon
print("Starting full winter simulation (this may take a few minutes)...")
results, schedules, totals, n_steps, T_out, Q_solar, T_set, df_slice = simulate_tariffs(
    df,
    n_steps=len(df)-12  # Reserve 12 hours for MPC lookahead
)

# ============================================================================
# Compute Performance Metrics
# ============================================================================

# Total heating energy during CPP challenge windows
peak_energy = compute_peak_energy(df_slice, results, n_steps)

# Total heating energy during extreme cold periods (T_out < -30°C)
# This metric shows performance when heating load is highest
cold_energy = compute_cold_energy(df_slice, results, n_steps, temp_threshold=-30.0)

# ============================================================================
# Display Results
# ============================================================================

print("\n=== Total cost over winter (full data) ===")
for name, cost in totals.items():
    print(f"{name}: ${cost:.2f}")

print("\n=== Heating energy during challenge windows ===")
for name, e_kwh in peak_energy.items():
    print(f"{name}: {e_kwh:.2f} kWh")

print("\n=== Heating energy when T_out < -30C ===")
for name, e_kwh in cold_energy.items():
    print(f"{name}: {e_kwh:.2f} kWh")

# ============================================================================
# Visualization
# ============================================================================

# Generate multi-panel comparison plot showing:
# - Price signals from each tariff
# - Challenge period indicators
# - Outdoor temperature
# - Indoor temperature trajectories
# - Heating power schedules
print("\nGenerating comparison plots...")
plot_comparison(df, results, schedules, n_steps, T_out, Q_solar, T_set)
