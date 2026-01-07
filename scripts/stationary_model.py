"""
Stationary (Steady-State) Thermal Model for Heat Capacity Inference

This module implements a simplified approach to inferring building thermal parameters
using steady-state assumptions and linear regression. Unlike the full dynamics.py module,
this approach:

1. Uses finite differences to estimate dT_in/dt from measurements
2. Assumes thermal resistance R is known (from steady-state regression)
3. Infers heat capacity C using linear least squares
4. Validates results via integration forward in time

Key Differences from dynamics.py:
- No gradient-based optimization (uses least squares instead)
- Simpler model (1R1C only, no 2R2C)
- Faster but potentially less accurate
- Good for quick validation / sanity checking

Model:
    C * dT_in/dt = (T_out - T_in)/R + g*Q_solar + eta*P_heat

Parameters:
    - R: Thermal resistance (fixed at R_fixed from data module)
    - C: Heat capacity (inferred)
    - g: Solar gain coefficient (inferred)
    - eta: Heating efficiency coefficient (inferred)

Usage:
    Run this script directly to infer C and visualize results:
    $ cd scripts
    $ python stationary_model.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from data import load_data, R_fixed, C_fixed, prior_model, all_episodes, select, integrator, mse

import jax
import jax.numpy as jnp

# ========================================================================
# Data Preprocessing for Finite Difference Approximation
# ========================================================================

def midpoints(x):
    """
    Calculate midpoints between consecutive samples.

    Used for finite difference approximation: when estimating dT/dt at time t,
    we use (T[t+1] - T[t]) / dt evaluated at the midpoint between t and t+1.

    Args:
        x: Array of values [x0, x1, ..., xN]

    Returns:
        Array of midpoints [(x0+x1)/2, (x1+x2)/2, ..., (xN-1+xN)/2]
    """
    return 0.5 * (x[:-1] + x[1:])

def stack(df):
    """
    Prepare data for finite difference regression.

    Creates feature matrix for linear regression:
    - dT_in: Temperature derivatives (finite difference)
    - T_in, T_out: Temperature measurements at midpoints
    - Q_solar, P_heat: Solar and heating power at midpoints
    - Const: Constant column for bias term

    Args:
        df: DataFrame with columns average_inside_temperature, average_outside_temperature,
            average_solar_radiance, average_energy_consumed

    Returns:
        jnp.array: Stacked features [dT_in, T_in, T_out, Q_solar, P_heat, Const] shape (N-1, 6)
    """
    # Finite difference approximation: dT/dt ≈ (T[t+1] - T[t]) / dt
    dT_in = jnp.diff(df['average_inside_temperature'].values)  # T[t+1] - T[t]

    # Evaluate other variables at midpoints (between t and t+1)
    T_in  = midpoints(df['average_inside_temperature'].values)
    T_out = midpoints(df['average_outside_temperature'].values)
    Q_solar = midpoints(df['average_solar_radiance'].values)
    P_heat = midpoints(df['average_energy_consumed'].values)
    Const = jnp.ones_like(T_in)  # Bias/intercept term

    return jnp.stack([dT_in, T_in, T_out, Q_solar, P_heat, Const], axis=1)

def dt_model(vars, *inputs):
    """
    Linear model for temperature derivative.

    Computes dT_in/dt as linear combination of inputs.

    Args:
        vars: Coefficient vector [a, b, c, d, e]
        *inputs: Input features (T_in, T_out, Q_solar, P_heat, Const)

    Returns:
        float: Predicted dT_in/dt
    """
    return jnp.array(vars) @ jnp.array(inputs)

def infer_heat_capacity(buffer):
    """
    Infer heat capacity C from multiple episodes of data.

    Concatenates data from all episodes and runs least squares regression
    to estimate model parameters.

    Args:
        buffer: List of episode data arrays from stack()

    Returns:
        tuple: (opt_vars, losses) - optimized parameters and MSE loss
    """
    # Combine all episodes into single dataset
    jbuffer = jnp.concatenate(buffer, axis=0)
    print("Optimization buffer shape:", jbuffer.shape)

    # Baseline: predict dT/dt = 0 (temperature doesn't change)
    dT_mse, T_mse, *_ = mse(jnp.mean(jbuffer, axis=0), jbuffer)
    print(f"Score to beat (dT MSE): {dT_mse}")
    print(f"Score to beat (T MSE): {T_mse}")

    # Run regression with RC model structure
    return train_rc(jbuffer)

def train_linear(jbuffer):
    """
    Train fully general linear model (no RC structure).

    Regression: dT_in = a*T_in + b*T_out + c*Q_solar + d*P_heat + e

    This is more flexible but doesn't enforce physics (RC circuit structure).

    Args:
        jbuffer: Stacked data [dT_in, T_in, T_out, Q_solar, P_heat, Const]

    Returns:
        tuple: ([a, b, c, d, e], mse_loss)
    """
    dT_in = jbuffer[:, 0].reshape(-1, 1)  # Target variable
    jfeatures = jbuffer[:, 1:]            # Features (T_in, T_out, Q_solar, P_heat, Const)

    # Least squares: minimize ||dT_in - features @ beta||^2
    beta, loss, *results = np.linalg.lstsq(jfeatures, dT_in, rcond=None)
    (a, b, c, d, e) = list(beta[:, 0])

    return [a, b, c, d, e], loss/len(dT_in)

def train_rc(jbuffer):
    """
    Infer heat capacity C given known resistance R using RC model structure.

    Enforces physics-based structure of 1R1C model:
        C * dT_in/dt = (T_out - T_in)/R + g*Q_solar + eta*P_heat

    Rearranging:
        dT_in/dt = (1/RC)*(T_out - T_in) + (g/C)*Q_solar + (eta/C)*P_heat

    Features are constructed as:
        - (T_out - T_in): Temperature difference (drives heat flow)
        - Q_solar: Solar radiation
        - P_heat: Heating power

    This enforces the RC circuit structure (unlike train_linear which is unconstrained).

    Args:
        jbuffer: Stacked data [dT_in, T_in, T_out, Q_solar, P_heat, Const]

    Returns:
        tuple: ([decay, coupling, solar, heating, bias], mse_loss)
            - decay: -1/RC (negative thermal decay rate)
            - coupling: +1/RC (outdoor coupling)
            - solar: g (solar gain)
            - heating: eta (heating efficiency)
            - bias: 0.0 (no bias term in RC model)
    """
    # Extract columns
    dT_in = jbuffer[:, 0].reshape(-1, 1)   # Target: dT_in/dt
    T_in = jbuffer[:, 1].reshape(-1, 1)    # Indoor temperature
    T_out = jbuffer[:, 2].reshape(-1, 1)   # Outdoor temperature
    Q_solar = jbuffer[:, 3].reshape(-1, 1) # Solar radiation
    P_heat = jbuffer[:, 4].reshape(-1, 1)  # Heating power

    # Build physics-informed features
    # Feature 1: (T_out - T_in) - drives heat flow through resistance R
    # Feature 2: Q_solar - solar heat gain
    # Feature 3: P_heat - HVAC heating power
    jfeatures = jnp.concatenate([T_out - T_in, Q_solar, P_heat], axis=1)

    # Least squares regression
    beta, loss, *results = np.linalg.lstsq(jfeatures, dT_in, rcond=None)
    (a, b, c) = list(beta[:, 0])

    # a = coefficient for (T_out - T_in) = 1/RC
    # Since we want separate coefficients for T_in and T_out in the general form,
    # we return:
    #   -a for T_in term (represents -1/RC)
    #   +a for T_out term (represents +1/RC)
    #   b for solar (g/C)
    #   c for heating (eta/C)
    return [-a, a, b, c, 0.0], loss/len(dT_in)

# Run heat capacity inference
print("\n" + "=" * 60)
print("Inferring Heat Capacity C (R fixed from regression)")
print("=" * 60)

# Extract time series data per episode
raw_data = load_data()
buffer = []

for S, Y in all_episodes:
    episode_data = select(raw_data, S, Y)
    print(f"Processing Substation {S}, Year {Y}, Samples: {len(episode_data)}")
    real_dt = episode_data['timestamp_local'].diff()
    missing = episode_data[real_dt > pd.Timedelta(hours=1.0)]
    print(missing.describe())
    if Y != 2024 or len(missing) > 0:
        episode_data = episode_data.iloc[:2] # Skip 2022 data for now
    buffer.append(stack(episode_data))

print(f"Using R = {R_fixed:.6f} °C/kW from steady-state regression")

opt_vars, losses = infer_heat_capacity(
    buffer=buffer
)

loss = float(losses[0])
print(f"\n=== Optimized Parameters ===")
print(f"Loss (MSE): {loss:.6f}")
print(f"Thermal decay rate (-1/RC): {opt_vars[0]:.6f} 1/hour")
print(f"Outdoor coupling (1/RC): {opt_vars[1]:.6f} 1/hour")
print(f"Solar gain g: {opt_vars[2]:.6f} °C/kWh")
print(f"Heating efficiency (1/C): {opt_vars[3]:.6f} °C/kWh")
print(f"Learned residual: {opt_vars[4]:.6f}")
mRC = 1/opt_vars[0]
RC = 1/opt_vars[1]
C = 1/opt_vars[3]
print(f"\n=== Estimated Parameters ===")
print(f"R (fixed): {R_fixed:.6f} °C/kW")
print(f"Heat Capacity C: {-mRC/R_fixed:.6f} or {RC/R_fixed:.6f} or {C:.6f} or kWh/°C")
print(f"Time Constant RC: {-mRC:.6f} or {RC:.6f} or {R_fixed*C:.6f} hours")


def mpc_benchmark(model, horizon, episode):
    if (len(episode) < horizon):
        print("Episode too short for MPC benchmark.")
        return float('nan')
    scores = [s for s in mpc_benchmark_scores(model, horizon, episode)]
    return np.mean(scores)

def mpc_benchmark_scores(model, horizon, episode):
    sample_times = np.random.randint(0, len(episode) - horizon, size=256)
    for i, t in enumerate(sample_times):
        #print(f"Evaluating MPC segment {i+1}/{len(sample_times)}: [{t} to {t+horizon}] in {len(episode)}")
        segment = episode[t:t+horizon]
        
        T_in = segment[:, 1]
        T_in_0 = segment[0, 1]
        T_in_predict, dT_in_predict = integrator(dt_model, dt=1.0)(model, T_in_0, *segment[:, 2:].T)
        yield mse(T_in_predict, T_in)

# Plot inferred vs measured dT/dt
def plot_inferred_dTdt(buffer, opt_vars):
    #opt_vars = prior_model# jnp.zeros_like(np.array(opt_vars))
    plt.figure(figsize=(12, 6))
    for episode, S in zip(buffer, all_episodes):
        print("\nMPC Benchmark Scores (Horizon = 24h):")
        #print(f"Station {S}: {mpc_benchmark(opt_vars, 24, episode):.6f}")

        dT_in = episode[:, 0]
        T_in = episode[:, 1]
        
        prior = dt_model(prior_model, *episode[:, 1:].T)
        #opt_vars = np.array(opt_vars) - prior_model
        #opt_vars = prior_model

        T_in_0 = episode[0, 1]
        dT_collocated = dt_model(opt_vars, *episode[:, 1:].T)
        T_in_predict, dT_in_predict = integrator(dt_model, dt=1.0)(opt_vars, T_in_0, *episode[:, 2:].T)

        cross_mse = mse(dT_in_predict, dT_collocated)
        dT_mse = mse(dT_collocated + prior, dT_in)
        dT_mse2 = mse(dT_in_predict, dT_in)
        T_mse = mse(T_in_predict, T_in)
        plt.plot(T_in_predict[:24*3], label=f'Predicted T (Station {S}) = {T_mse}', alpha=0.7)
        plt.plot(T_in[:24*3], label=f'Measured T (Station {S})', alpha=0.7)
        #plt.plot(T_predicted[:24*5], label='Predicted T', alpha=0.7)
        #plt.plot(T_in[:24*5], label='Measured T', alpha=0.7)
        #plt.plot(T_predicted[4:24*5], label='Predicted T (Shift 4)', alpha=0.7)
        #plt.plot((dT_collocated - dT_in)[:24*14], label=f'RC residuals in dT (Station {S}) = {dT_mse}', alpha=0.7)
        #plt.plot((dT_collocated - dT_in), label=f'Error in dT (Station {S}) = {dT_mse}', alpha=0.7)
        #plt.plot((dT_in_predict - dT_in), label=f'Error in dT (Station {S}) = {dT_mse}', alpha=0.7)
        #plt.plot((jnp.mean(T_in) - T_in), label='Baseline Error', alpha=0.7)
        #plt.plot((T_in_predict - T_in)[:24*3], label=f'Error in T (Station {S}) = {T_mse}', alpha=0.7)
        #plt.plot((jnp.mean(T_in) - T_in), label='Baseline Error', alpha=0.7)
    plt.xlabel('Time Step')
    plt.ylabel('dT/dt (°C/hour)')
    plt.title('Measured vs Inferred Indoor Temperature Change Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

plot_inferred_dTdt(
    buffer=buffer,
    opt_vars=opt_vars
)