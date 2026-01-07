"""
Thermal Building Energy Dynamics - RC Models for System Identification

This module implements resistor-capacitor (RC) thermal models for building energy
dynamics using JAX for automatic differentiation and gradient-based optimization.

Models implemented:
- 1R1C: Single thermal mass model (indoor air only)
- 2R2C: Dual thermal mass model (indoor air + wall/envelope)

Key features:
- Gradient-based parameter inference using Optax optimizers
- Collocation method for handling unobservable states (wall temperature)
- Physical parameter constraints for optimization stability
- Dual solar radiation pathways (direct gain + absorbed gain)

Physics Background:
- R: Thermal resistance (°C/kW) - analogous to electrical resistance
- C: Heat capacity (kWh/°C) - analogous to electrical capacitance
- RC: Time constant (hours) - determines thermal inertia
- Solar gain: Fraction of solar radiation converted to heat

References:
- Course project for IFT6162 - Optimal Control
- Uses real Hydro-Québec building consumption data
"""

import pandas as pd
import numpy as np
import jax.numpy as jnp
import jax
import optax

from data import load_data, winters, integrator, mse

# ============================================================================
# 1R1C THERMAL MODEL
# ============================================================================
#
# Continuous dynamics: C * dT_in/dt = (T_out - T_in)/R + g*Q_solar + eta*P_heat
#
# Discretized (Euler):
#   T_in[k+1] = (1 - dt/(R*C)) * T_in[k] + (dt/(R*C)) * T_out[k]
#               + (dt*g/C) * Q_solar[k] + (dt*eta/C) * P_heat[k]
#
# State: T_in (indoor temperature)
# Inputs: T_out (outdoor temp), Q_solar (solar radiation), P_heat (HVAC power)
# Parameters: [R, C, g, eta] (4 params)
#
# ============================================================================
# 2R2C THERMAL MODEL (Dual Thermal Masses)
# ============================================================================
#
# Continuous dynamics:
#   C_wall * dT_wall/dt = (T_out - T_wall)/R_out - (T_wall - T_in)/R_in + g_wall*Q_solar
#   C_in * dT_in/dt = (T_wall - T_in)/R_in + g_direct*Q_solar + eta*P_heat
#
# Physical interpretation:
#   - R_out: Outdoor-to-wall thermal resistance (insulation)
#   - R_in: Wall-to-indoor thermal resistance (interior surface)
#   - C_wall: Wall/envelope heat capacity (thermal mass)
#   - C_in: Indoor air heat capacity
#
# Solar radiation pathways:
#   1. g_wall: Absorbed by opaque surfaces (walls, roof) → heats thermal mass
#   2. g_direct: Direct gain through windows → heats indoor air immediately
#
# State: [T_in, T_wall]
# Inputs: T_out, Q_solar, P_heat
# Parameters: [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta] (7 params)
#
# ============================================================================

def constrain_params(params):
    """
    Apply physical constraints to 1R1C parameters to ensure stability.

    Transforms unconstrained optimization variables into physically meaningful
    parameters with appropriate bounds. Uses exponential transformation for
    smooth gradients during optimization.

    Constraints:
    - a (thermal decay rate) in [0, 1): must be stable (no exponential growth)
    - b (outdoor coupling) in [0, 1]: must be non-negative and bounded
    - c (solar/heat gains) >= 0: must be non-negative (can only add heat)
    - d (residual): bias term for model errors

    Args:
        params: Unconstrained parameters [a, b, c, d] from optimizer

    Returns:
        jnp.array: Constrained parameters [1/(RC), G/C, 1/C, residual]
            - 1/(RC): Thermal time constant inverse (decay rate)
            - G/C: Solar gain coefficient divided by capacitance
            - 1/C: Inverse of heat capacity
            - residual: Additive bias term
    """
    a, b, c, d = params

    # Exponential transformation ensures positivity with smooth gradients
    # This is crucial for gradient-based optimization stability
    C = jnp.exp(a)  # Heat capacity (always positive via exp)
    R = jnp.exp(b)  # Thermal resistance (always positive via exp)
    G = jnp.exp(c)  # Solar/heating gain (always positive via exp)
    res = 0.0  # Residual term (currently disabled, could use d if needed)

    # Return discretized dynamics coefficients
    # dT/dt = (1/RC)(T_out - T_in) + (G/C)Q_solar + (1/C)P_heat + res
    return jnp.array([
        1 / (R * C),  # Coefficient for temperature difference (decay rate)
        G/C,           # Solar gain coefficient
        1/C,           # Heating power coefficient
        res            # Residual/bias term
    ])


def rc_model_step(T_in_prev, T_out, Q_solar, P_heat, params):
    """Single time step of RC thermal model.
    
    Args:
        T_in_prev: Indoor temperature at previous timestep
        T_out: Outdoor temperature at current timestep
        Q_solar: Solar radiation at current timestep (W/m^2 or similar)
        P_heat: Heating power at current timestep (W or kW)
        params: [b, c, d] model parameters (will be constrained internally)
        
    Returns:
        T_in: Predicted indoor temperature at current timestep
    """
    params_constrained, dt_hours = constrain_params(params), 1.0
    a, b, c, d = params_constrained
    dT_in = a * (T_out - T_in_prev) + b * Q_solar + c * P_heat + d
    T_in = T_in_prev + dt_hours * dT_in
    return T_in


def rc_model_simulate(T_in_0, T_out_series, Q_solar_series, P_heat_series, params):
    """Simulate RC model over entire time series.
    
    Args:
        T_in_0: Initial indoor temperature
        T_out_series: Array of outdoor temperatures [T, ]
        Q_solar_series: Array of solar radiation [T, ]
        P_heat_series: Array of heating power [T, ]
        params: [b, c, d] model parameters
        
    Returns:
        T_in_series: Predicted indoor temperatures [T+1, ]
    """
    def step_fn(T_in_prev, inputs):
        T_out, Q_solar, P_heat = inputs
        T_in = rc_model_step(T_in_prev, T_out, Q_solar, P_heat, params)
        return T_in, T_in_prev
    
    # Stack inputs for scan
    inputs = (T_out_series, Q_solar_series, P_heat_series)
    _, T_in_predicted = jax.lax.scan(step_fn, T_in_0, inputs)
    
    return T_in_predicted[1:]


def loss_fn(params, T_in_measured, T_out_series, Q_solar_series, P_heat_series):
    """Mean squared error loss for parameter inference.
    
    Args:
        params: [b, c, d] model parameters
        T_in_0: Initial indoor temperature
        T_out_series, Q_solar_series, P_heat_series: Input time series
        T_in_measured: Measured indoor temperatures [T+1, ]
        
    Returns:
        loss: MSE between predicted and measured temperatures
    """
    #T_in_collocated = rc_model_step(T_in_measured, T_out_series, Q_solar_series, P_heat_series, params)
    #return mean_squared_error(T_in_collocated[:-1], T_in_measured)
    T_in_predicted = rc_model_simulate(T_in_measured[0], T_out_series, Q_solar_series, P_heat_series, params)
    return mean_squared_error(T_in_predicted, T_in_measured)


def infer_rc_parameters(T_in_measured, T_out_series, Q_solar_series, P_heat_series,
                       initial_params=None, learning_rate=1e-3, iterations=1000):
    """Infer RC model parameters using gradient descent.
    
    Args:
        T_in_measured: Measured indoor temperatures [T+1, ]
        T_out_series: Outdoor temperatures [T, ]
        Q_solar_series: Solar radiation [T, ]
        P_heat_series: Heating power [T, ]
        initial_params: Initial guess for [b, c, d], if None uses heuristic
        learning_rate: Optimizer learning rate
        iterations: Number of optimization steps
        
    Returns:
        params: Optimized [b, c, d] parameters
        losses: Loss history during optimization
    """
    # Convert to JAX arrays
    T_in_measured = jnp.array(T_in_measured)
    T_out_series = jnp.array(T_out_series)
    Q_solar_series = jnp.array(Q_solar_series)
    P_heat_series = jnp.array(P_heat_series)
    
    # Initial parameter guess (in unconstrained space - will be transformed by constrain_params)
    if initial_params is None:
        # Start with reasonable values in unconstrained space
        # These will map to: a~0.5, b~0.5, c~0.5, d~0.5
        params = jnp.array([0.0, 0.0, 0.0, 0.0])
    else:
        params = jnp.array(initial_params)
    
    T_in_0 = T_in_measured[0]
    
    # Setup optimizer with gradient clipping for extra stability
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),  # Clip gradients to prevent explosions
        optax.adam(learning_rate)
    )
    opt_state = optimizer.init(params)
    
    # JIT-compile loss and gradient
    loss_and_grad = jax.jit(jax.value_and_grad(
        lambda p: loss_fn(p, T_in_measured, T_out_series, Q_solar_series, P_heat_series)
    ))
    
    losses = []
    for i in range(iterations):
        loss, grads = loss_and_grad(params)
        losses.append(float(loss))
        
        # Check for NaN/Inf and stop if detected
        if not jnp.isfinite(loss):
            print(f"Warning: Non-finite loss at iteration {i}. Stopping.")
            break
        
        # Apply gradients
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        
        if i % 100 == 0:
            params_constrained = constrain_params(params)
            print(f"Iteration {i}: Loss = {loss:.6f}, Params (constrained) = {params_constrained}")
    
    return params, losses


def interpret_parameters(params):
    """Convert learned parameters back to physical quantities.
    
    Args:
        params: [b, c, d] learned parameters (unconstrained space)
        dt_hours: Time step in hours
        
    Returns:
        dict with R (thermal resistance), C (capacitance), g (solar gain), eta (heating efficiency)
    """
    # First apply constraints to get physical parameters
    params_constrained = constrain_params(params)
    a, b, c, d = params_constrained
    
    # From discretization:
    # a = 1/RC
    # b = g/C
    # c = 1/C
    
    RC_hours = 1.0 / a  # Time constant in hours
    return {
        'RC_time_constant_hours': float(RC_hours),
        'thermal_decay_rate': float(1 - a),
        'outdoor_coupling': float(RC_hours * c),
        'solar_gain_coeff': float(b/c),
        'air_heat_capacity': float(1/c),
        'learned_residual': float(d),
        'params': params.tolist(),
        'constrained_params': params_constrained.tolist()
    }


# ============================================================================
# 2R2C Model (Second-order with two thermal masses)
# ============================================================================

@jax.jit
def constrain_params_2r2c(params):
    """
    Apply physical constraints to 2R2C parameters.

    Transforms unconstrained optimization variables into physically valid 2R2C
    thermal model parameters. Uses softplus activation for smooth gradients and
    guaranteed positivity.

    All parameters must be strictly positive for physical validity:
    - Resistances and capacitances can't be negative
    - Gains represent energy absorption (non-negative)

    Args:
        params: Unconstrained parameters [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta]

    Returns:
        jnp.array: Constrained parameters with appropriate scaling:
            - R_out_c: Outdoor thermal resistance (0.01-inf °C/kW)
            - R_in_c: Indoor thermal resistance (0.01-inf °C/kW)
            - C_wall_c: Wall heat capacity (1-inf kWh/°C)
            - C_in_c: Indoor air heat capacity (1-inf kWh/°C)
            - g_wall_c: Opaque solar gain coefficient (0-inf)
            - g_direct_c: Direct solar gain coefficient (0-inf)
            - eta_c: Heating efficiency coefficient (0-inf)
    """
    R_out, R_in, C_wall, C_in, g_wall, g_direct, eta = params

    # Softplus(x) = log(1 + exp(x)) provides smooth, always-positive outputs
    # Scaling factors chosen based on typical physical ranges
    R_out_c = jax.nn.softplus(R_out) * 0.1 + 0.01      # Outdoor resistance: ~0.01-1.0
    R_in_c = jax.nn.softplus(R_in) * 0.1 + 0.01        # Indoor resistance: ~0.01-1.0
    C_wall_c = jax.nn.softplus(C_wall) * 10.0 + 1.0    # Wall capacitance: ~1-100
    C_in_c = jax.nn.softplus(C_in) * 10.0 + 1.0        # Indoor capacitance: ~1-100
    g_wall_c = jax.nn.softplus(g_wall) * 0.01          # Opaque solar gain: ~0-0.1
    g_direct_c = jax.nn.softplus(g_direct) * 0.01      # Direct solar gain: ~0-0.1
    eta_c = jax.nn.softplus(eta) * 0.01                # Heating efficiency: ~0-0.1

    return jnp.array([R_out_c, R_in_c, C_wall_c, C_in_c, g_wall_c, g_direct_c, eta_c])


@jax.jit
def calculate_dT(params_c, T_in, T_wall, T_out, Q_solar, P_heat):
    """
    Calculate temperature derivatives for 2R2C model.

    Implements the coupled differential equations for dual thermal mass model:
    - Indoor air temperature is affected by: wall conduction, window solar, HVAC
    - Wall temperature is affected by: outdoor heat transfer, indoor coupling, solar absorption

    Args:
        params_c: Constrained parameters [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta]
        T_in: Indoor air temperature (°C)
        T_wall: Wall/envelope temperature (°C)
        T_out: Outdoor temperature (°C)
        Q_solar: Solar radiation (W/m² or similar)
        P_heat: HVAC heating power (kW)

    Returns:
        tuple: (dT_in/dt, dT_wall/dt) temperature derivatives in °C/hour
    """
    R_out, R_in, C_wall, C_in, g_wall, g_direct, eta = params_c

    # Indoor air dynamics: dT_in/dt
    # - Heat flow from wall through interior resistance R_in
    # - Direct solar gain through windows (immediate heating)
    # - HVAC heating power (immediate heating)
    dT_in = (
        (T_wall - T_in) / (R_in * C_in) +      # Conduction from wall
        g_direct * Q_solar / C_in +             # Direct solar gain
        eta * P_heat / C_in                     # HVAC heating
    )

    # Wall/envelope dynamics: dT_wall/dt
    # - Heat flow from outdoors through exterior resistance R_out
    # - Heat flow to/from indoor air through interior resistance R_in
    # - Solar absorption by opaque surfaces (delayed heating via thermal mass)
    dT_wall = (
        (T_out - T_wall) / (R_out * C_wall) +   # Outdoor coupling
        (T_in - T_wall) / (R_in * C_wall) +     # Indoor coupling
        g_wall * Q_solar / C_wall               # Absorbed solar
    )

    return dT_in, dT_wall

@jax.jit
def dT_step(params_c, T_in, T_wall, T_out, Q_solar, P_heat, dt=1.0):
    """
    Perform one Euler integration step for 2R2C model.

    Args:
        params_c: Constrained 2R2C parameters
        T_in, T_wall: Current temperatures
        T_out, Q_solar, P_heat: Current inputs
        dt: Time step (hours)

    Returns:
        tuple: (T_in_next, T_wall_next) temperatures at next timestep
    """
    # Compute derivatives
    dT_in, dT_wall = calculate_dT(params_c, T_in, T_wall, T_out, Q_solar, P_heat)

    # Euler integration: X(t+1) = X(t) + dt * dX/dt
    T_in_next = T_in + dt * dT_in
    T_wall_next = T_wall + dt * dT_wall

    # Safety clipping to prevent numerical instability
    # Wall temperature should stay in reasonable range
    T_wall_next = jnp.clip(T_wall_next, a_min=-30.0, a_max=30.0)

    return T_in_next, T_wall_next

def make_rc2_model_predictors(F, T_in_measured, T_out, Q_solar, P_heat, dt=1.0, vars=(True, True)):
    """
    Factory function to create simulation and collocation predictors for 2R2C model.

    Creates two prediction functions:
    1. simulate: Forward integrate the model (shooting method)
    2. collocate: Vectorized collocation constraint evaluation

    Args:
        F: Dynamics function (e.g., dT_step)
        T_in_measured: Measured indoor temperatures (used as initial conditions or constraints)
        T_out, Q_solar, P_heat: Input time series
        dt: Time step in hours
        vars: Tuple (use_measured_T_in, use_optimized_T_wall) controlling which states to use

    Returns:
        tuple: (rc2_model_simulate, rc2_model_collocate) - two JIT-compiled prediction functions
    """
    @jax.jit
    def rc2_model_simulate(params_c, T_wall_opt):
        """
        Simulate 2R2C model forward in time using measured/optimized states.

        This is the "shooting" approach - integrate forward from initial conditions.
        """
        # Forward integrate T_in and T_wall together
        def T_step(vars_t, inputs_t):
            T_in_t, T_wall_t, T_out_t, Q_solar_t, P_heat_t = inputs_t
            # Choose whether to use predicted state or measured/optimized value
            T_in_t = vars_t[0] if vars[0] else T_in_t      # If vars[0]=True, use predicted T_in
            T_wall_t = vars_t[1] if vars[1] else T_wall_t  # If vars[1]=True, use predicted T_wall
            # Step dynamics forward
            T_pred = F(params_c, T_in_t, T_wall_t, T_out_t, Q_solar_t, P_heat_t, dt)
            return T_pred, (T_in_t, T_wall_t)

        inputs = (T_in_measured, T_wall_opt, T_out, Q_solar, P_heat)

        # Initial state
        state_0 = (T_in_measured[0], T_wall_opt[0])
        # Scan over time series
        state_N, (T_in_pred, T_wall_pred) = jax.lax.scan(T_step, state_0, inputs)

        return T_in_pred[1:], T_wall_pred[1:]  # Skip initial condition (always matches by construction)

    @jax.jit
    def rc2_model_collocate(*params):
        """
        Evaluate collocation constraints (vectorized, no time loop).

        This computes what the next state should be based on current state and dynamics,
        without actually integrating forward. Used for collocation defect constraints.
        """
        params_c, T_wall_opt = params
        # Collocation predictions (vectorized without loops)
        # Evaluate F at all timepoints simultaneously
        T_in_pred, T_wall_pred = F(params_c, T_in_measured, T_wall_opt, T_out, Q_solar, P_heat, dt)
        return T_in_pred[:-1], T_wall_pred[:-1]  # Skip last (no next state to compare)

    return rc2_model_simulate, rc2_model_collocate


def mean_squared_error(y_pred, y_true):
    # Predictions are one step ahead of true values, and the initial state always fits exactly
    return jnp.mean((y_pred - y_true[1:]) ** 2)


def debug_parameters(params_c, T_in_0, T_wall_0, T_in_pred, T_wall_pred):
    """Debug helper to check for problematic parameter values."""
    R_out, R_in, C_wall, C_in, g_wall, g_direct, eta = params_c
    
    print("\n=== Parameter Diagnostics ===")
    print(f"R_out:    {float(R_out):.6f}")
    print(f"R_in:     {float(R_in):.6f}")
    print(f"C_wall:   {float(C_wall):.6f}")
    print(f"C_in:     {float(C_in):.6f}")
    print(f"g_wall:   {float(g_wall):.6f}")
    print(f"g_direct: {float(g_direct):.6f}")
    print(f"eta:      {float(eta):.6f}")
    
    # Check time constants
    print(f"\nTime constant R_in*C_in:   {float(R_in * C_in):.6f}")
    print(f"Time constant R_out*C_wall: {float(R_out * C_wall):.6f}")
    
    # Check for numerical issues
    print(f"\nInitial conditions:")
    print(f"T_in[0]:  {float(T_in_0):.2f}")
    print(f"T_wall[0]: {float(T_wall_0):.2f}")
    
    # Check if any parameters are extreme
    if R_in * C_in < 0.01:
        print("⚠️  WARNING: R_in*C_in is very small - may cause instability!")
    if R_out * C_wall < 0.01:
        print("⚠️  WARNING: R_out*C_wall is very small - may cause instability!")

    # Check for NaN
    if not jnp.isfinite(T_in_pred).all() or not jnp.isfinite(T_wall_pred).all():
        print("\n⚠️  NaN detected in predictions!")
        print(f"T_in has NaN: {jnp.isnan(T_in_pred).any()}")
        print(f"T_wall has NaN: {jnp.isnan(T_wall_pred).any()}")
        # Find first NaN
        if jnp.isnan(T_in_pred).any():
            first_nan = jnp.argmax(jnp.isnan(T_in_pred))
            print(f"First NaN in T_in at timestep {first_nan}")
        if jnp.isnan(T_wall_pred).any():
            first_nan = jnp.argmax(jnp.isnan(T_wall_pred))
            print(f"First NaN in T_wall at timestep {first_nan}")
        

def make_testing_loss_fn(T_in_measured, T_out, Q_solar, P_heat, dt=1.0, support=True):
    vars = (True, not support)
    simulate, collocate \
        = make_rc2_model_predictors(dT_step, T_in_measured, T_out, Q_solar, P_heat, dt, vars)
    
    def loss_fn_matrix(params, T_wall_opt):
        params_c = constrain_params_2r2c(params)
        # Everything looks good, until you integrate the wall temperature as well...
        T_in_pred, T_wall_pred = simulate(params_c, T_wall_opt)
        mse = mean_squared_error(T_in_pred, T_in_measured)
        return mse, T_in_pred, T_wall_pred
    
    return loss_fn_matrix


def make_training_loss_fn(T_in_measured, T_out, Q_solar, P_heat, dt=1.0, shooting_weight=0.5):
    """
    Create training loss function for 2R2C parameter inference with collocation.

    The loss combines two objectives:
    1. Data fitting: Match measured indoor temperatures
    2. Collocation defects: Ensure wall temperature trajectory satisfies dynamics

    This hybrid approach allows learning both model parameters AND unobserved wall
    temperature trajectory simultaneously.

    Args:
        T_in_measured: Measured indoor temperatures
        T_out, Q_solar, P_heat: Input time series
        dt: Time step in hours
        shooting_weight: Weight for collocation vs data fitting (0=pure data, 1=pure collocation)

    Returns:
        loss_fn_collocation: JIT-compiled loss function for optimization
    """
    simulate, collocate \
        = make_rc2_model_predictors(dT_step, T_in_measured, T_out, Q_solar, P_heat, dt, vars=(True, False))

    @jax.jit
    def loss_fn_collocation(opt_vars):
        """
        Combined loss with collocation defect constraints.

        Optimizes jointly over:
        - params: 2R2C model parameters (7 values)
        - T_wall_opt: Wall temperature trajectory (T values)

        Loss components:
        - data_loss: MSE between predicted and measured indoor temperature
        - defect_loss: MSE between predicted wall trajectory and optimized trajectory
        - regularization: Soft constraint to keep parameters in reasonable range

        Defect constraint: next_state ≈ current_state + dt * dynamics(current_state, inputs)
        This is the standard formulation in direct collocation for trajectory optimization.
        """
        params, T_wall_opt = opt_vars
        params_c = constrain_params_2r2c(params)

        # Data fitting loss on T_in (observable state)
        # Ensure model predictions match measured indoor temperature
        T_in_pred, _ = simulate(params_c, T_wall_opt)
        data_loss = mean_squared_error(T_in_pred, T_in_measured)

        # Collocation defect loss on T_wall (unobservable state)
        # Ensure wall temperature trajectory is dynamically consistent
        _, T_wall_pred = collocate(params_c, T_wall_opt)
        defect_loss = mean_squared_error(T_wall_pred, T_wall_opt)

        # Combined loss with regularization
        # shooting_weight controls trade-off: higher = enforce dynamics more strictly
        return (
            (1 - shooting_weight) * data_loss +    # Fit measured data
            shooting_weight * defect_loss +         # Satisfy dynamics
            (params[0] - 2) ** 2                    # Soft constraint: keep R_out near exp(2)
        )

    return loss_fn_collocation


def infer_rc2_parameters(T_in_measured, T_out_series, Q_solar_series, P_heat_series,
                        initial_params=None, initial_T_wall=None, learning_rate=1e-3, iterations=1000, dt=1.0,
                        shooting_weight=0.5):
    """Infer 2R2C model parameters using gradient descent.
    
    Args:
        T_in_measured: Measured indoor temperatures [T, ]
        T_out_series: Outdoor temperatures [T, ]
        Q_solar_series: Solar radiation [T, ]
        P_heat_series: Heating power [T, ]
        initial_params: Initial guess for [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta]
        initial_T_wall: Initial wall temperature (if None, uses T_in_measured[0])
        learning_rate: Optimizer learning rate
        iterations: Number of optimization steps
        dt: Time step in hours
        shooting_weight: Weight for shooting consistency penalty (higher = enforce dynamics more)
        
    Returns:
        params: Optimized parameters
        losses: Loss history
        T_wall_trajectory: Optimized wall temperatures (if multiple_shooting=True)
    """
    # Convert to JAX arrays
    T_in_measured = jnp.array(T_in_measured)
    T_out_series = jnp.array(T_out_series)
    Q_solar_series = jnp.array(Q_solar_series)
    P_heat_series = jnp.array(P_heat_series)
    
    loss_fn_matrix = make_testing_loss_fn(T_in_measured, T_out_series, Q_solar_series, P_heat_series, dt)
    loss_fn_collocation = make_training_loss_fn(T_in_measured, T_out_series, Q_solar_series, P_heat_series, dt, shooting_weight)

    # Initial parameters in unconstrained space (7 params now)
    if initial_params is None:
        # softplus(0) ≈ 0.693
        params = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    else:
        params = jnp.array(initial_params)
    
    # Initial wall temperatures
    if initial_T_wall is None:
        initial_T_wall = T_in_measured.mean()
    
    # Multiple shooting: optimize wall temperatures as variables
    T_wall_opt = jnp.full(len(T_out_series), initial_T_wall)  # Initialize all to same value
    opt_vars = (params, T_wall_opt)  # Joint optimization
        
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate)
    )
    opt_state = optimizer.init(opt_vars)
    loss_and_grad = jax.jit(jax.value_and_grad(loss_fn_collocation))
    
    losses = []
    for i in range(iterations):
        loss, grads = loss_and_grad(opt_vars)
        losses.append(float(loss))
        
        # Check for NaN/Inf
        if not jnp.isfinite(loss):
            print(f"Warning: Non-finite loss at iteration {i}. Stopping.")
            break
        
        if i % 100 == 0:
            params, T_wall_opt = opt_vars
            params_c = constrain_params_2r2c(params)
            matrix_loss, T_in_pred, T_wall_pred = loss_fn_matrix(params, T_wall_opt)
            print(f"Iteration {i}: Loss = {loss:.6f} (or {matrix_loss:.6f})")
            print(f"  Params: R_out={params_c[0]:.4f}, R_in={params_c[1]:.4f}, "
                    f"C_wall={params_c[2]:.2f}, C_in={params_c[3]:.2f}")
            print(f"          g_wall={params_c[4]:.5f}, g_direct={params_c[5]:.5f}, eta={params_c[6]:.5f}")
            print(f"  T_wall range: [{float(jnp.min(T_wall_opt)):.2f}, {float(jnp.max(T_wall_opt)):.2f}]")

            debug_parameters(params_c, T_in_measured[0], T_wall_opt[0], T_in_pred, T_wall_pred)

        # Apply gradients
        updates, opt_state = optimizer.update(grads, opt_state)
        opt_vars = optax.apply_updates(opt_vars, updates)
        
    final_loss = loss_fn_collocation(opt_vars)
    print(f"Final Loss: {final_loss:.6f}")

    params, T_wall_trajectory = opt_vars
    return params, losses, T_wall_trajectory


def interpret_parameters_2r2c(params, dt_hours=1.0):
    """Convert learned 2R2C parameters back to physical quantities."""
    params_c = constrain_params_2r2c(params)
    R_out, R_in, C_wall, C_in, g_wall, g_direct, eta = params_c
    
    # Time constants
    tau_wall = R_out * C_wall  # Outdoor-to-wall time constant
    tau_in = R_in * C_in        # Wall-to-indoor time constant
    
    # Solar split ratio
    g_total = g_wall + g_direct
    if g_total > 1e-6:
        solar_to_wall_pct = 100 * g_wall / g_total
        solar_to_indoor_pct = 100 * g_direct / g_total
    else:
        solar_to_wall_pct = solar_to_indoor_pct = 0.0
    
    return {
        'R_out (outdoor resistance)': float(R_out),
        'R_in (indoor resistance)': float(R_in),
        'C_wall (wall capacitance)': float(C_wall),
        'C_in (indoor capacitance)': float(C_in),
        'tau_wall (hours)': float(tau_wall),
        'tau_in (hours)': float(tau_in),
        'g_wall (opaque solar gain)': float(g_wall),
        'g_direct (window solar gain)': float(g_direct),
        'solar_to_wall (%)': float(solar_to_wall_pct),
        'solar_to_indoor (%)': float(solar_to_indoor_pct),
        'heating_gain_coeff': float(eta),
        'params': params_c.tolist()
    }

def subset(df, winter, substation):
    df = df[(winter[0] <= df['timestamp_local']) & (df['timestamp_local'] <= winter[1])]
    df = df[df['substation'] == substation]
    T_in_measured, T_out, Q_solar, P_heat = df['average_inside_temperature'], df['average_outside_temperature'], df['average_solar_radiance'], df['average_energy_consumed']
    #Q_solar = jnp.full_like(Q_solar, 0.0)  # Ablation study: zero solar radiation
    return jnp.array(T_in_measured), jnp.array(T_out), jnp.array(Q_solar), jnp.array(P_heat)

# Example usage (commented out - user will provide their data)
if __name__ == "__main__":
    df = load_data()
    np.random.seed(42)

    winter = winters()[-1] # Just the last one
    train_set, test_set = 'C', 'C'
    T_in_measured, T_out, Q_solar, P_heat = subset(df, winter, train_set)

    # ===== 1R1C Model =====
    print("=" * 60)
    print("Training 1R1C model...")
    print("=" * 60)
    params_1r1c, losses_1r1c = infer_rc_parameters(
        T_in_measured, T_out, Q_solar, P_heat,
        learning_rate=1e-3, iterations=30000
    )
    
    # ===== 2R2C Model (Collocation) =====
    print("\n" + "=" * 60)
    print("Training 2R2C model (collocation)...")
    print("=" * 60)
    params_2r2c, losses_2r2c, T_wall_opt = infer_rc2_parameters(
        T_in_measured, T_out, Q_solar, P_heat,
        learning_rate=1e-3, iterations=40000
    )
    
    # To calculate the generalization error, we can use substation 'B' as a test set
    T_in_measured, T_out, Q_solar, P_heat = subset(df, winter, test_set)

    print("\n=== 1R1C Results ===")
    interp_1r1c = interpret_parameters(params_1r1c)
    for key, val in interp_1r1c.items():
        print(f"  {key}: {val}")
    
    T_in_pred_1r1c = rc_model_simulate(T_in_measured[0], T_out, Q_solar, P_heat, params_1r1c)
    mse_1r1c = mean_squared_error(T_in_pred_1r1c, T_in_measured)
    print(f"  Final MSE: {mse_1r1c:.4f}")
    
    print("\n=== 2R2C Collocation Results ===")
    interp_2r2c = interpret_parameters_2r2c(params_2r2c)
    for key, val in interp_2r2c.items():
        print(f"  {key}: {val}")
    
    loss_fn_matrix = make_testing_loss_fn(T_in_measured, T_out, Q_solar, P_heat)
    mse_2r2c, T_in_pred_2r2c, T_wall_pred_2r2c = loss_fn_matrix(params_2r2c, T_wall_opt)

    debug_parameters(constrain_params_2r2c(params_2r2c), T_in_measured[0], T_wall_opt[0], T_in_pred_2r2c, T_wall_pred_2r2c)

    # Add initial condition back
    T_in_pred_1r1c = jnp.concatenate([jnp.array([T_in_measured[0]]), T_in_pred_1r1c])
    T_in_pred_2r2c = jnp.concatenate([jnp.array([T_in_measured[0]]), T_in_pred_2r2c])
    T_wall_pred_2r2c = jnp.concatenate([jnp.array([T_wall_opt[0]]), T_wall_pred_2r2c])

    # Save the predictions to CSV file
    predictions_df = pd.DataFrame({
        'T_in_measured': np.array(T_in_measured),
        'T_in_predicted_1r1c': np.array(T_in_pred_1r1c),
        'T_in_predicted_2r2c': np.array(T_in_pred_2r2c),
        'T_wall_optimized': np.array(T_wall_opt),
        'T_wall_predicted': np.array(T_wall_pred_2r2c),
        'T_out': np.array(T_out),
        'Q_solar': np.array(Q_solar),
        'P_heat': np.array(P_heat)
    })
    predictions_df.to_csv('../data/predictions.csv', index=False)
    print(f"\n✓ Predictions saved to 'data/predictions.csv'")

    # Also save parameters to JSON for reproducibility
    import json
    results = {
        'test_substation': test_set,
        'mse_1r1c': float(mse_1r1c),
        'mse_2r2c': float(mse_2r2c),
        'params_1r1c': interp_1r1c,
        'params_2r2c': interp_2r2c
    }
    with open('../data/model_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Model parameters saved to 'data/model_results.json'")

    print(f"\n=== Model Comparison on substation {test_set} ===")
    print(f"  1R1C MSE:            {mse_1r1c:.4f}")
    print(f"  2R2C (collocation):  {mse_2r2c:.4f}  [{100 * (mse_2r2c/mse_1r1c - 1):+.1f}% vs 1R1C]")
    
    # Plot comparison
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(16, 10))
    
    # Temperature predictions
    plt.subplot(4, 2, 1)
    plt.plot(T_in_measured, label='Measured', alpha=0.7, linewidth=1)
    plt.plot(T_in_pred_1r1c, label='1R1C', linestyle='--', linewidth=1.5)
    plt.ylabel('Indoor Temp (°C)')
    plt.legend()
    plt.title(f'1R1C Model (MSE={mse_1r1c:.4f})')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(4, 2, 2)
    plt.plot(T_in_measured, label='Measured', alpha=0.7, linewidth=1)
    plt.plot(T_in_pred_2r2c, label='2R2C', linestyle='--', linewidth=1.5, color='purple')
    plt.ylabel('Indoor Temp (°C)')
    plt.legend()
    plt.title(f'2R2C Collocation (MSE={mse_2r2c:.4f})')
    plt.grid(True, alpha=0.3)
    
    # Inputs
    plt.subplot(4, 2, 3)
    plt.plot(T_out, label='Outdoor', color='blue', linewidth=1)
    plt.plot(Q_solar / 100, label='Solar/100', color='orange', linewidth=1)
    plt.plot(P_heat, label='Heat', color='red', linewidth=1)
    plt.ylabel('Inputs')
    plt.legend()
    plt.title('Input Signals')
    plt.grid(True, alpha=0.3)
    
    # Wall temperature
    plt.subplot(4, 2, 4)
    plt.plot(T_wall_pred_2r2c, label='Wall (optimized)', linestyle=':', linewidth=1.5, color='brown')
    plt.plot(T_in_measured, label='Indoor', alpha=0.5, linewidth=1)
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.title('Wall Temperature (Collocation)')
    plt.grid(True, alpha=0.3)
    
    # Loss curves
    plt.subplot(4, 2, 5)
    plt.plot(losses_1r1c, label='1R1C', linewidth=1.5)
    plt.xlabel('Iteration')
    plt.ylabel('Loss (MSE)')
    plt.title('1R1C Training Loss')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.subplot(4, 2, 6)
    plt.plot(losses_2r2c, label='2R2C', color='purple', linewidth=1.5)
    plt.xlabel('Iteration')
    plt.ylabel('Loss (MSE)')
    plt.title('2R2C Collocation Loss')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Residuals
    plt.subplot(4, 2, 7)
    residuals_1r1c = T_in_pred_1r1c - T_in_measured
    plt.plot(residuals_1r1c, alpha=0.7, linewidth=0.5)
    plt.axhline(jnp.max(residuals_1r1c), color='black', linestyle='--', linewidth=1, label='max residual')
    plt.axhline(np.mean(residuals_1r1c), color='black', linestyle='--', linewidth=1)
    plt.axhline(jnp.min(residuals_1r1c), color='black', linestyle='--', linewidth=1, label='min residual')
    plt.ylabel('Residuals (°C)')
    plt.xlabel('Time')
    plt.title(f'1R1C Residuals (std={float(jnp.var(residuals_1r1c)):.3f} vs {float(jnp.var(T_in_measured)):.3f})')
    plt.legend([f'max residual', 'mean residual', 'min residual'])
    plt.grid(True, alpha=0.3)
    
    plt.subplot(4, 2, 8)
    residuals_2r2c = T_in_pred_2r2c - T_in_measured
    plt.plot(residuals_2r2c, alpha=0.7, linewidth=0.5, color='purple')
    plt.axhline(jnp.max(residuals_2r2c), color='black', linestyle='--', linewidth=1, label='max residual')
    plt.axhline(np.mean(residuals_2r2c), color='black', linestyle='--', linewidth=1)
    plt.axhline(jnp.min(residuals_2r2c), color='black', linestyle='--', linewidth=1, label='min residual')
    plt.ylabel('Residuals (°C)')
    plt.xlabel('Time')
    plt.title(f'2R2C Residuals (std={float(jnp.var(residuals_2r2c)):.3f} vs {float(jnp.var(T_in_measured)):.3f})')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

