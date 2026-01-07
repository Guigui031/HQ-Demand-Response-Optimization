"""
Model Predictive Control with State Estimation for Building HVAC

This module implements MPC for thermal building control with:
1. Kalman filtering for unobservable state estimation (wall temperature)
2. Rolling horizon optimization for heating power scheduling
3. Dynamic electricity pricing (Critical Peak Pricing response)
4. Multi-customer coordination (Multi-CPP) to prevent synchronized rebound peaks

Key Components:
- KalmanFilter: Linear state estimation with process/measurement noise
- ThermalMPC: Model predictive controller with receding horizon
- BlackBoxSimulator: Ground truth building simulator for validation
- Multi-CPP Strategy: Staggered pricing to smooth aggregate load

Physical Context:
- Building has two thermal masses (air + wall) but only air temp is measured
- HVAC power can be modulated to shift consumption away from peak pricing
- Wall acts as thermal battery (stores/releases heat with ~12h time constant)

Reproducibility:
- Uses explicit JAX random keys (JaxNoise wrapper)
- Fixed seeds ensure deterministic simulations
- All randomness is controlled for A/B testing of pricing strategies

References:
- IFT6162 Course Project on Demand Response
- Reproduces Multi-CPP concept from literature on synchronized load shifting
"""

from data import prior_model2, load_data, out_of_season
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp
from typing import Tuple
import optax
import matplotlib.pyplot as plt

class JaxNoise:
    """
    JAX random key wrapper for reproducible noise sampling.
    """
    def __init__(self, seed: int):
        self.key = jax.random.PRNGKey(seed)

    def split(self):
        self.key, subkey = jax.random.split(self.key)
        return subkey

class Noisy:
    """
    Represents a multivariate Gaussian random variable with mean x and covariance P.

    Used throughout Kalman filtering for:
    - State estimates (mean + uncertainty)
    - Process noise covariance Q
    - Measurement noise covariance R

    Key operations:
    - add: Sum of independent Gaussians (e.g., state + noise)
    - apply: Linear transformation (e.g., state transition)
    - mul: Scaling (e.g., for time discretization)
    - sample: Generate random samples for simulation
    """
    def __init__(self, x0 = None, P0 = None, d=None):
        self.d = d or (len(x0) if x0 is not None else P0.shape[0])  # State dimension
        self.x = x0 if x0 is not None else np.zeros((self.d))       # Mean (state estimate)
        self.P = P0 if P0 is not None else np.zeros((self.d,self.d))  # Covariance (uncertainty)

    def add(self, o):
        """
        Add two independent Gaussians.
        If X ~ N(x1, P1) and Y ~ N(x2, P2) are independent,
        then X + Y ~ N(x1 + x2, P1 + P2)
        """
        x = self.x + o.x
        P = self.P + o.P
        return Noisy(x, P)

    def apply(self, F):
        """
        Apply linear transformation to Gaussian.
        If X ~ N(x, P) and Y = FX,
        then Y ~ N(Fx, F P F^T)
        """
        x = F @ self.x
        P = F @ self.P @ F.T
        return Noisy(x, P)

    def mul(self, s):
        """
        Scale Gaussian by scalar.
        If X ~ N(x, P) and Y = sX,
        then Y ~ N(sx, s²P)
        """
        x = s * self.x
        P = s * self.P * s
        return Noisy(x, P)

    def sample(self, noise=None, shape=None):
        """
        Sample from the Gaussian distribution.

        Args:
            noise: JaxNoise instance for reproducible sampling (if None, returns mean)
            shape: Shape for batch sampling

        Returns:
            Sample(s) from N(x, P)
        """
        if noise is None:
            return self.x  # Deterministic (mean)
        return jax.random.multivariate_normal(noise.split(), self.x, self.P, shape)

    def __str__(self):
        return f"Noisy(x={self.x}, P={self.P})"


class KalmanFilter:
    def __init__(self, F, B, Q, H, R):
        """
        Kalman Filter for linear systems.
        
        Args:
            F: State transition matrix
            B: Control input matrix
            H: Observation matrix
            Q: Process noise covariance
            R: Measurement noise covariance
        """
        self.F = F # State transition matrix
        self.B = B # Control matrix
        self.Q = Q # Process noise covariance
        self.H = H # Observation matrix
        self.R = R # Measurement noise covariance
    
    def predict(self, estimate, u):
        """
        Kalman filter prediction step.

        Propagate state estimate forward using dynamics model:
        x' = Fx + Bu + w, where w ~ N(0, Q)

        Args:
            estimate: Current state estimate (Noisy object)
            u: Control input vector

        Returns:
            Noisy: Predicted state estimate (mean and covariance)
        """
        # Apply state transition: F @ estimate
        # Add control input effect: Bu
        # Add process noise: w ~ N(0, Q)
        return estimate.apply(self.F) \
            .add(Noisy(self.B @ u)) \
            .add(self.Q)

    def update(self, estimate, z):
        """
        Kalman filter update (correction) step.

        Incorporate new measurement to refine state estimate:
        z = Hx + v, where v ~ N(0, R)

        Args:
            estimate: Prior state estimate from prediction step
            z: Measurement vector

        Returns:
            Noisy: Updated (posterior) state estimate
        """
        # Predict what measurement should be based on prior estimate
        expect = estimate.apply(self.H).add(self.R)

        # Innovation: difference between actual and expected measurement
        y = z - expect.x

        # Innovation covariance
        S = expect.P

        # Kalman gain: how much to trust measurement vs model
        # K high → trust measurement, K low → trust model
        K = estimate.P @ self.H.T @ np.linalg.inv(S)

        # Update state estimate using innovation
        x = estimate.x + K @ y

        # Update covariance (uncertainty decreases after measurement)
        I = np.eye(estimate.d)
        P = (I - K @ self.H) @ estimate.P

        return Noisy(x, P)
    
    def dynamics(self, state, u, noise=None):
        # Compute next state given current state and control input, with optional process noise
        return self.F @ state + self.B @ u + self.Q.sample(noise)
    
    def observation(self, state, noise=None):
        # Compute observation given current state, with optional measurement noise
        return self.H @ state + self.R.sample(noise)
    
    def discrete(self, dt):
        """
        Create a discrete-time Kalman filter from continuous-time matrices.
        Args:
            dt: Time step for discretization
        Returns:
            KalmanFilter instance with discrete-time matrices
        """
        # Discrete-time approximation of:
        # dx/dt = F x + B u + w
        # (x' - x)/dt = F x + B u + w
        # x' = x + dt * (F x + B u + w)
        # x' = (I + dt*F) x + (dt*B) u + (dt*w)

        # Discretize F and B using Euler method
        F_discrete = np.eye(self.Q.d) + self.F * dt
        B_discrete = self.B * dt
        
        # Discretize Q using simple approximation
        Q_discrete = self.Q.mul(dt)
        
        return KalmanFilter(F_discrete, B_discrete, Q_discrete, self.H, self.R)


class BlackBoxSimulator:
    """
    Simulate the true system dynamics with process and measurement noise.
    """
    def __init__(self, filter: KalmanFilter, initial, noise=None, dt=1.0):
        self.filter = filter
        self.state = initial
        self.noise = noise
        self.dt = dt

    def dt_step(self, *inputs):
        """
        Simulate one time step with given heating power and disturbances.
        
        Args:
            P_heat: Heating power applied
            T_out: Outdoor temperature
            Q_solar: Solar radiation
            
        Returns:
            T_in: Indoor temperature after step
        """
        self.dstate = self.filter.dynamics(self.state, inputs, self.noise)
        self.state = self.state + self.dt * self.dstate
    
    def observe(self):
        return self.filter.observation(self.state, self.noise)


def prior_state(T_in_mean):
    """
    Create prior estimate for Kalman filter based on average indoor temperature.
    """
    T_wall_mean = T_in_mean - 10.0  # Assume wall is slightly cooler
    x0 = jnp.array([T_in_mean, T_wall_mean])
    P0 = jnp.diag(jnp.array([1.0, 5.0]))  # Initial uncertainty
    return Noisy(x0, P0)


def kalman_2r2c(params_2r2c):
    """
    Create a Kalman filter for the 2R2C thermal model.

    Constructs continuous-time linear Kalman filter from 2R2C model parameters.
    The filter estimates both indoor temperature (observable) and wall temperature
    (unobservable) from noisy indoor temperature measurements.

    State: [T_in, T_wall]
    Inputs: [T_out, Q_solar, P_heat]
    Measurement: T_in (indoor temperature only)

    Args:
        params_2r2c: [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta]

    Returns:
        KalmanFilter: Continuous-time Kalman filter for 2R2C model
            Call .discrete(dt) to get discrete-time version for implementation
    """
    R_out, R_in, C_wall, C_in, g_wall, g_direct, eta = params_2r2c

    # Continuous-time dynamics: C * dT/dt = F * T + D * [T_out, Q_solar] + B * P_heat + w
    # where w ~ N(0, Q) is process noise

    # State transition matrix F (temperature coupling)
    # Describes heat flow between indoor air and wall
    F = np.array([
        [-1/R_in,                 1/R_in],              # dT_in/dt: coupling with wall
        [1/R_in,  -(1/R_in + 1/R_out)]                # dT_wall/dt: coupling with indoor & outdoor
    ])

    # Disturbance matrix D (for weather inputs: T_out, Q_solar)
    # These are "inputs" we measure but don't control
    D = np.array([
        [0.0,       g_direct],  # T_out doesn't directly affect indoor air, solar does (windows)
        [1/R_out,   g_wall]     # T_out affects wall, solar absorbed by wall
    ])

    # Control matrix B (for HVAC heating power P_heat)
    # This is the input we actively control
    B = np.array([
        [eta],  # Heating power directly warms indoor air
        [0.0]   # Heating doesn't directly affect wall
    ])

    # Combine disturbance and control into single input matrix
    # Inputs are now: u = [T_out, Q_solar, P_heat]
    B = np.concatenate([D, B], axis=1)

    # Process noise covariance Q
    # Represents model uncertainty / unmodeled dynamics
    # Higher for wall (less certain) than indoor air (more directly observed)
    Q = Noisy(P0=np.array([
        [0.05,  0.0],   # Indoor air process noise variance
        [0.0,   0.50]   # Wall process noise variance (10x higher - less certain)
    ]))

    # Observation matrix H (we only measure indoor temperature)
    # z = H @ [T_in, T_wall]^T = T_in
    H = np.array([[1.0, 0.0]])  # Extract first element (T_in)

    # Measurement noise covariance R
    # Represents sensor noise / measurement uncertainty
    R = Noisy(P0=np.array([[0.1]]))  # Temperature sensor noise ~0.1°C std dev

    # Capacitance matrix C (inverse) for scaling dynamics
    # Pre-multiply to get standard form: dT/dt = C_inv @ F @ T + ...
    C = np.array([
        [1/C_in,   0.0],
        [0.0,      1/C_wall]
    ])

    # Return continuous-time filter (will be discretized before use)
    return KalmanFilter(C @ F, C @ B, Q.apply(C), H, R)


class ThermalMPC:
    """
    Model Predictive Control using 2R2C thermal model.
    
    Handles unobservable wall temperature via state estimation.
    """
    
    def __init__(self, filter: KalmanFilter, estimate:Noisy, horizon, pre_commit=1, dt=1.0):
        """
        Args:
            params_2r2c: [R_out, R_in, C_wall, C_in, g_wall, g_direct, eta]
            R_total: Total resistance (for validation)
            C_total: Total capacitance (for validation)
            dt: Time step (hours)
        """
        self.filter = filter
        self.estimate = estimate
        self.horizon = horizon
        self.pre_commit = pre_commit
        self.time_step = 0
        self.dt = dt

        # Decision variables: heating power at each timestep
        self.P_heat_plan = jnp.ones(self.horizon) * 3.0  # Initial guess
    
    def observe_state(self, real_obs):
        # Update state estimate using Kalman filter
        discrete = self.filter.discrete(self.dt)
        self.estimate = discrete.update(self.estimate, real_obs)

    def update_estimate(self, inputs):
        # Update state estimate using Kalman filter
        discrete = self.filter.discrete(self.dt)
        self.estimate = discrete.predict(self.estimate, inputs)

    def predict_trajectory(self, state_0, inputs_sequence):
        """
        Predict future state trajectory over planning horizon.
        
        Args:
            state_0: Initial state [T_in, T_wall]
            inputs_sequence: Array of inputs [[T_out, Q_solar, P_heat], ...] shape (horizon, 3)
            
        Returns:
            trajectory: Predicted states shape (horizon, 2)
        """
        discrete = self.filter.discrete(self.dt)
        def step_fn(state, inputs):
            next_state = discrete.dynamics(state, inputs)
            return next_state, next_state
        
        _, trajectory = jax.lax.scan(step_fn, state_0, inputs_sequence)
        return trajectory
    
    def objective_dt(self, T_setpoint, P_rate):
        def score_fn(P_heat, T_in):
            """
            Cost function: comfort penalty + energy cost
            """
            # Comfort penalty (squared tracking error)
            comfort_penalty = (T_in - T_setpoint) ** 2 # °C² * hours
            
            # Energy cost
            energy_cost = P_heat * P_rate * self.dt # $
            
            # Combined objective (tune weights based on priorities)
            comfort_weight = 1.0  # Higher = prioritize comfort, utilon/°C²/hour
            cost_weight = 30.0      # Higher = prioritize cost savings, utilon/$
            
            return comfort_weight * comfort_penalty + cost_weight * energy_cost
        return score_fn
    
    def objective(self, forecast, T_setpoint, P_max):
        # Just optimize for the average expected state, not full distribution
        state_current = self.estimate.x
        T_out_forecast = forecast[:, 0]
        Q_solar_forecast = forecast[:, 1]
        P_rate_forecast = forecast[:, 2]
        
        score = self.objective_dt(T_setpoint, P_rate_forecast)

        def score_fn(P_heat):
            """
            Cost function: comfort penalty + energy cost
            """
            # Clip to feasible range
            P_heat = jnp.clip(P_heat, 0.0, P_max)
            
            # Build input sequence
            inputs_seq = jnp.stack([T_out_forecast, Q_solar_forecast, P_heat], axis=1)
            
            # Predict trajectory
            trajectory = self.predict_trajectory(state_current, inputs_seq)
            T_in_pred = trajectory[:, 0]
            
            return jnp.mean(score(P_heat, T_in_pred))
        return score_fn
    
    def replan(self, forecast, T_setpoint=20.0, P_max=10.0):
        """
        Update heating plan (with optional re-optimization).

        Uses pre-commitment strategy: only re-optimize every pre_commit timesteps
        to reduce computational cost. Between re-optimizations, shift the previous
        plan forward (warm-starting) and reuse it.

        Args:
            forecast: Future inputs [[T_out, Q_solar, P_rate], ...] over horizon
            T_setpoint: Desired indoor temperature (°C)
            P_max: Maximum heating power (kW)

        Returns:
            tuple: (P_heat_plan, expected_loss)
                - P_heat_plan: Heating power schedule over horizon
                - expected_loss: Predicted cost of this plan
        """
        # Check if it's time to re-optimize (based on pre-commit period)
        optimize_plan = (self.time_step % self.pre_commit) == 0

        # Shift previous plan forward by one timestep (warm start)
        # This makes optimization start from a good initial guess
        self.P_heat_plan = np.roll(self.P_heat_plan, shift=-1)
        self.P_heat_plan[-1] = self.P_heat_plan[-2]  # Extend last value
        self.time_step += 1

        # Build objective function for current forecast
        objective_fn = self.objective(forecast, T_setpoint, P_max)

        if optimize_plan:
            # Re-optimize the plan
            P_heat_opt, loss = self.mpc_optimize(objective_fn, self.P_heat_plan)
            self.P_heat_plan = jnp.clip(P_heat_opt, 0.0, P_max)  # Enforce power limits
            return self.P_heat_plan, loss
        else:
            # Reuse previous plan (shifted forward)
            loss = objective_fn(self.P_heat_plan)
            return self.P_heat_plan, loss
    
    def mpc_optimize(self, objective_fn, P_heat_opt):
        """
        Model Predictive Control optimization.
        
        Finds optimal heating power sequence over horizon to:
        - Maintain comfort (T_in near setpoint)
        - Minimize energy cost
        - Respect power limits
        
        Args:
            state_current: Current estimated state [T_in, T_wall]
            forecast: Dict with keys 'T_out', 'Q_solar' (arrays of length horizon)
            horizon: Planning horizon (hours)
            T_setpoint: Desired indoor temperature
            price_forecast: Electricity price over horizon (if None, minimize energy)
            P_max: Maximum heating power (kW)
            
        Returns:
            P_heat_optimal: Optimal power sequence (horizon,)
            cost: Predicted total cost
        """
        # Optimize using gradient descent
        optimizer = optax.adam(learning_rate=0.1)
        opt_state = optimizer.init(P_heat_opt)
        objective_fn = jax.value_and_grad(jax.jit(objective_fn))
        
        def step(P_heat, opt_state):
            loss, grads = objective_fn(P_heat)
            updates, opt_state = optimizer.update(grads, opt_state)
            P_heat = optax.apply_updates(P_heat, updates)
            return P_heat, opt_state, loss
        
        for i in range(20):  # Optimization iterations
            P_heat_opt, opt_state, loss = step(P_heat_opt, opt_state)
            if i % 5 == 0:
                print(f"  MPC iter {i}: cost = {loss:.2f}")
        
        return P_heat_opt, float(loss)

def run_simulation(filter, noise, T_out_sequence, Q_solar_sequence, price_schedule, T_setpoint_schedule, T_in_true, n_steps):
    """
    Run closed-loop MPC simulation with Kalman filtering.

    Simulates a full day of building HVAC control with:
    - True system dynamics (with process/measurement noise)
    - MPC controller optimizing comfort vs cost
    - Kalman filter estimating unobserved wall temperature
    - Receding horizon control (apply first action, replan)

    Args:
        filter: KalmanFilter for 2R2C model
        noise: JaxNoise instance for reproducible randomness
        T_out_sequence: Outdoor temperature forecast (°C)
        Q_solar_sequence: Solar radiation forecast (kW/m²)
        price_schedule: Electricity price schedule ($/kWh)
        T_setpoint_schedule: Desired indoor temperature schedule (°C)
        T_in_true: True initial indoor temperature
        n_steps: Number of simulation timesteps (hours)

    Returns:
        tuple: (T_history, T_est_history, P_heat_history, loss_history, real_loss_dt)
            - T_history: True states [T_in, T_wall] over time
            - T_est_history: Estimated states (from Kalman filter)
            - P_heat_history: Heating power plans (horizon x time)
            - loss_history: Expected costs at each timestep
            - real_loss_dt: Realized costs at each timestep
    """
    # Create MPC controller with receding horizon
    pre_commit = 3  # Re-optimize every 3 hours (reduces computation)
    horizon = 12  # 12-hour planning horizon
    state_est = prior_state(T_setpoint_schedule[0])  # Initial state estimate
    mpc = ThermalMPC(filter, state_est, horizon, pre_commit, dt=1.0)

    # Create ground truth simulator with random initial state
    # Noise ensures initial state isn't perfect, making Kalman filtering necessary
    real_state = prior_state(T_in_true).sample(noise)
    simulator = BlackBoxSimulator(filter, real_state, noise, dt=1.0)

    # Storage for simulation results
    T_est_history = []    # Estimated states (from Kalman filter)
    T_history = []        # True states (from simulator)
    P_heat_history = []   # Planned heating power trajectories
    loss_history = []     # Expected costs

    print("Running MPC simulation...")

    # Stack inputs into forecast array for MPC
    forecast = jnp.stack([T_out_sequence, Q_solar_sequence, price_schedule], axis=1)

    # Main simulation loop
    for t in range(n_steps):
        print(f"\nTime {t}h: T_in={mpc.estimate.x[0]:.1f}°C, T_wall_est={mpc.estimate.x[1]:.1f}°C")

        # Record current state (true and estimated)
        T_history.append(simulator.state)
        T_est_history.append(mpc.estimate.x)

        # Kalman update: incorporate new measurement
        mpc.observe_state(simulator.observe())

        # MPC re-planning (or reuse previous plan if pre_commit not reached)
        P_heat_plan, expect_loss = mpc.replan(
                forecast=forecast[t:t+mpc.horizon],  # Rolling horizon
                T_setpoint=T_setpoint_schedule[t],
                P_max=10.0
        )

        # Store planned trajectory and expected loss
        P_heat_history.append(P_heat_plan)
        loss_history.append(expect_loss)

        # Apply first control action (receding horizon principle)
        # Only execute first step, then replan
        P_heat_applied = float(P_heat_plan[0])
        print(f"  Applied power: {P_heat_applied:.2f} kW")

        # Simulate true system response (with process & measurement noise)
        inputs = jnp.array([T_out_sequence[t], Q_solar_sequence[t], P_heat_applied])
        simulator.dt_step(*inputs)          # True dynamics
        mpc.update_estimate(inputs)          # Kalman prediction

    # Add terminal states
    T_est_history.append(mpc.estimate.x)
    T_history.append(simulator.state)

    # Convert to arrays
    T_est_history = np.array(T_est_history)
    T_history = np.array(T_history)
    P_heat_history = np.array(P_heat_history)
    loss_history = np.array(loss_history)

    # Calculate realized (actual) loss based on true temperatures
    # (Compare to expected loss to evaluate MPC performance)
    score = mpc.objective_dt(T_setpoint_schedule[:n_steps], price_schedule[:n_steps])
    real_loss_dt = score(P_heat_history[:, 0], T_history[:-1, 0])

    return T_history, T_est_history, P_heat_history, loss_history, real_loss_dt

# Example usage
def run_mpc_simulation():
    """
    Simulate MPC with state estimation over a day.
    """
    
    data = load_data()
    
    # Generate synthetic weather forecast (replace with real data)
    data = data[~out_of_season(data['timestamp_local']) & (data['substation'] == 'C')]
    interest = np.where((data['challenge_flag'] == 1) & (data['average_outside_temperature'] < -29))[0]
    data = data.iloc[interest[2]-48:]

    T_in_sequence = np.array(data['average_inside_temperature'])
    T_out_sequence = np.array(data['average_outside_temperature'])  # Sinusoidal outdoor temp
    Q_solar_sequence = np.array(data['average_solar_radiance']) / 1000  # Solar during day (kW/m²)
    T_setpoint_schedule = np.array(data['average_temperature_setpoint'])
    price_schedule = np.array(data['energy_pricing_rate'])
    T_in_true = T_in_sequence[0]
    
    Q_solar_range = np.min(Q_solar_sequence), np.max(Q_solar_sequence)
    T_out_range = np.max(T_out_sequence) - np.min(T_out_sequence)

    #T_out_sequence = np.ones_like(T_out_sequence) * -20
    #Q_solar_sequence = np.zeros_like(T_out_sequence)
    T_setpoint_schedule = np.ones_like(T_setpoint_schedule) * 19.0
    #price_schedule = np.ones_like(T_out_sequence) * 0.05
    #price_schedule[24:48] = 0.50  # Peak pricing in middle of day
    #T_in_true = 20.0

    # Load your learned 2R2C parameters
    # (use values from your optimization)
    params_2r2c = [
        8*2/3,  # R_out (°C/kW)
        8*1/3,  # R_in
        3*3/4, # C_wall (kWh/°C)
        3*1/4, # C_in
        2.0,   # g_wall
        1.0,  # g_direct
        1.0   # eta
    ]
    
    filter = kalman_2r2c(params_2r2c)
    init_noise = JaxNoise(42)
    n_steps = 24 * 4 # Simulate for 16 days

    base_price_schedule = np.ones_like(price_schedule) * price_schedule[0]
    T_history, T_est_history, P_heat_history, loss_history, real_loss_dt = \
        run_simulation(filter, init_noise, T_out_sequence, Q_solar_sequence, base_price_schedule, T_setpoint_schedule, T_in_true, n_steps)

    P_heat_history_base = P_heat_history[:, 0]  # Extract heating power applied
    
    P_heat_history_smooth = jnp.zeros((n_steps))
    for shift in [-2, -1, +1, +2, 0]:
        print(f"\n--- Simulation with price schedule shift {shift} ---")
        cust_price_schedule = np.roll(price_schedule, shift)
        #init_noise = JaxNoise(42)

        T_history, T_est_history, P_heat_history, loss_history, real_loss_dt = \
            run_simulation(filter, init_noise, T_out_sequence, Q_solar_sequence, cust_price_schedule, T_setpoint_schedule, T_in_true, n_steps)
    
        P_heat_history_smooth += P_heat_history[:, 0]  # Extract heating power applied
    
    P_heat_history_smooth /= 5.0  # Average over shifts

    time = np.arange(len(T_est_history))
    horizon = P_heat_history.shape[1]
    
    real_loss = []
    for i in range(len(loss_history)):
        real_loss.append(jnp.mean(real_loss_dt[i:i+horizon]))
    real_loss = jnp.array(real_loss)

    # Plot results
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    # Temperature tracking
    axes[0].plot(time, T_history[:, 0], label='T_in (measured)', linewidth=2)
    #axes[0].plot(time, dT_in_history, label='dT_in (measured)', linewidth=2)
    axes[0].plot(time, T_history[:, 1], label='T_wall (true, hidden)', linestyle='--', linewidth=2)
    axes[0].plot(time, T_est_history[:, 1], label='T_wall (estimated)', linestyle=':', linewidth=2)
    axes[0].plot(time, T_out_sequence[:len(time)], label='T_Out (measured)', linestyle='--', linewidth=2)
    axes[0].plot(time, T_setpoint_schedule[:len(time)],
                 label=f'Setpoint (avg {jnp.mean(T_setpoint_schedule):.1f} °C)', color='red', linestyle='--', alpha=0.7)
    axes[0].set_ylabel('Temperature (°C)')
    axes[0].set_title('MPC with State Estimation (2R2C Model)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Control actions
    axes[1].plot(time, Q_solar_sequence[:len(time)], label=f'Solar Irradiance ({Q_solar_range[0]:.1f}, {Q_solar_range[1]:.1f})', linewidth=2)
    axes[1].plot(time[:-1], P_heat_history[:len(time), 0], label='Heating Power (single)', linewidth=2)
    axes[1].plot(time[:-1], P_heat_history_smooth[:len(time)], label='Heating Power (aggregate)', linestyle='--', linewidth=2)
    axes[1].plot(time[:-1], P_heat_history_base[:len(time)], label='Heating Power (base price)', linestyle='--', linewidth=2)
    twin = axes[1].twinx()
    twin.plot(time, price_schedule[:len(time)], label='Price peak = ×10', alpha=0.5, linestyle='--', linewidth=2, color='green')
    twin.set_ylabel('Rate Flex D ($/kWh)')
    twin.set_ylim(0, 1.0)
    twin.legend(loc='upper right')
    axes[1].set_ylabel('Power (kW)')
    axes[1].set_title('Control Actions and Disturbances')
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    # Estimation error
    error = np.array(T_history[:, 1]) - np.array(T_est_history[:, 1])
    axes[2].plot(error, label='T_wall estimation error')
    axes[2].axhline(0, color='black', linestyle='--', alpha=0.3)
    axes[2].set_xlabel('Time (hours)')
    axes[2].set_ylabel('Error (°C)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Confort loss
    axes[3].plot(loss_history, label='Expected Loss', linestyle='--', linewidth=2)
    axes[3].plot(real_loss, label='Realized Loss', linewidth=2)
    axes[3].set_xlabel('Time (hours)')
    axes[3].set_ylabel('Loss (utilons)')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\nSimulation complete!")
    print(f"Mean estimation error: {np.mean(np.abs(error)):.2f}°C")
    print(f"Total energy used: {np.sum(P_heat_history):.1f} kWh")


# Run the simulation
if __name__ == "__main__":
    run_mpc_simulation()