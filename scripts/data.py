"""
Data Loading and Preprocessing for Building Thermal Energy Analysis

This module provides utilities for loading and preprocessing Hydro-Québec Critical Peak
Pricing (CPP) data, along with thermal model priors and helper functions for time-series
analysis.

Key functionality:
- Load and clean Hydro-Québec demand data with CPP events
- Load historical Quebec electricity demand and population data
- Define thermal model priors (1R1C and 2R2C RC circuits)
- Provide utility functions for model training (MSE, integrators)
- Handle timezone localization and data quality issues

Data Sources:
- consommation-clients-evenements-pointe.csv: Main CPP dataset (3 substations)
- historique-demande-electricite-quebec.csv: Provincial electricity demand
- historique-population-quebec.csv: Historical population for per-capita normalization
"""

import pandas as pd
import numpy as np
import jax.numpy as jnp
import jax
import os

# ============================================================================
# THERMAL MODEL PRIORS - Based on prior exploration and physical reasoning
# ============================================================================

# Typical (RC, R) parameter combinations from prior exploration
# These represent reasonable starting points for 1R1C model parameters
def combs():
    """
    Generate typical (RC time constant, R values) combinations for exploration.

    Yields:
        tuple: (RC hours, list of R values in °C/kW)

    Notes:
        - First set (~RC=30h) from less reliable samples
        - Second set (~RC=24h) represents median behavior
    """
    yield 30, [4, 5, 6]  # ~from not so reliable samples
    yield 24, [6.5, 8, 10]

# 1R1C thermal model prior parameters
# These values represent physically reasonable building thermal properties
R_fixed = 8.0  # Thermal resistance [°C/kW], in range (4, 10)
               # Higher R means better insulation
C_fixed = 3.0  # Heat capacity [kWh/°C], in range (2, 7)
               # Higher C means building retains heat longer
RC_prior = R_fixed * C_fixed  # Time constant [hours], ~24.0 hours median
                               # RC determines how fast building responds to changes

# 1R1C state-space model coefficients (prior/starting values)
# Dynamics: dT_in/dt = coeffs · [T_in, T_out, Q_solar, P_heat, R_err]
prior_model = np.array([
    -1/RC_prior,    # Coefficient for T_in: heat loss rate
    1/RC_prior,     # Coefficient for T_out: outdoor influence
    0.0,            # Coefficient for Q_solar: solar gains (not modeled in 1R1C)
    1/C_fixed,      # Coefficient for P_heat: heating power effect
    0.0             # Coefficient for R_err: resistance error (not used)
])

# 2R2C thermal model prior parameters
# Split resistance and capacitance between indoor air and building envelope
R_in,  C_air  = R_fixed * 1/3, C_fixed * 1/4  # Indoor air: fast response
R_out, C_wall = R_fixed * 2/3, C_fixed * 3/4  # Building mass: slow response
RC_in  = R_in  * C_air   # Fast time constant ~2h (indoor air)
RC_out = R_out * C_wall  # Slow time constant ~12h (thermal mass)

# 2R2C state-space model coefficients (prior/starting values)
# State: [T_air, T_wall]
# Inputs: [T_out, Q_solar, P_heat]
# Dynamics represented as: d[T_air, T_wall]/dt = prior_model2 @ [T_out, Q_solar, P_heat, T_air, T_wall]
prior_model2 = np.array([
    # T_air dynamics: influenced by T_wall (via R_in), T_out (indirect), and P_heat
    [-1/RC_in,           1/(R_in * C_wall)],  # [T_air coeff, T_wall coupling]
    # T_wall dynamics: influenced by T_air (via R_in) and T_out (via R_out)
    [1/RC_in,            -(1/R_in + 1/R_out)/C_wall],  # [T_air coupling, T_wall coeff]
    # T_out influence on each state
    [0.0,                1/RC_out],  # [no direct effect on T_air, direct on T_wall]
    # Q_solar influence (not modeled in this version)
    [0.0,                0.0],
    # P_heat influence (direct on indoor air only)
    [1/C_air,            0.0]
]).T

# ============================================================================
# HYDRO-QUÉBEC PRICING AND TIME PERIODS
# ============================================================================

# Real Hydro-Québec Flex D energy pricing rates ($/kWh)
rate_flexD = 4.774/100        # Regular rate
rate_flexD_high = 8.699/100   # High demand rate (not used in current implementation)
rate_flexD_peak = 45.088/100  # Critical Peak Pricing (CPP) event rate - ~10x higher!

def daystamp(year, month):
    """
    Create UTC timestamp for first day of given month/year.

    Args:
        year: Year (e.g., 2023)
        month: Month (1-12)

    Returns:
        pd.Timestamp: UTC timestamp for first day of month
    """
    return pd.to_datetime(f'{year}-{month:02d}-01', utc=True)

def winter(year):
    """
    Get winter season date range for Quebec (Dec-Apr).

    Winter is defined as December of previous year through April of given year,
    which covers the heating season for buildings.

    Args:
        year: Year for which to get winter season

    Returns:
        tuple: (start_date, end_date) covering Dec (year-1) to Apr (year)
    """
    return daystamp(year-1, 12), daystamp(year, 4)

# Dataset structure
subsections = ['A', 'B', 'C']  # Three substations in dataset
dataset_years = [2022, 2023, 2024]  # Years with CPP events
all_episodes = [(s, y) for s in subsections for y in dataset_years]  # All combinations

def select(df, *episode):
    """
    Select data for specific substation and winter season.

    Args:
        df: DataFrame with 'substation' and 'timestamp_local' columns
        *episode: Unpacked (subsection, year) tuple

    Returns:
        pd.DataFrame: Filtered DataFrame for requested episode
    """
    subsection, year = episode
    start, end = winter(year)
    mask = (df['substation'] == subsection) \
         & (start <= df['timestamp_local']) \
         & (df['timestamp_local'] < end)
    return df[mask]

def winters(years=dataset_years):
    """
    Get list of winter date ranges for multiple years.

    Args:
        years: List of years (default: dataset_years)

    Returns:
        list: List of (start_date, end_date) tuples
    """
    return [winter(year) for year in years]

def out_of_season(time, years=dataset_years):
    """
    Identify timestamps outside winter heating seasons.

    Useful for filtering data to focus on winter months when heating is active.

    Args:
        time: Array-like of timestamps
        years: Years to consider as "in season"

    Returns:
        np.ndarray: Boolean mask, True for out-of-season timestamps
    """
    in_season = np.zeros(len(time), dtype=bool)
    for winter in winters(years):
        in_winter = (winter[0] <= time) & (time <= winter[1])
        in_season |= in_winter
    return ~in_season

# ============================================================================
# UTILITY FUNCTIONS FOR MODEL TRAINING AND SIMULATION
# ============================================================================

def mse(predict, target):
    """
    Calculate mean squared error between predictions and targets.

    Args:
        predict: JAX array of predictions
        target: JAX array of target values

    Returns:
        float: Mean squared error (averaged over axis 0)
    """
    return jnp.mean((predict - target) ** 2, axis=0)

def integrator(dX_fn, dt=1.0):
    """
    Create a JIT-compiled integrator for differential equations using Euler method.

    This is a higher-order function that wraps a differential equation dX/dt = f(params, X, inputs)
    and returns a function that integrates it over a time series using jax.lax.scan.

    Args:
        dX_fn: Function with signature (params, X_t, *inputs_t) -> dX_t
               Computes derivative of state given parameters, current state, and inputs
        dt: Time step for Euler integration (default: 1.0 hour)

    Returns:
        integrate: JIT-compiled function with signature (params, X_0, *inputs) -> (X, dX)
                   where X is trajectory of states and dX is trajectory of derivatives

    Example:
        >>> def dX_dt(params, X, T_out, P_heat):
        >>>     return params[0] * X + params[1] * T_out + params[2] * P_heat
        >>> integrate = integrator(dX_dt, dt=1.0)
        >>> X_trajectory, dX_trajectory = integrate(params, X_0, T_out_series, P_heat_series)
    """
    @jax.jit
    def integrate(params, X_0, *inputs):
        """
        Integrate differential equation over time series.

        Args:
            params: Model parameters
            X_0: Initial state
            *inputs: Time series inputs (each should have shape [T, ...])

        Returns:
            tuple: (X, dX) where X is state trajectory and dX is derivative trajectory
        """
        @jax.jit
        def step(X_t, inputs_t):
            """Single Euler integration step."""
            dX_t = dX_fn(params, X_t, *inputs_t)  # Compute derivative
            X_t1 = X_t + dt * dX_t  # Euler update: X(t+1) = X(t) + dt * dX/dt
            return X_t1, (X_t, dX_t)  # Return (new state, (state, derivative) for output)

        # Use JAX's scan to efficiently loop over time series
        # scan is much faster than Python for loop and enables gradient flow
        X_T, (X, dX) = jax.lax.scan(step, X_0, inputs)
        return (X, dX)

    return integrate

# ============================================================================
# DATA LOADING AND PREPROCESSING FUNCTIONS
# ============================================================================

def localize(dt):
    """
    Convert UTC timestamps to Quebec local time (UTC-5).

    Quebec does not observe DST during winter months when CPP events occur,
    so a fixed -5 hour offset is used.

    Args:
        dt: Timestamp or series of timestamps in UTC

    Returns:
        pd.Timestamp or pd.Series: Localized timestamps
    """
    return pd.to_datetime(dt, utc=True) - pd.Timedelta(hours=5)

def load_population(file_path='../data/historique-population-quebec.csv'):
    """
    Load historical Quebec population data and compute growth rates.

    This data is used to normalize electricity demand on a per-capita basis,
    accounting for population changes over the historical period.

    Args:
        file_path: Path to population CSV file

    Returns:
        pd.DataFrame: Population data with columns:
            - date: Localized timestamp
            - population: Total population
            - growth: Absolute population change
            - growth (%/year): Annualized percentage growth rate
            - factor: Normalization factor (population / mean population)
    """
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.rstrip()  # Clean column names
    df['date'] = localize(df['date'])
    df.sort_values(by=['date'], inplace=True, ignore_index=True)

    # Compute population growth metrics
    df['growth'] = df['population'].diff()  # Absolute change
    growth = (1 + df['growth'] / df['population']) ** 2  # Compound for annualization
    df['growth (%/year)'] = 100.0 * (growth - 1)

    # Normalization factor for demand data
    df['factor'] = df['population'] / np.mean(df['population'])

    return df

def interpolate(population, date):
    """
    Linearly interpolate population for a given date.

    Used to estimate population at hourly timestamps from annual data points.

    Args:
        population: DataFrame from load_population() with 'date' and 'population' columns
        date: Target date for interpolation

    Returns:
        float: Interpolated population estimate

    Note:
        Uses the two closest data points (before and after) the target date
    """
    search = population[population['date'] <= date]
    before = search.iloc[0]  # Most recent data point before target
    after = search.iloc[1]   # Next data point after target

    # Linear interpolation weight
    delta = (date - before['date']) / (after['date'] - before['date'])

    return (1 - delta) * before['population'] + delta * after['population']

def fix_baseline(df):
    """
    Clean and preprocess Quebec electricity demand baseline data.

    This function fixes several data quality issues in the raw historical demand data:
    1. Cleans column names
    2. Localizes timestamps to Quebec time
    3. Fixes duplicate/mislabeled Jan 1st 2023 timestamp
    4. Corrects daylight saving time discontinuities
    5. Computes per-capita demand using interpolated population

    Args:
        df: Raw DataFrame loaded from historique-demande-electricite-quebec.csv

    Side Effects:
        Modifies df in place, adding columns:
        - population (estimate): Interpolated hourly population
        - average_demand (Watt): Per-capita demand in Watts
    """
    df.columns = df.columns.str.rstrip()
    df['date'] = localize(df['date'])
    df.sort_values(by=['date'], inplace=True, ignore_index=True)

    # Fix data error: Jan 1st 2023 appears twice, one is actually Jan 1st 2022
    error = df['date'] == pd.to_datetime('2023-01-01 00:00:00-00:00')
    target = df.index == 35063  # Specific row that should be 2022
    assert error.sum() == 2, "Expected 2 Jan 1st 2023 entries"
    assert (error & target).sum() == 1, "Expected row 35063 to be one of them"
    # Shift the mislabeled entry back by 1 year
    df.loc[error & target, 'date'] -= pd.Timedelta(weeks=52) + pd.Timedelta(days=1)
    df.sort_values(by=['date'], inplace=True, ignore_index=True)

    # Fix daylight saving time discontinuities (2-hour gaps become 1-hour gaps)
    dt = df['date'].diff()
    skips = dt == pd.Timedelta(hours=2)  # DST transitions create 2-hour gaps
    df.loc[skips, 'date'] -= pd.Timedelta(hours=1)  # Shift back by 1 hour
    df.sort_values(by=['date'], inplace=True, ignore_index=True)

    # Verify data is now hourly (except for 1 expected discontinuity)
    assert (df['date'].diff() != pd.Timedelta(hours=1)).sum() == 1
    # Now add more specific time columns
    df['date_day'] = df['date'].dt.date
    df['date_hour'] = df['date'].dt.hour
    # Calculate per-capita demand using hourly population interpolation
    population = load_population()
    df['population (estimate)'] = df.apply(
        lambda row: interpolate(population, row['date']), axis=1
    )
    # Convert MW to Watts and divide by population
    df['average_demand (Watt)'] = df['demand (MW)'] * 1000000 / df['population (estimate)']


def load_baseline(file_path='../data/historique-demande-electricite-quebec.csv'):
    """
    Load historical Quebec electricity demand data with caching.

    The first time this is called, it loads the raw data, applies fixes via fix_baseline(),
    and caches the result as *-fixed.csv. Subsequent calls load the cached version.

    Args:
        file_path: Path to raw historical demand CSV

    Returns:
        pd.DataFrame: Cleaned baseline data with columns:
            - date: Localized timestamp
            - demand (MW): Total Quebec electricity demand
            - population (estimate): Interpolated population
            - average_demand (Watt): Per-capita demand
    """
    # Check if cached fixed version exists
    fixed_path = file_path.replace('.csv', '-fixed.csv')
    if not os.path.exists(fixed_path):
        # Load raw data and apply fixes
        df = pd.read_csv(file_path)
        fix_baseline(df)
        # Cache the cleaned version
        df.to_csv(fixed_path, index=False)

    # Load from cache
    return pd.read_csv(fixed_path, parse_dates=['date'])

def fill_gaps(df):
    """
    Generate corrected rows for gaps in the time series data.

    Identifies timestamps where the gap from the previous sample is >1 hour,
    indicating missing or misaligned data. For each gap, yields a corrected row
    with interpolated energy consumption and adjusted timestamp.

    Args:
        df: DataFrame with 'substation', 'timestamp_local', and 'total_energy_consumed'

    Yields:
        pd.Series: Corrected rows to be added back to the DataFrame

    Note:
        The corrected rows should be concatenated with the original DataFrame
        and re-sorted to fill the gaps properly.
    """
    # Calculate time differences between consecutive samples per substation
    df['sample_duration'] = df.groupby('substation')['timestamp_local'].diff()

    # Find gaps larger than 1 hour
    gaps = np.where(df['sample_duration'] > pd.Timedelta(hours=1))[0]

    for index in gaps:
        # Interpolate energy consumption from neighboring samples
        before = df.iloc[index - 1]['total_energy_consumed']
        after = df.iloc[index + 1]['total_energy_consumed']
        mean = (before + after) / 2  # The current sample is suspect, use average

        # Create corrected row with interpolated value and shifted timestamp
        row = df.iloc[index].copy()
        row['total_energy_consumed'] = mean
        row['timestamp_local'] -= pd.Timedelta(hours=1)  # Shift back to fill gap

        yield row

def load_data(file_path='../data/consommation-clients-evenements-pointe.csv'):
    """
    Load and preprocess Hydro-Québec Critical Peak Pricing dataset.

    This is the main data loading function for the CPP dataset, which contains:
    - Hourly energy consumption from 3 substations (A, B, C)
    - Indoor and outdoor temperature measurements
    - Critical peak pricing event flags (challenge_flag)
    - Connected client counts and smart thermostat counts

    Processing steps:
    1. Load raw CSV and localize timestamps
    2. Fill gaps in time series data
    3. Compute per-client consumption metrics
    4. Add pricing rate information
    5. Calculate time relative to CPP events
    6. Remove outliers

    Args:
        file_path: Path to CPP dataset CSV (default: '../data/consommation-clients-evenements-pointe.csv')

    Returns:
        pd.DataFrame: Processed dataset with added columns:
            - sample_duration: Time since previous sample
            - average_energy_consumed: Per-client energy (kWh)
            - inside_temp_change: Change in indoor temperature (°C)
            - energy_pricing_rate: Electricity rate ($/kWh) based on CPP flag
            - time_since_challenge: Time since most recent CPP event
            - time_until_challenge: Time until next CPP event

    Side Effects:
        Saves sorted data to '../data/data-sorted.csv'
        Prints challenge period counts before/after outlier removal
    """
    # Load raw data
    df = pd.read_csv(file_path, index_col='Column 1')
    df.columns = df.columns.str.rstrip()  # Clean column names
    df['timestamp_local'] = localize(df['timestamp_local'])  # UTC -> Quebec time
    df.sort_values(by=['substation', 'timestamp_local'], inplace=True)

    # Save sorted version (useful for debugging)
    df.to_csv('../data/data-sorted.csv', index=True)

    # Fill gaps in time series (missing/misaligned timestamps)
    filler = pd.DataFrame([row for row in fill_gaps(df)], columns=df.columns)
    df = pd.concat([df, filler], ignore_index=True)

    # Compute per-client energy consumption metrics
    df.sort_values(by=['substation', 'timestamp_local'], inplace=True, ignore_index=True)
    df['sample_duration'] = df.groupby('substation')['timestamp_local'].diff()
    df['average_energy_consumed'] = df['total_energy_consumed'] / df['connected_clients']
    df['inside_temp_change'] = df.groupby('substation')['average_inside_temperature'].diff()

    # Add electricity pricing rate based on CPP events
    # During challenge_flag=1 (CPP event), rate is ~10x higher
    df['energy_pricing_rate'] = (
        df['challenge_flag'] * rate_flexD_peak +
        (1 - df['challenge_flag']) * rate_flexD
    )

    # Fill NaN values from diff() operations (one per substation at start)
    df.fillna({'sample_duration': pd.Timedelta(hours=1)}, inplace=True)

    # Calculate time relative to CPP events (useful for demand response analysis)
    df.sort_values(by=['timestamp_local'], inplace=True)
    peaks = df['timestamp_local'].where(df['challenge_flag'] == 1)  # CPP event times
    # Forward fill gives time of most recent CPP event
    df['time_since_challenge'] = peaks.ffill() - df['timestamp_local']
    # Backward fill gives time of next CPP event
    df['time_until_challenge'] = peaks.bfill() - df['timestamp_local']

    # Remove outliers
    df.sort_values(by=['substation', 'timestamp_local'], inplace=True, ignore_index=True)
    print(f'Challenge periods: {df["challenge_flag"].sum()}')

    # Identify outliers using heuristic thresholds
    tstats_ratio = df['connected_smart_tstats'] / df['connected_clients']
    outliers = (
        (df['average_energy_consumed'] > 20) |  # Unrealistically high consumption
        (tstats_ratio > 8)  # Data error (more thermostats than clients)
        # | out_of_season(df['timestamp_local'])  # Could filter non-winter data
    )

    # Remove outliers and reset index
    df.drop(index=np.where(outliers)[0], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f'Challenge periods w/out outliers: {df["challenge_flag"].sum()}')

    return df

# ============================================================================
# ELECTRICITY DEMAND SECTOR SHARES (for context/analysis)
# ============================================================================

# Quebec electricity consumption by sector (TWh in 2023)
# residential: 25% of total in summer, 40% in winter (heating season)
shares_2023 = {'industrial': 84.2, 'residential': 68.1, 'commercial': 48}
# Convert to percentages
shares_percent = {k: 100 * v / sum(shares_2023.values()) for k, v in shares_2023.items()}

def interpolate_residential_share(date: pd.Timestamp):
    """
    Estimate residential sector's share of total electricity demand for a given date.

    Residential demand varies seasonally due to electric heating in winter and
    reduced cooling needs in summer (compared to commercial/industrial).

    Args:
        date: Date for which to estimate residential share

    Returns:
        float: Estimated residential share of total demand (0-1 scale)
            - 0.40 (40%) in winter months (Dec, Jan, Feb)
            - 0.25 (25%) in summer months (Jun, Jul, Aug)
            - 0.325 (32.5%) in shoulder seasons or outside data range
    """
    date = date.date()

    # Outside data range, use average
    if date < pd.Timestamp('2022-06-01').date() or date >= pd.Timestamp('2023-06-01').date():
        return 0.325  # average

    # Seasonal variations
    if date.month in [12, 1, 2]:  # Winter: higher residential share (heating)
        return 0.40
    elif date.month in [6, 7, 8]:  # Summer: lower residential share
        return 0.25
    else:  # Shoulder seasons (spring/fall)
        return 0.325
