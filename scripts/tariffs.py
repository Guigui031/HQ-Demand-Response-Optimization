"""
Hydro-Québec Electricity Tariffs Implementation

This module implements the actual Hydro-Québec residential tariffs:
- Tarif D: Standard domestic rate with two-tier pricing
- Tarif Flex D: Critical peak pricing for demand response

Tariff structure from: Grille des tarifs d'électricité (1er avril 2025)
Reference: https://www.hydroquebec.com/residential/customer-space/rates/rate-d.html

Data format (from load_data() in data.py):
- timestamp_local: Localized timestamp (EST)
- total_energy_consumed: Total kWh consumed by all clients
- connected_clients: Number of connected clients
- challenge_flag: 1 during critical peak events, 0 otherwise
- average_inside_temperature: Average indoor temperature (°C)
- average_outside_temperature: Average outdoor temperature (°C)
- Other weather features: solar_radiance, humidity, wind, etc.
"""

import jax.numpy as jnp
import pandas as pd
from typing import Optional


class TarifD:
    """Tarif D - Standard Domestic Rate (effective April 1, 2025).

    Rate structure:
    - Access fee: $0.46154 per day
    - First tier: $0.06905/kWh for first 40 kWh per day
    - Second tier: $0.10652/kWh for remainder

    This is the baseline domestic tariff without demand response incentives.
    """

    def __init__(self, year=2025):
        """Initialize Tarif D with April 2025 rates.

        Args:
            year: Year for tariff rates (only 2025 supported currently)
        """
        if year != 2025:
            raise ValueError("Only 2025 tariff rates are implemented")

        # Tarif D rates (effective April 1, 2025)
        self.access_fee_per_day = 0.46154  # $/day
        self.tier1_rate = 0.06905  # $/kWh (first 40 kWh/day)
        self.tier2_rate = 0.10652  # $/kWh (remainder)
        self.tier1_threshold = 40.0  # kWh/day

    def calculate_cost(self, energy_kwh, dt_hours=1.0):
        """Calculate electricity cost for given energy consumption.

        Args:
            energy_kwh: Energy consumed (kWh)
            dt_hours: Time period duration (hours)

        Returns:
            cost: Total cost in dollars ($)
        """
        # Convert time period to days
        dt_days = dt_hours / 24.0

        # Access fee (prorated for time period)
        access_cost = self.access_fee_per_day * dt_days

        # Energy cost with two-tier pricing
        tier1_threshold_period = self.tier1_threshold * dt_days

        # First tier energy
        tier1_energy = jnp.minimum(energy_kwh, tier1_threshold_period)
        tier1_cost = tier1_energy * self.tier1_rate

        # Second tier energy (if any)
        tier2_energy = jnp.maximum(0.0, energy_kwh - tier1_threshold_period)
        tier2_cost = tier2_energy * self.tier2_rate

        return access_cost + tier1_cost + tier2_cost

    def get_marginal_rate(self, energy_kwh, dt_hours=1.0):
        """Get marginal electricity rate at given consumption level.

        Args:
            energy_kwh: Current energy consumption (kWh)
            dt_hours: Time period duration (hours)

        Returns:
            rate: Marginal rate ($/kWh)
        """
        dt_days = dt_hours / 24.0
        tier1_threshold_period = self.tier1_threshold * dt_days

        # Return tier1 or tier2 rate depending on consumption
        return jnp.where(
            energy_kwh < tier1_threshold_period,
            self.tier1_rate,
            self.tier2_rate
        )

    def __repr__(self):
        return f"TarifD(access=${self.access_fee_per_day:.5f}/day, tier1=${self.tier1_rate:.5f}/kWh, tier2=${self.tier2_rate:.5f}/kWh)"


class TarifFlexD:
    """Tarif Flex D - Critical Peak Pricing for Demand Response (effective April 1, 2025).

    Winter period (December 1 - March 31):
    - Access fee: $0.46154 per day
    - Outside peak events:
      * First 40 kWh/day: $0.04774/kWh (30.9% discount vs Tarif D)
      * Remainder: $0.08699/kWh (18.3% discount vs Tarif D)
    - During peak events: $0.45088/kWh (323% premium)

    Summer period (April 1 - November 30):
    - Same as Tarif D (no peak events in summer)

    Peak events:
    - Called by Hydro-Québec (indicated by challenge_flag=1 in data)
    - Typically 4 hours duration
    - ~15-20 events per winter season
    - Provides strong price signal for load shifting
    """

    def __init__(self, year=2025):
        """Initialize Tarif Flex D with April 2025 rates.

        Args:
            year: Year for tariff rates (only 2025 supported currently)
        """
        if year != 2025:
            raise ValueError("Only 2025 tariff rates are implemented")

        # Common access fee
        self.access_fee_per_day = 0.46154  # $/day

        # Winter rates (December 1 - March 31)
        self.winter_tier1_rate = 0.04774  # $/kWh (first 40 kWh/day, outside events)
        self.winter_tier2_rate = 0.08699  # $/kWh (remainder, outside events)
        self.winter_peak_rate = 0.45088   # $/kWh (during peak events)
        self.tier1_threshold = 40.0       # kWh/day

        # Summer rates (April 1 - November 30) - same as Tarif D
        self.summer_tier1_rate = 0.06905  # $/kWh
        self.summer_tier2_rate = 0.10652  # $/kWh

        # Winter months (12, 1, 2, 3)
        self.winter_months = [12, 1, 2, 3]

    def is_winter(self, timestamp: pd.Timestamp) -> bool:
        """Check if timestamp is in winter period.

        Args:
            timestamp: pandas Timestamp

        Returns:
            is_winter: True if in winter period (Dec 1 - Mar 31)
        """
        return timestamp.month in self.winter_months

    def calculate_cost(
        self,
        energy_kwh: float,
        is_peak_event: bool = False,
        is_winter: bool = True,
        dt_hours: float = 1.0
    ) -> float:
        """Calculate electricity cost for given energy consumption.

        Args:
            energy_kwh: Energy consumed (kWh)
            is_peak_event: True if during critical peak event
            is_winter: True if in winter period
            dt_hours: Time period duration (hours)

        Returns:
            cost: Total cost in dollars ($)
        """
        # Convert time period to days
        dt_days = dt_hours / 24.0

        # Access fee (prorated for time period)
        access_cost = self.access_fee_per_day * dt_days

        # Energy cost depends on season and peak event status
        if is_winter:
            if is_peak_event:
                # During peak event: flat high rate
                energy_cost = energy_kwh * self.winter_peak_rate
            else:
                # Outside peak event: two-tier pricing
                tier1_threshold_period = self.tier1_threshold * dt_days
                tier1_energy = jnp.minimum(energy_kwh, tier1_threshold_period)
                tier2_energy = jnp.maximum(0.0, energy_kwh - tier1_threshold_period)

                energy_cost = (tier1_energy * self.winter_tier1_rate +
                             tier2_energy * self.winter_tier2_rate)
        else:
            # Summer: same as Tarif D
            tier1_threshold_period = self.tier1_threshold * dt_days
            tier1_energy = jnp.minimum(energy_kwh, tier1_threshold_period)
            tier2_energy = jnp.maximum(0.0, energy_kwh - tier1_threshold_period)

            energy_cost = (tier1_energy * self.summer_tier1_rate +
                         tier2_energy * self.summer_tier2_rate)

        return access_cost + energy_cost

    def get_marginal_rate(
        self,
        energy_kwh: float,
        is_peak_event: bool = False,
        is_winter: bool = True,
        dt_hours: float = 1.0
    ) -> float:
        """Get marginal electricity rate at given consumption level.

        Args:
            energy_kwh: Current energy consumption (kWh)
            is_peak_event: True if during critical peak event
            is_winter: True if in winter period
            dt_hours: Time period duration (hours)

        Returns:
            rate: Marginal rate ($/kWh)
        """
        dt_days = dt_hours / 24.0
        tier1_threshold_period = self.tier1_threshold * dt_days

        if is_winter:
            if is_peak_event:
                return self.winter_peak_rate
            else:
                return jnp.where(
                    energy_kwh < tier1_threshold_period,
                    self.winter_tier1_rate,
                    self.winter_tier2_rate
                )
        else:
            return jnp.where(
                energy_kwh < tier1_threshold_period,
                self.summer_tier1_rate,
                self.summer_tier2_rate
            )

    def calculate_cost_from_dataframe(self, df: pd.DataFrame, energy_column='total_energy_consumed') -> pd.Series:
        """Calculate costs for entire dataframe with actual peak events.

        Args:
            df: DataFrame from load_data() with columns:
                - timestamp_local: Timestamp
                - challenge_flag: 1 during peak events, 0 otherwise
                - {energy_column}: Energy consumption (kWh)
            energy_column: Name of energy consumption column

        Returns:
            costs: Series of electricity costs ($) for each row
        """
        costs = []
        for _, row in df.iterrows():
            is_winter = self.is_winter(row['timestamp_local'])
            is_peak = bool(row['challenge_flag'])
            energy = row[energy_column]

            cost = self.calculate_cost(
                energy_kwh=energy,
                is_peak_event=is_peak,
                is_winter=is_winter,
                dt_hours=1.0  # Assuming hourly data
            )
            costs.append(cost)

        return pd.Series(costs, index=df.index)

    def get_savings_vs_tarif_d(self, df: pd.DataFrame, energy_column='total_energy_consumed') -> dict:
        """Calculate savings of Tarif Flex D vs standard Tarif D.

        Args:
            df: DataFrame from load_data()
            energy_column: Name of energy consumption column

        Returns:
            dict with:
                - tarif_d_cost: Total cost under Tarif D
                - tarif_flex_d_cost: Total cost under Tarif Flex D
                - savings: Absolute savings
                - savings_pct: Percentage savings
        """
        tarif_d = TarifD()

        # Calculate costs under each tariff
        flex_costs = self.calculate_cost_from_dataframe(df, energy_column)

        d_costs = []
        for _, row in df.iterrows():
            energy = row[energy_column]
            cost = tarif_d.calculate_cost(energy, dt_hours=1.0)
            d_costs.append(cost)
        d_costs = pd.Series(d_costs, index=df.index)

        total_flex = flex_costs.sum()
        total_d = d_costs.sum()
        savings = total_d - total_flex
        savings_pct = 100 * savings / total_d if total_d > 0 else 0.0

        return {
            'tarif_d_cost': float(total_d),
            'tarif_flex_d_cost': float(total_flex),
            'savings': float(savings),
            'savings_pct': float(savings_pct)
        }

    def __repr__(self):
        return (f"TarifFlexD(winter_normal=${self.winter_tier2_rate:.5f}/kWh, "
                f"winter_peak=${self.winter_peak_rate:.5f}/kWh, "
                f"peak_multiplier={self.winter_peak_rate/self.winter_tier2_rate:.1f}x)")


class TarifAdaptiveFlexD(TarifFlexD):
    """Tarif Flex D variant with temperature-sensitive peak pricing."""

    def __init__(
        self,
        year: int = 2025,
        temp_cold_ref: float = -30.0,
        temp_warm_ref: float = -5.0,
        peak_rate_min: float = 0.25,
        peak_rate_max: float = 0.60,
    ):
        super().__init__(year=year)
        self.temp_cold_ref = temp_cold_ref
        self.temp_warm_ref = temp_warm_ref
        self.peak_rate_min = peak_rate_min
        self.peak_rate_max = peak_rate_max

    def peak_rate_for_temp(self, outdoor_temp_c: float) -> float:
        """Compute bounded peak rate based on outdoor temperature."""
        alpha = (self.temp_warm_ref - outdoor_temp_c) / (
            self.temp_warm_ref - self.temp_cold_ref
        )
        alpha = jnp.clip(alpha, 0.0, 1.0)
        return self.peak_rate_min + alpha * (self.peak_rate_max - self.peak_rate_min)

    def calculate_cost(
        self,
        energy_kwh: float,
        is_peak_event: bool = False,
        is_winter: bool = True,
        outdoor_temp_c: Optional[float] = None,
        dt_hours: float = 1.0,
    ) -> float:
        """Use adaptive peak price during peak events."""
        if is_peak_event and outdoor_temp_c is None:
            raise ValueError("outdoor_temp_c is required for adaptive peak pricing")

        if is_peak_event:
            dynamic_peak_rate = self.peak_rate_for_temp(outdoor_temp_c)
            # Temporarily override for this calculation
            original_peak = self.winter_peak_rate
            self.winter_peak_rate = float(dynamic_peak_rate)
            cost = super().calculate_cost(
                energy_kwh=energy_kwh,
                is_peak_event=True,
                is_winter=is_winter,
                dt_hours=dt_hours,
            )
            self.winter_peak_rate = original_peak
            return cost

        return super().calculate_cost(
            energy_kwh=energy_kwh,
            is_peak_event=is_peak_event,
            is_winter=is_winter,
            dt_hours=dt_hours,
        )

    def calculate_cost_from_dataframe(
        self,
        df: pd.DataFrame,
        energy_column: str = "total_energy_consumed",
        temp_column: str = "average_outside_temperature",
    ) -> pd.Series:
        """Vectorized cost calc that uses outdoor temperature for peak hours."""
        costs = []
        for _, row in df.iterrows():
            is_winter = self.is_winter(row["timestamp_local"])
            is_peak = bool(row["challenge_flag"])
            energy = row[energy_column]
            temp = row[temp_column]
            cost = self.calculate_cost(
                energy_kwh=energy,
                is_peak_event=is_peak,
                is_winter=is_winter,
                outdoor_temp_c=temp,
                dt_hours=1.0,
            )
            costs.append(cost)
        return pd.Series(costs, index=df.index)

    def __repr__(self):
        return (
            "TarifAdaptiveFlexD("
            f"peak_min=${self.peak_rate_min:.3f}/kWh, "
            f"peak_max=${self.peak_rate_max:.3f}/kWh, "
            f"cold_ref={self.temp_cold_ref}°C, warm_ref={self.temp_warm_ref}°C)"
        )


# Example usage
if __name__ == "__main__":
    print("=" * 80)
    print("HYDRO-QUÉBEC TARIFF COMPARISON (April 2025)")
    print("=" * 80)

    # Initialize tariffs
    tarif_d = TarifD()
    tarif_flex = TarifFlexD()

    print(f"\n{tarif_d}")
    print(f"{tarif_flex}")

    # Example: 24-hour winter day consumption
    print("\n" + "=" * 80)
    print("EXAMPLE: Winter Day Comparison")
    print("=" * 80)

    # Scenario: 100 kWh consumed over 24 hours
    # - 80 kWh during normal hours
    # - 20 kWh during 4-hour peak event

    energy_normal = 80.0  # kWh
    energy_peak = 20.0    # kWh
    total_energy = energy_normal + energy_peak

    # Tarif D cost
    cost_d = tarif_d.calculate_cost(total_energy, dt_hours=24.0)

    # Tarif Flex D cost (20 hours normal + 4 hours peak)
    cost_flex_normal = tarif_flex.calculate_cost(
        energy_normal, is_peak_event=False, is_winter=True, dt_hours=20.0
    )
    cost_flex_peak = tarif_flex.calculate_cost(
        energy_peak, is_peak_event=True, is_winter=True, dt_hours=4.0
    )
    cost_flex_total = cost_flex_normal + cost_flex_peak

    print(f"\nTotal energy: {total_energy} kWh/day")
    print(f"  Normal hours: {energy_normal} kWh (20 hours)")
    print(f"  Peak event: {energy_peak} kWh (4 hours)")

    print(f"\nTarif D: ${cost_d:.2f}")
    print(f"Tarif Flex D:")
    print(f"  Normal hours: ${cost_flex_normal:.2f}")
    print(f"  Peak hours: ${cost_flex_peak:.2f}")
    print(f"  Total: ${cost_flex_total:.2f}")

    print(f"\nDifference: ${cost_flex_total - cost_d:+.2f} ({100*(cost_flex_total - cost_d)/cost_d:+.1f}%)")

    print("\n" + "=" * 80)
    print("PRICE SIGNALS FOR OPTIMIZATION")
    print("=" * 80)

    # Show marginal rates at different times
    print(f"\nMarginal rates ($/kWh) for next kWh of consumption:")
    print(f"  Tarif D (tier 2): ${tarif_d.tier2_rate:.5f}")
    print(f"  Tarif Flex D (winter, normal): ${tarif_flex.winter_tier2_rate:.5f}")
    print(f"  Tarif Flex D (winter, PEAK): ${tarif_flex.winter_peak_rate:.5f}")
    print(f"\nPeak multiplier: {tarif_flex.winter_peak_rate/tarif_flex.winter_tier2_rate:.1f}x normal")
    print(f"This price signal incentivizes shifting {tarif_flex.winter_peak_rate/tarif_flex.winter_tier2_rate:.0f}x more strongly during peaks!")
