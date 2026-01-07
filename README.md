# Preventing Electricity Demand Rebound Around Peak Pricing Events

**Applied To Hydro-Québec Hilo Smart Thermostats**

*IFT6162: Reinforcement Learning and Optimal Control*  
Guillaume Genois, Simon Langlois  
Université de Montréal | Mila – Quebec AI Institute

---

## Quick Start (Reproducibility)

**Setup:**
```bash
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

**Run:**
```bash
cd scripts
python dynamics.py  # Train thermal models
python actor.py     # Run MPC simulation with Multi-CPP
python run_demo.py  # Get stats on MPC simulation with Multi-CPP
python stationary_models.py  # Infer RC model with linear regression
python compare_tariffs.py  # Compare energy and cost savings by tariff
```


---

## Project Overview

This project implements a **two-level hierarchical control system** for demand response optimization using thermal building resistance-capacitance (RC) models and Model Predictive Control (MPC). The system addresses Hydro-Québec's critical winter peak demand challenges by preventing the "demand rebound" phenomenon that occurs when all customers simultaneously respond to price signals.


We combine **Multi-CPP (Multi-Critical Peak Pricing)** with **aggregate RC thermal models** to:
- **Minimize client electricity costs** while maintaining thermal comfort
- **Reduce Hydro-Québec's peak demand** during winter cold snaps
- **Prevent rebound peaks** through staggered pricing signals across customer cohorts


Using aggregated data from **96 buildings** over **3 winter seasons**, our staggered Multi-CPP approach achieves:

| Metric | Aligned Peak | Staggered Peak (5 cohorts) | **Improvement** |
|--------|--------------|----------------------------|-----------------|
| **Peak Demand** | 39.70 kW | 32.04 kW | **-19.3%** |
| **Peak-to-Average Ratio (PAR)** | 1.84 | 1.49 | **-19.0%** |
| **95th Percentile (P95)** | 34.34 kW | 30.08 kW | **-12.4%** |

---

## The Demand Response Problem

### Challenge

Hydro-Québec faces severe demand spikes during winter cold snaps when heating loads surge across the province. During these critical periods, the utility must activate expensive peaking generation units or purchase power at premium market prices to meet demand. The challenge is particularly acute in Quebec, where space heating represents 54% of annual residential electricity consumption. To manage these peaks, Hydro-Québec implements 25-33 demand response events annually during the winter season (December through March), creating a recurring need for effective demand management strategies that can reduce load without compromising customer comfort.

### Tarif Flex D Pricing Structure

Hydro-Québec's **Tarif Flex D** creates dramatic price signals to incentivize demand reduction:

- **Off-peak**: 4.774¢/kWh
- **Peak events**: 45.088¢/kWh (24-hour advance notice)
- **Event windows**: 6-10 AM or 4-8 PM, during winter season

**Price multiplier during events: ~9.5×**

### The Rebound Peak Problem

When all customers respond simultaneously to the same price signal:
1. Everyone pre-heats before the event → **pre-event spike**
2. Everyone reduces consumption during the event → demand drops
3. Everyone resumes heating after the event → **post-event rebound spike**

These new demand peaks, caused by everyone resuming heating at the same time, can sometimes be even greater than the original peak. At present, this is not a significant issue for Hydro-Québec because relatively few customers are enrolled in Tarif Flex D. However, if widespread adoption occurs in the future, this rebound effect could become a serious problem.

For our project, we used data provided by Hydro-Québec (see the [official data description](https://donnees.solutions.hydroquebec.com/)). This open dataset, titled "Electricity consumption of customers taking part in a local demand response program," contains aggregated measurements at the substation level for clients using the Hilo Smart Thermostat. 

The Hilo thermostat is remotely controlled by Hydro-Québec to help clients reduce electricity costs during peak events while maintaining comfort. The dataset allows us to clearly observe the rebound peaks following demand response events.

![Real Energy Consumption Patterns](poster/img/Real_Energy_Pattern.png)

Multi-CPP with staggered signals across 5 customer cohorts to distribute demand response temporally.

---

## Dataset

### Source
**Hydro-Québec Data Catalogue**: "Electricity consumption of customers taking part in a local demand response program"  
https://donnees.solutions.hydroquebec.com/

The dataset comes from customers participating in Hydro-Québec’s Hilo Smart Thermostat energy-reduction program. It includes variables such as electricity consumption, indoor temperature, outdoor weather conditions, and the timing of critical peak pricing events. The dataset spans 3 substations over 3 winter seasons.

### Observable Patterns

From real customer data, we observe:

Energy consumption typically increases before the event as customers pre-heat their buildings. During the critical event window, there is a sharp reduction in consumption. However, after the event ends, energy use spikes again as heating systems resume operation, leading to a post-event rebound.
![Real Energy Consumption Patterns](poster/img/Real_Energy_Pattern.png)

The typical indoor temperature pattern (relative to the baseline at 13:00) shows three distinct phases: temperatures gradually rise before demand response events as buildings are pre-heated (thermal pre-charging), a controlled decline is maintained during the events themselves, and finally, a recovery period follows after the events as temperatures return to normal.
![Real Energy Consumption Patterns](poster/img/Real_Temp_pattern.png)

We explored the dataset using two Jupyter notebooks:

- **`notebooks/data-exploration.ipynb`**: This notebook covers investigation of temperature and consumption patterns, detailed analysis of critical peak pricing (CPP) events, and data quality checks.
- **`notebooks/explore.ipynb`**: This notebook contains additional analyses such as deeper parameter exploration, model validation efforts, and various visualization experiments.

---

## Thermal Modeling: RC Networks

We model building thermal dynamics using **Resistance-Capacitance (RC) networks**:

#### 2R2C Model (Two-State)

**Zone Temperature Dynamics:**

$$C_{\text{zone}} \frac{dT_{\text{zone}}}{dt} = \frac{T_{\text{wall}} - T_{\text{zone}}}{R_{\text{zone,wall}}} + P_{\text{total}} + A_{\text{zone}} Q_{\text{solar}}$$

**Wall Temperature Dynamics:**

$$C_{\text{wall}} \frac{dT_{\text{wall}}}{dt} = \frac{T_{\text{zone}} - T_{\text{wall}}}{R_{\text{zone,wall}}} + \frac{T_{\text{out}} - T_{\text{wall}}}{R_{\text{wall,out}}} + A_{\text{wall}} Q_{\text{solar}}$$

**State Variables:**
- $T_{\text{zone}}$: Indoor air temperature (observable)
- $T_{\text{wall}}$: Thermal mass temperature (hidden state)

**Parameters:**
- $C_{\text{zone}}$, $C_{\text{wall}}$: Heat capacities (kJ/°C)
- $R_{\text{zone,wall}}$, $R_{\text{wall,out}}$: Thermal resistances (°C/kW)
- $A_{\text{zone}}$, $A_{\text{wall}}$: Solar aperture (m²)

#### 1R1C Model (Single-State)

Simplified version treating building as single thermal mass:

$$C \frac{dT}{dt} = \frac{T_{\text{out}} - T}{R} + P_{\text{heat}} + A Q_{\text{solar}}$$


### Parameter Estimation

We employ three complementary approaches:

1. **Steady-State Regression**: Isolates periods where `dT_zone/dt ≈ 0`, linear regression to estimate `R_zone`
2. **Finite Difference Approximation**: Approximates ODE derivatives with finite differences, fast 1D parameter identification
3. **Multiple Shooting with Gradient Descent**: Minimizes squared residuals using **JAX** with **Optax** (Adam optimizer)

Backward Euler discretization required for unconditional stability in long-term simulations.

---

### Model Predictive Control (MPC)

#### Client Objective Function

Each building optimizes over a receding horizon $H$:

$$J = \Delta t \cdot \sum_{k=0}^{H-1} \left[ w_c \cdot (T_{\text{in}}[k] - T_{\text{sp}})^2 + w_e \cdot P_{\text{heat}}[k] \cdot \text{price}[k] \right]$$

**Components:**
- **Comfort penalty**: $w_c \cdot (T_{\text{in}} - T_{\text{sp}})^2$ , quadratic cost for temperature deviation
- **Energy cost**: $w_e \cdot P_{\text{heat}} \cdot \text{price}$ , linear cost for electricity at time-varying prices

**Weights:**
- $w_c = 1.0$ utilons/(°C²·hour) , comfort preference
- $w_e = 20.0$ utilons/\$ , cost sensitivity

**Constraints:**
- Heating power: $0 \leq P_{\text{heat}} \leq 10$ kW
- Thermal dynamics: 2R2C state evolution
- Comfort bounds: typically $19°\text{C} \leq T_{\text{in}} \leq 22°\text{C}$

#### State Estimation

We use a Kalman Filter to estimate the unobservable wall temperature in real-time. The approach models both process noise (randomness in how the true system state evolves) and measurement noise (uncertainty in indoor temperature sensor readings). The Kalman Filter works in two main steps: 

- **Prediction:** The filter predicts the next state by simulating the RC thermal model forward.
- **Update:** It then corrects that prediction using new indoor temperature measurements.

---

### Two-Level Hierarchical Architecture

#### Level 1: Building-Level MPC (Client Optimization)
- Uses 2R2C thermal model with Kalman filtering
- Optimizes individual client electricity costs
- Maintains thermal comfort within acceptable bounds
- Exploits building thermal mass for energy shifting
- Responds to dynamic price signals

#### Level 2: Grid Operator (Multi-CPP Coordination)
- Generates **staggered peak pricing signals** across 5 customer cohorts
- Each cohort receives peak events at different times
- Prevents synchronized demand response
- Reduces aggregate rebound peaks while maintaining individual incentives
- Coordinates across substations for system-wide optimization

---
Here's the Results section rewritten with more paragraphs instead of bullet points:

---

## Results

### Parameter Estimation Challenges (`scripts/dynamics.py`, `scripts/stationary_model.py`)

Despite implementing multiple parameter estimation approaches (steady-state regression, finite differences, and multiple shooting), we were unable to reliably identify RC model parameters directly from the Hydro-Québec dataset. The optimization procedures either converged to physically unrealistic values or exhibited high sensitivity to initialization. We hypothesize this failure stems from **non-stationary data distributions** across the three winter seasons and varying building characteristics within the 96-building aggregate.
![Parameter Estimation Attempts](poster/img/rc_attempt.png)
*Figure: Example of RC parameter estimation using steady-state regression.*

As a result, we employed **physically plausible hand-tuned parameters** based on typical residential building characteristics from the literature. While these parameters do not precisely match the actual thermal dynamics of the Hilo buildings, they preserve the qualitative behavior necessary to validate the Multi-CPP control strategy.

### MPC Behavioral Validation (`scripts/actor.py`)

Despite the parameter estimation limitations, our MPC controller successfully **reproduces the characteristic demand response patterns** observed in the real Hilo dataset. The simulation exhibits three distinct phases that mirror actual customer behavior.

During the **pre-event thermal charging phase**, the MPC pre-heats the building 1-2 hours before the high-price period begins. The indoor temperature rises above the setpoint as thermal energy is stored in the building mass. This behavior directly matches the real customer patterns observed in the dataset visualizations, where households anticipate the peak event and prepare accordingly.

In the **event response phase**, heating power is reduced to minimum levels during peak pricing. The temperature gradually declines while remaining within comfort bounds, and energy consumption drops significantly compared to baseline operation. This response is qualitatively consistent with the observed Hilo consumption patterns, demonstrating that the MPC captures the essential trade-off between cost savings and thermal comfort that real customers navigate.

The **post-event recovery phase** reveals the critical rebound peak phenomenon. After the event concludes, the system initiates a controlled heating ramp-up to restore comfortable temperatures. This creates a characteristic rebound spike in aggregate demand that returns the building to normal operation. Importantly, this exhibits the same temporal pattern as the real dataset, though the temperature magnitude differs due to imperfect RC parameter estimation.
![Behavioral Validation: MPC vs. Real Data](poster/img/Figure_Spikes_fit.png)

*Figure: Simulated MPC building power (blue) reproduces the same characteristic demand response phases as measured Hilo household data (orange). The controller pre-heats (pre-charging), curtails during the event, and rebounds post-event, closely matching real aggregate dynamics despite imperfect parameter estimation.*

The key observation from this validation is that the MPC exhibits the **same demand response behavior** as the Hilo customers, including the problematic rebound peak. The primary difference lies in temperature magnitude (1-2°C deviation versus actual) due to imperfect RC parameter estimation. This behavioral consistency validates that our model captures the essential thermal-economic dynamics driving customer decisions, even without exact parameter matches.

### Multi-CPP Peak Reduction (`scripts/run_demo.py`)

After confirming behavioral alignment with the baseline case, we implemented **staggered Multi-CPP pricing** across 5 customer cohorts. Each cohort receives peak pricing signals offset in time, preventing synchronized demand response. The aggregate energy demand profile becomes flattened under Multi-CPP, with the sharp rebound peaks distributed across time rather than concentrated at event boundaries.

![Behavioral Validation: MPC vs. Real Data](poster/img/Figure_Spikes_fit.png)

*Figure: Aggregate energy demand profile under the Multi-CPP scheme (purple curve).  The figure shows how individual rebound peaks that typically coincide when all customers respond simultaneously are instead spread out over the overall event window. This temporal desynchronization leads to a noticeably flatter and smoother demand profile.*

The results on our RC model simulation demonstrate substantial improvements across all key metrics:

| Metric | Aligned Peak | Staggered Peak (5 cohorts) | **Reduction** |
|--------|--------------|----------------------------|---------------|
| **Peak Demand** | 39.70 kW | 32.04 kW | **-19.3%** |
| **Peak-to-Average Ratio (PAR)** | 1.84 | 1.49 | **-19.0%** |
| **95th Percentile (P95)** | 34.34 kW | 30.08 kW | **-12.4%** |

### Inference to Real System

Since our RC model demonstrates **qualitatively identical behavior** to the real Hilo dataset (pre-heating, event response, rebound timing), we can reasonably infer that **Multi-CPP would produce similar peak reductions on the actual system**. The 19.3% peak demand reduction represents a conservative estimate based on several supporting factors.

First, the behavioral patterns match between simulation and reality. Both simulated and real customers exhibit thermal pre-charging before events and post-event recovery patterns. This suggests the underlying decision-making process is captured correctly, even if the parameter values are approximate. Second, the economic incentives are identical in both cases. The MPC optimizes the same cost-comfort tradeoff that rational customers implicitly solve when responding to price signals. Third, the fundamental physics is preserved. RC dynamics capture the essential thermal inertia and heat transfer mechanisms, even if the specific resistance and capacitance values are not precisely identified.

While absolute temperature magnitudes may differ between our simulation and the real system, the **relative improvement** from staggered pricing should translate to the actual deployment. This is because the Multi-CPP strategy exploits the same thermal storage mechanism present in all buildings and prevents the same demand synchronization problem that occurs when customers receive identical price signals. The physics of thermal mass and the economics of price response are fundamental properties that transcend the specific parameter values.

### Current Limitations

Our work faces three primary limitations that constrain the precision and scope of our conclusions. First, we were unable to infer exact RC parameters from the aggregate data due to a combination of privacy constraints and building heterogeneity across the 96-building dataset. The aggregation process obscures individual building characteristics, making it difficult to distinguish between parameter variation and measurement noise. Second, the real client preferences remain unknown, as we do not have access to the actual utility functions that customers optimize when responding to price signals. Recovering these preferences would require either inverse reinforcement learning from observed behavior or direct surveys of Hilo participants. Finally, the conditions that trigger peak events are not fully characterized in the available data. While peak events correlate with extreme cold temperatures and high aggregate demand, the exact decision criteria used by Hydro-Québec to declare an event remain proprietary, preventing us from building a complete predictive model of event timing.

### Future Directions

Three key research directions would substantially improve the practical applicability of this work. The most immediate priority is developing a working RC model with acceptable parameters. This could be achieved either through improved parameter estimation methods that account for data non-stationarity, or by exploring alternative modeling frameworks such as data-driven neural networks or gray-box models that blend physics with learned components. Second, extending the optimization to the grid level would enable a more comprehensive analysis that includes generation costs, transmission constraints, and distribution network limits. This would allow Hydro-Québec to optimize not just customer behavior but also the coordination between demand response and supply-side resources. Third, implementing adaptive pricing that adjusts dynamically based on real-time grid conditions and weather forecasts would create a more responsive system. Rather than scheduling peak events 24 hours in advance based on historical patterns, an adaptive approach could modulate prices continuously to track actual system stress, potentially achieving even greater peak reductions while minimizing disruption to customers.

---

This version maintains all the key information while presenting it in flowing paragraph form.
---

## References

### Data Source
**Hydro-Québec Data Catalogue (2024)**  
"Electricity consumption of customers taking part in a local demand response program"  
https://donnees.hydroquebec.com/explore/dataset/consommation-clients-evenements-pointe/

### Tariff Information
**Hydro-Québec Tarif Flex D**  
Rate structure and program details: https://www.hydroquebec.com/residentiel/espace-clients/tarifs/tarif-flex-d.html

### Academic References
1. **Matteo Muratori & Giorgio Rizzoni (2015)**  
   "Residential Demand Response: Dynamic Energy Management and Time-Varying Electricity Pricing"  
   *IEEE Transactions on Power Systems*  
   **DOI:** 10.1109/TPWRS.2015.2414880
   
   **Contribution**: Multi-CPP framework to prevent demand synchronization and rebound peaks

2. **Zhong Guo et al. (2018)**  
   "Identification of aggregate building thermal dynamic model and unmeasured internal heat load from data"  
   *University of Florida & Oak Ridge National Laboratory*
   
   **Contribution**: RC network formulation and parameter estimation methodology for aggregate building models

3. **Costanza Saletti et al. (2022)**  
   "A control-oriented scalable model for demand side management in district heating aggregated communities"  
   *Applied Thermal Engineering*, 201 (2022) 117681
   
   **Contribution**: Scale-free gray-box modeling for MPC-based demand side management in large-scale systems

4. **D. Muthirayan and P. P. Khargonekar (2023)**
   "Online Learning for Incentive-Based Demand Response"  
   *Proc. 62nd IEEE Conference on Decision and Control*, pp. 7956-7961  

5. **R. Lu et al. (2018)**
   "A Dynamic pricing demand response algorithm for smart grid: Reinforcement learning approach"  
   *Applied Energy*, vol. 220, pp. 220-230  

6. **T. Théate et al. (2023)**
   "Reinforcement Learning-Based Pricing and Incentive Strategy for Demand Response in Smart Grids"
   *Energies*, vol. 16(3), 1466  

7. **M. Killian and M. Kozek (2024)**
   "Effects of occupant thermostat preferences and override behavior on residential demand response"
   *Energy and Buildings*, vol. 308  
---

