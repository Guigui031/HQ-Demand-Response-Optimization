"""
Thermal Building Energy Optimization Scripts

This package contains modules for:
- Thermal building modeling (1R1C and 2R2C RC models)
- Model Predictive Control with state estimation
- Data loading and preprocessing
- System identification and parameter inference

Modules:
    data: Data loading and preprocessing utilities
    dynamics: 1R1C and 2R2C thermal model training
    actor: MPC with Kalman filtering for HVAC control
    stationary_model: Steady-state heat capacity inference
    run_demo: Simple double integrator optimal control demo

Usage from notebooks or external scripts:
    import sys
    sys.path.insert(0, 'path/to/scripts')
    from data import load_data
    from dynamics import infer_rc_parameters
"""

__version__ = "1.0.0"
__author__ = "IFT6162 Project Team"

# Define what gets imported with "from scripts import *"
__all__ = [
    'data',
    'dynamics',
    'actor',
    'stationary_model',
    'run_demo',
]
