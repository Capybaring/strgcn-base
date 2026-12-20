#!/usr/bin/env python3
"""Only TemporalTripleMPGNN: MIMIC 24h -> 24h, five paired FullExo/NoExo seeds."""
from run_mimic_12h36h_three_attention import main

if __name__ == '__main__':
    raise SystemExit(main(aggregation='hierarchical_mean', history_hours=24, forecast_hours=24,
        default_seeds=(2024, 2025, 2026, 2027, 2028), default_input_mode='both'))
