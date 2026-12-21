#!/usr/bin/env python3
"""MIMIC 24->24, original query-Y then fusion-relation-guided query-X attention."""
from run_mimic_12h36h_three_attention import main

if __name__ == '__main__':
    raise SystemExit(main(aggregation='hierarchical_mean', history_hours=24, forecast_hours=24,
        default_seeds=(2024, 2025, 2026, 2027, 2028), default_input_mode='both',
        query_aggregation='relation_attention'))
