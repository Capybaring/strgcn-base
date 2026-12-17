#!/usr/bin/env python3
"""Only the proposed model: three variable-guided gated means, MIMIC 12h -> 36h."""
from run_mimic_12h36h_three_attention import main

if __name__ == '__main__':
    raise SystemExit(main(aggregation='hierarchical_mean'))
