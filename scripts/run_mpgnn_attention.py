#!/usr/bin/env python3
"""Train TripleMPGNN features with causal graph-attention fusion, without GRU/DCF."""
from run_causal_graph_mpgnn import main

if __name__ == '__main__':
    raise SystemExit(main(model_name='MPGNNAttention'))
