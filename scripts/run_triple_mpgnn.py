#!/usr/bin/env python3
"""Train three causal MPGNN streams; DCF is disabled by default."""
from run_causal_graph_mpgnn import main

if __name__ == '__main__':
    raise SystemExit(main(model_name='TripleMPGNN'))
