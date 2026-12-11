#!/usr/bin/env python3
"""Two causal attention feature streams and mean X->Y MPGNN, seeds 2025/2026/2027."""
from run_triple_mpgnn_multiseed import main


if __name__ == '__main__':
    raise SystemExit(main(model_name='CausalGraphMPGNN'))
