## E6. Schedule ablations (S=512, O=256, b=8, R=4): decode time in seconds (speedup vs AR)

| variant | calls | B=1 | B=16 | B=64 | peak GiB (B=64) |
|---|---|---|---|---|---|
| AR | 256 | 3.100 (1.00x) | 3.479 (1.00x) | 4.689 (1.00x) | 26.79 |
| default: commit pass, no head | 160 | 1.929 (1.61x) | 2.599 (1.34x) | 6.572 (0.71x) | 26.79 |
| commit pass with LM head | 160 | 1.947 (1.59x) | 2.618 (1.33x) | 6.597 (0.71x) | 26.79 |
| no commit pass (KV from last round) | 128 | 1.557 (1.99x) | 2.094 (1.66x) | 5.277 (0.89x) | 26.79 |
| no KV cache (LLaDA-style) | 160 | 8.361 (0.37x) | 111.302 (0.03x) | 440.453 (0.01x) | 32.70 |

