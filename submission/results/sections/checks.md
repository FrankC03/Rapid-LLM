## E0. Correctness checks

- Unmodified default Llama-3.1-8B config (B=1, S=1024, O=1024): decode = 12.4618 s, prefill = 0.0661 s (README of the course branch: 12.4618 s / 0.0661 s).

- Diffusion with b = 1, R = 1, no commit pass (q = 1) vs. normal AR decode (S=512, O=128):

| B | AR decode (s) | q=1 diffusion decode (s) | abs diff | AR peak GiB | q=1 peak GiB |
|---|---|---|---|---|---|
| 1 | 1.549584 | 1.549584 | 0.0e+00 | 15.14 | 15.14 |
| 16 | 1.730596 | 1.730596 | 0.0e+00 | 17.91 | 17.91 |
| 64 | 2.309834 | 2.309834 | 0.0e+00 | 26.79 | 26.79 |

