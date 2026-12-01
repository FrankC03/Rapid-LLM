## E7. Validation vs Fast-dLLM (Wu et al., ICLR 2026), Table 1: LLaDA-8B, A100, batch 1, GSM8K 5-shot

Published: LLaDA 6.7 tok/s -> +Cache 21.2 tok/s (3.2x) at gen 256; 3.2 -> 10.4 tok/s (3.3x) at gen 512.

| prompt S (assumed) | gen O | model LLaDA tok/s | model +Cache tok/s | model speedup | paper speedup |
|---|---|---|---|---|---|
| 400 | 256 | 19.3 | 49.1 | 2.54x | 3.2x |
| 400 | 512 | 14.5 | 33.5 | 2.31x | 3.3x |
| 800 | 256 | 12.6 | 44.8 | 3.55x | 3.2x |
| 800 | 512 | 10.3 | 30.9 | 3.01x | 3.3x |
| 1200 | 256 | 9.5 | 41.0 | 4.31x | 3.2x |
| 1200 | 512 | 8.2 | 28.7 | 3.52x | 3.3x |

