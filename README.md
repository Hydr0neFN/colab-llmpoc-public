# colab-llmpoc

Proof-of-concept benchmarks for Qwen4-35B-A3B on one Colab GPU. Public models and prompts only.

| File | Purpose |
| --- | --- |
| prompts.json | fixed prompts (code, prose) |
| loadgen.py | OpenAI-API load generator, shared by k1 and k2 |
| k1_llama.py | llama.cpp: no draft / MTP / DFlash2, 1 / 4 / 8 requests |
| k2_strata.py | Strata: the same grid |
| k3_think.py | thinking off / low / on: pass rate and time on public coding tasks |
| k9_quant.py | quality of Q3/Q4 quants vs UD-IQ2_XXS: KLD and pass rates |
| run_colab.py | local driver: new VM, upload, run, download, stop |

The "X-set" used by k12_bed / k14_judge / k15_p3 (driver code in `bed/`) is a private local task set. It is not included in this repo; point `--xset` (or `$XSET_DIR`, `$TRAIN_DIR`, `$XGRADE_DIR`) at your own jobs directory.
