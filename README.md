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

## What is measured

![Benchmark grid: k1 and k2 draft mode by number of requests, k3 thinking levels, k9 quants vs the reference](docs/img/benchmark-grid.png)

*Figure: design of the benchmarks (this repo holds code, not results). Regenerate with `python docs/img/make_figures.py`.*

## How a run goes

`run_colab.py` runs on your PC. It starts a Colab VM, uploads the scripts and `prompts.json`, runs one benchmark on the VM, downloads the result files, and stops the VM.

```mermaid
flowchart LR
    L["Local PC: run_colab.py"] -->|new VM| V["Colab GPU VM"]
    L -->|upload scripts, prompts.json| V
    V --> K["k1 / k2 / k3 / k9<br/>(k1, k2: loadgen.py sends the prompts)"]
    K -->|"/content/out"| D["result files"]
    D -->|download| L
    L -->|stop VM| V
```
