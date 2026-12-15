# Pythia (`410M / 1.4B / 2.8B`) Head-Quotient & C23 `B₈` Reproduction Harness

Reproduces every empirical table in [docs/PYTHIA-HEAD-QUOTIENT.md](../../docs/PYTHIA-HEAD-QUOTIENT.md) on a single CUDA GPU (`bfloat16`, PyTorch + Transformers).

## Prerequisites

1. **Models** (staged locally on NVMe, e.g. `~/models/pythia-{410m,1.4b,2.8b}`):
   ```bash
   hf download EleutherAI/pythia-1.4b --local-dir ~/models/pythia-1.4b --exclude "flax_model*" --exclude "tf_model*" --exclude "*.bin"
   hf download EleutherAI/pythia-410m --local-dir ~/models/pythia-410m --exclude "flax_model*" --exclude "tf_model*" --exclude "*.bin"
   hf download EleutherAI/pythia-2.8b --local-dir ~/models/pythia-2.8b --exclude "flax_model*" --exclude "tf_model*" --exclude "*.bin"
   ```
2. **WikiText-2 plain text** (`~/models/wikitext-2-raw/wikitext-2-raw-v1/{train,validation,test}.txt`) for KL recovery & test perplexity.
3. **Freestanding zero-libc C23 `libplatonic_core.so`** (only needed for `ab_retrofit.py` and `compound_b8.py`):
   ```bash
   ./scripts/build_native.sh .build/native
   ```

## Commands

```bash
# 1. Step 1: 24-layer pos>0 CKA & Procrustes instrumentation on Pythia-1.4B
python experiments/pythia_1_4b/instrument.py \
  --model ~/models/pythia-1.4b \
  --out experiments/pythia_1_4b/instrument_report.json

# 2. Steps 2-4: Gated A/B hook retrofit (Candidate B C23 B_8 + O(128), Candidate A L16 h08->h09)
python experiments/pythia_1_4b/ab_retrofit.py \
  --model ~/models/pythia-1.4b \
  --so .build/native/libplatonic_core.so \
  --out experiments/pythia_1_4b/ab_report.json

# 3. Uniform k-per-layer physical weight-folded head-quotient sweep
python experiments/pythia_1_4b/fold_heads.py \
  --model ~/models/pythia-1.4b \
  --out experiments/pythia_1_4b/fold_heads_report.json

# 4. Global output-weighted transport-residual sweep across 410M / 1.4B / 2.8B
python experiments/pythia_1_4b/global_cka_fold.py --model ~/models/pythia-410m --rank residual --drops 24 48 96 120 144 --out experiments/pythia_1_4b/scale_pythia_410m_report.json
python experiments/pythia_1_4b/global_cka_fold.py --model ~/models/pythia-1.4b --rank residual --drops 24 48 96 120 144 --out experiments/pythia_1_4b/global_residual_report.json
python experiments/pythia_1_4b/global_cka_fold.py --model ~/models/pythia-2.8b --rank residual --drops 64 128 256 320 384 --out experiments/pythia_1_4b/scale_pythia_2_8b_report.json

# 5. Lightweight 200-step KL-distillation recovery (1.4B @ 37.5%/50%, 2.8B @ 31.25%/37.5%)
PYTHONPATH=experiments/pythia_1_4b python experiments/pythia_1_4b/recover_kl.py --model ~/models/pythia-1.4b --drops 144 192 --out experiments/pythia_1_4b/recover_kl_report.json
PYTHONPATH=experiments/pythia_1_4b python experiments/pythia_1_4b/recover_kl.py --model ~/models/pythia-2.8b --drops 320 384 --out experiments/pythia_1_4b/recover_kl_2_8b_report.json

# 6. Compound quotient: recovered 37.5% head-folded Pythia-1.4B + 64-byte C23 B_8 residual slice
PYTHONPATH=experiments/pythia_1_4b python experiments/pythia_1_4b/compound_b8.py \
  --model ~/models/pythia-1.4b \
  --so .build/native/libplatonic_core.so \
  --out experiments/pythia_1_4b/compound_b8_report.json
```

## Saved Reports

- `instrument_report.json` — 24-layer `pos > 0` CKA / Procrustes scan on Pythia-1.4B
- `ab_report.json` — gated hook A/B (Candidate B C23 `B₈` & `O(128)`, Candidate A `L16 h08 → h09`)
- `fold_heads_report.json` — uniform `k/L` physical head-fold sweep on Pythia-1.4B
- `global_cka_report.json` & `global_residual_report.json` — global CKA vs. output-weighted transport-residual sweep on Pythia-1.4B
- `scale_pythia_410m_report.json` & `scale_pythia_2_8b_report.json` — cross-scale replication (`410M` & `2.8B`)
- `recover_kl_report.json` & `recover_kl_2_8b_report.json` — 200-step KL-distillation recovery (`1.4B` & `2.8B`)
- `compound_b8_report.json` — recovered 37.5% head fold + 64-byte freestanding C23 `B₈` residual-slice compound
