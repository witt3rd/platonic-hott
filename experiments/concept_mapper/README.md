# Cross-Family Platonic Concept Mapper (`experiments/concept_mapper/`)

Architecture- and tokenizer-agnostic orthogonal Procrustes alignment, cross-model concept retrieval, and zero-shot bidirectional linear probe transport (`transportProbe_ua_beta`) across any two HuggingFace causal language models.

Full writeup & results: [`docs/CROSS-FAMILY-CONCEPT-MAPPER.md`](../../docs/CROSS-FAMILY-CONCEPT-MAPPER.md)

## Quickstart

```bash
# Run on Pythia-2.8B (GPT-NeoX) <-> Qwen3-4B (Qwen3 GQA)
python experiments/concept_mapper/align_models.py \
  --model-a ~/models/pythia-2.8b \
  --model-b ~/models/qwen3-4b \
  --out experiments/concept_mapper/pythia2.8b_qwen3_4b_report.json

# Point at any other pair (e.g. Muse Spark Open <-> Qwen4)
python experiments/concept_mapper/align_models.py \
  --model-a /path/to/model-a \
  --model-b /path/to/model-b \
  --out experiments/concept_mapper/custom_pair_report.json
```

## Saved Reports
- `pythia2.8b_qwen3_4b_report.json` — `Pythia-2.8B L31 ↔ Qwen3-4B L35` (`0.9220` held-out CKA, `92.5%` R@1 / `100%` R@5 retrieval, `100%` zero-shot `Pythia → Qwen` probe transport, `100%` EN ↔ ZH bilingual retrieval).
