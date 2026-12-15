#!/usr/bin/env python3
"""
Precompute MiniMax-H3 Qwen3-VL-32B conditioning embeddings on `prince`.

Loads ONLY `text_encoder`, `tokenizer`, and `processor` via `MiniMaxH3TextEncoderStep`
from `/home/dt/models/minimax-h3`, encodes 3 calibration prompts + 2 held-out evaluation
prompts, and saves `h3_prompt_embeds.pt` (~20 MB) for `king`'s 33B DiT head-quotient sweep.
"""

import argparse
import time
from pathlib import Path

import torch
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep


CALIB_PROMPTS = [
    "A golden retriever running happily across a sunlit green meadow, warm afternoon breeze rustling the tall grass, cheerful barking and birds chirping.",
    "Ocean waves crashing gently against dark volcanic rocks at sunset, golden reflections shimmering on the water, steady sound of surf and distant seagulls.",
    "A red vintage tram gliding down a rain-slicked European street at dusk, warm glowing streetlights, gentle clatter of steel wheels on wet rails and light rain.",
]

EVAL_PROMPTS = [
    "A white sailboat drifting across a calm turquoise mountain lake under scattered clouds, crisp daylight, gentle lapping water against the hull and soft wind.",
    "A chef tossing colorful vegetables in a sizzling iron wok inside a softly lit kitchen, close-up, crisp sizzling oil and rhythmic metallic clanking.",
]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/home/dt/models/minimax-h3")
    parser.add_argument("--out", default="h3_prompt_embeds.pt")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Initializing MiniMaxH3TextEncoderStep from {args.model_dir}...")
    pipe = MiniMaxH3TextEncoderStep().init_pipeline(args.model_dir)
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, subfolder="tokenizer")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        subfolder="text_encoder",
        dtype=torch.bfloat16,
        use_kernels=False,
        device_map={"": "cuda"},
    ).eval()
    class _TextOnlyProcessor:
        def create_mm_token_type_ids(self, input_ids: list) -> list[list[int]]:
            return [[0] * len(seq) for seq in input_ids]

    pipe.update_components(tokenizer=tokenizer, text_encoder=text_encoder, processor=_TextOnlyProcessor())
    print(f"Loaded Qwen3-VL-32B text encoder in {time.perf_counter() - t0:.1f}s.")

    all_prompts = CALIB_PROMPTS + EVAL_PROMPTS
    records = []
    for idx, prompt in enumerate(all_prompts):
        tp = time.perf_counter()
        out = pipe(prompt=prompt)
        embeds = out.values["prompt_embeds"].detach().cpu()
        tags = out.values["text_token_tags"].detach().cpu()
        split = "calib" if idx < len(CALIB_PROMPTS) else "eval"
        records.append(
            {
                "split": split,
                "prompt": prompt,
                "prompt_embeds": embeds,
                "text_token_tags": tags,
            }
        )
        print(
            f"  [{split:5s} {idx}] embeds={tuple(embeds.shape)} ({embeds.dtype}) "
            f"tags={tuple(tags.shape)} in {time.perf_counter() - tp:.2f}s"
        )

    out_path = Path(args.out)
    torch.save(records, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(records)} prompt embeddings to {out_path} ({size_mb:.2f} MB).")


if __name__ == "__main__":
    main()
