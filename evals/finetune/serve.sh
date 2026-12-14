#!/usr/bin/env bash
# S19: fuse a LoRA adapter into the base model and serve it through Ollama.
#
#   bash evals/finetune/serve.sh <adapter_dir> <ollama_name> [quant]
#   bash evals/finetune/serve.sh evals/finetune/work/adapters/run1 parora-qwen7b-r1
#
# fuse (mlx-lm, bf16) → GGUF f16 (llama.cpp convert_hf_to_gguf.py) → Q4_K_M
# (llama-quantize; the base qwen2.5:7b's own quantization, so latency compares
# like for like — Ollama 0.30's own --quantize offers only int4/int8/fp4 for
# safetensors) → `ollama create` with the base Modelfile's TEMPLATE, SYSTEM
# and PARAMETERs, so the model reads exactly the prompt the adapter was
# trained on (ollama_render.py / check_render.py). Then:
#   ~/miniconda3/envs/parora/bin/python evals/run.py --model <ollama_name> ...
#
# llama.cpp lives in evals/finetune/work/llama.cpp (git clone, then
# `cmake -B build && cmake --build build --target llama-quantize`).
set -euo pipefail
cd "$(dirname "$0")/../.."
ADAPTER="${1:?adapter dir}"; NAME="${2:?ollama model name}"; QUANT="${3:-Q4_K_M}"
W=evals/finetune/work
BASE_HF=$W/base/Qwen2.5-7B-Instruct
BASE_OLLAMA=qwen2.5:7b
FUSED="$W/fused/$NAME"
LCPP=$W/llama.cpp
FT_PY="$HOME/miniconda3/envs/parora-ft/bin/python"

rm -rf "$FUSED"
"$FT_PY" -m mlx_lm fuse --model "$BASE_HF" --adapter-path "$ADAPTER" --save-path "$FUSED"
find "$FUSED" -name '._*' -delete         # exFAT AppleDouble sidecars
"$FT_PY" "$LCPP/convert_hf_to_gguf.py" "$FUSED" --outtype f16 --outfile "$FUSED/model-f16.gguf"
"$LCPP/build/bin/llama-quantize" "$FUSED/model-f16.gguf" "$FUSED/model-$QUANT.gguf" "$QUANT"
rm -f "$FUSED/model-f16.gguf" "$FUSED"/*.safetensors   # keep only the served file

MF="$FUSED/Modelfile"
{
    echo "FROM ./model-$QUANT.gguf"
    ollama show "$BASE_OLLAMA" --modelfile | sed -n '/^TEMPLATE """/,/"""$/p'
    ollama show "$BASE_OLLAMA" --modelfile | grep -E '^(SYSTEM|PARAMETER) ' || true
} > "$MF"
(cd "$FUSED" && ollama create "$NAME" -f Modelfile)
ollama show "$NAME" | sed -n '1,8p'
