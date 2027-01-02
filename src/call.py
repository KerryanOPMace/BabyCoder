"""Call a Hugging Face causal language model stored locally.

All settings live in src/params.py. Edit them there, then run:
    python src/call.py

Steps:
  1. resolve_model: find the model on disk, downloading it into models/ the first time.
  2. load: read the tokenizer and the weights, and put the model on the GPU (or CPU).
  3. generate: turn the prompt into tokens, let the model continue it, turn the new tokens back into text.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import params  # src/params.py (importable because Python puts the script's folder on the path)

# Project root (the folder above src/) and the folder where downloaded models are stored.
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Files to download from the hub: only what is needed to load and fine-tune the model
# (config, tokenizer, weights in safetensors format). This skips duplicate weights in other
# formats (PyTorch .bin, GGUF, ONNX, ...) that some repos also ship and that can be large.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "tokenizer*"]


def resolve_model(name: str, revision: str | None = None) -> Path:
    """Return the local folder of the model, downloading it first if needed."""
    # Case 1: `name` is already a folder on disk (a downloaded model or a trained checkpoint).
    path = Path(name)
    if path.is_dir():
        return path

    # Case 2: `name` is a hub repo id like "HuggingFaceTB/SmolLM2-135M".
    # Its local copy goes to models/<last part of the id>, e.g. models/SmolLM2-135M.
    local = MODELS_DIR / name.split("/")[-1]

    # config.json is present in every HF model: if it is there, the model was already downloaded.
    if not (local / "config.json").exists():
        print(f"Downloading {name} -> {local}", file=sys.stderr)
        snapshot_download(repo_id=name, revision=revision, local_dir=local, allow_patterns=ALLOW_PATTERNS)
    return local


def load(path: Path, device: str):
    """Load the tokenizer and the model from a local folder, and move the model to `device`."""
    # The tokenizer converts text <-> token ids (the integers the model actually reads and writes).
    tokenizer = AutoTokenizer.from_pretrained(path)

    # Number format of the weights. On the GPU we use bfloat16: half the memory of float32 and
    # much faster, with enough precision for LLMs. On the CPU we keep float32 (bf16 is slow there).
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    # AutoModelForCausalLM picks the right architecture (Llama, Qwen, ...) from config.json.
    # .eval() switches off training-only behaviour such as dropout.
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return tokenizer, model


# inference_mode: no gradients are tracked (we are not training), which saves memory and time.
@torch.inference_mode()
def generate(tokenizer, model, prompt: str, *, chat: bool, max_new_tokens: int, temperature: float) -> str:
    """Let the model continue `prompt` and return only the newly generated text."""
    # Instruct models were trained on conversations in a specific format (special tokens marking
    # the user and assistant turns). The tokenizer's chat template builds that format for us.
    if chat:
        if not tokenizer.chat_template:
            raise SystemExit("This tokenizer has no chat template: set CHAT = False (base model?).")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,               # return text; it is tokenized just below
            add_generation_prompt=True,   # end with the "assistant turn starts here" marker
        )

    # Text -> token ids, as PyTorch tensors, on the same device as the model.
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Decoding strategy: greedy (always the most likely next token) or random sampling.
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}

    # The generation loop: predict one token, append it, repeat until max_new_tokens or an
    # end-of-sequence token. Some tokenizers define no padding token; we reuse end-of-sequence.
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        **sampling,
    )

    # `out` holds prompt + new tokens: drop the prompt part, then token ids -> text.
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main() -> None:
    # Load variables from .env (e.g. HF_TOKEN, needed only for gated models) into the environment.
    load_dotenv(ROOT / ".env")

    # Step 1: make sure the model is on disk.
    path = resolve_model(params.MODEL, params.REVISION)
    if params.DOWNLOAD_ONLY:
        print(path)
        return

    # Step 2: load it on the device chosen by params.GPU.
    # PyTorch names the GPU "cuda", even an AMD GPU under ROCm.
    if params.GPU and not torch.cuda.is_available():
        raise SystemExit("GPU = True but PyTorch sees no GPU (CPU-only torch installed?). Set GPU = False.")
    device = "cuda" if params.GPU else "cpu"
    t0 = time.perf_counter()
    tokenizer, model = load(path, device)
    n_params = sum(p.numel() for p in model.parameters())
    # Info lines go to stderr so that stdout contains only the generated text.
    print(f"[{path.name}: {n_params / 1e6:.0f}M params, {model.dtype}, {device}, "
          f"loaded in {time.perf_counter() - t0:.1f}s]", file=sys.stderr)

    # Step 3: generate and print the answer.
    t0 = time.perf_counter()
    text = generate(tokenizer, model, params.PROMPT, chat=params.CHAT,
                    max_new_tokens=params.MAX_NEW_TOKENS, temperature=params.TEMPERATURE)
    print(f"[generated in {time.perf_counter() - t0:.1f}s]", file=sys.stderr)
    print(text)


if __name__ == "__main__":
    main()
