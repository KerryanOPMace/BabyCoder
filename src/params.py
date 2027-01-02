"""Parameters for src/call.py. Edit the values here, then run: python src/call.py"""

# Which model to call.
#  - A Hugging Face repo id ("org/name"): downloaded once into models/<name>, then loaded from there.
#  - A local directory (e.g. "models/SmolLM2-135M" or a trained checkpoint): loaded as is.
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Hub revision (branch, tag or commit hash) to download. None = latest version of the main branch.
# Only used the first time, when the model is not in models/ yet.
REVISION = None

# True = only download the model into models/ and stop (no generation).
DOWNLOAD_ONLY = False

# Text given to the model.
PROMPT = "Who are you ?"

# False = raw completion: the model continues PROMPT as is (for Base models).
# True = PROMPT is wrapped as a user message with the tokenizer's chat template (for Instruct models).
CHAT = False

# Maximum number of tokens the model may generate after the prompt.
MAX_NEW_TOKENS = 256

# 0 = greedy decoding: always pick the most likely token (deterministic, same output every run).
# > 0 = random sampling; higher values give more varied (and more error-prone) outputs.
TEMPERATURE = 0.0

# True = run inference on the GPU (error if PyTorch cannot see it), False = run on the CPU.
GPU = True
