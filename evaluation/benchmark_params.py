"""Parameters for evaluation/benchmark.py. Edit the values here, then run: python evaluation/benchmark.py

Everything below except MODEL, BATCH_SIZE, LIMIT and GPU is part of the evaluation protocol
(README step 6): once the project compares models, keep it identical for every model.
"""

# Model to evaluate: a Hugging Face repo id ("org/name", downloaded once into models/)
# or a local directory (a downloaded model or one of our trained checkpoints).
MODEL = "HuggingFaceTB/SmolLM2-135M"

# Which benchmark file to run: "validation" (used all along the project to make decisions)
# or "test" (run once at the very end, after freezing every decision).
SPLIT = "validation"

# Safety catch: SPLIT = "test" is refused unless this is True.
FINAL_TEST = False

# How the problem is given to the model:
#  False = completion prompt for Base models: the problem is written as code comments and the model
#          continues a code file (e.g. the body of the function after its `def` line).
#  True  = the instruction is sent as a user message with the tokenizer's chat template (Instruct models).
CHAT = False

# Chat mode only: append one sentence telling the model the expected answer format
# (e.g. "Answer with the complete function in a ```python code block.").
# Useful for off-the-shelf Instruct models; set to False for our own SFT checkpoints,
# which were trained on the instructions as they are.
ANSWER_HINT = True

# Maximum number of tokens generated per problem. Reference answers are at most ~270 tokens;
# chat answers add explanations around the code, hence the margin.
MAX_NEW_TOKENS = 512

# Number of problems generated together on the GPU. Higher = faster, but more GPU memory.
BATCH_SIZE = 16

# None = all problems of the split. An integer N = a fixed random sample of N problems (quick check).
LIMIT = None

# True = generate on the GPU (error if PyTorch cannot see it), False = on the CPU.
GPU = True
