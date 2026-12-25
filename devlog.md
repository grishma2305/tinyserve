# Dev log

## Day 1 (Dec 22, 2026)
- Set up my new MacBook (Apple M6, 16 GB): Homebrew, git, GitHub CLI, uv, VS Code
- Installed PyTorch 2.16 with MPS (Apple GPU) working
- Downloaded GPT-2 (124M) and Qwen2.5-0.5B-Instruct from Hugging Face
- Ran Qwen on my Mac's GPU using Hugging Face's generate(). Next: replace it with my own code
- Lessons: run commands inside the project folder (cd ~/code/tinyserve); "no route to host" means the network dropped, not me

### Notes: Karpathy "Let's build GPT" (first 40 min)
- GPT = Generative Pre-trained Transformer
- Tokenizer: encode text -> numbers, decode numbers -> text (character-level in the video)
- Split data 90/10 into train and validation to check the model isn't just memorising
- Batches: shape (B, T) = (batch size, sequence length); GPUs process many sequences at once
- Bigram model: predicts the next token from only the previous token; simple baseline
- Loss (cross-entropy): measures how wrong predictions are; training pushes it down

## Day 2 (Dec 23, 2026): attention
- What query, key and value each do: the query is what a letter is looking for, the key is what a letter has to offer, and the value is the information it passes on. Comparing a query with every key gives the scores that decide how much of each value to take.
- Why a letter can't look at the letters after it: the model's job is to guess the next letter, so seeing it would be cheating. When it writes new text, those letters don't exist yet either.
- Why we divide by the square root of head_size: bigger heads give bigger scores, and big scores make softmax put almost all its attention on one letter. Dividing keeps the scores small, so attention stays spread out and the model can learn.

## Day 3 (Dec 24, 2026): full GPT from scratch
| Model | val loss |
| --- | --- |
| No attention | 2.50 |
| One head | 2.41 |
| Multi-head | 2.28 |
| + Feed-forward | 2.25 |
| 3 blocks + residuals + LayerNorm | 2.06 |

- What surprised me: the biggest drop (2.25 to 2.06) came from stacking blocks, not from adding attention the first time.