# How nanochat trains, end to end

A common way to picture LLM training mixes two pieces together. **Gradient descent is the update engine in every stage.** RL is just one stage, near the end, and what makes it different is where the training signal comes from.

## The stages

1. **Tokenizer** (`scripts/tok_train.py`). Train a BPE vocabulary on raw text. There's no neural net here.

2. **Pretraining** (`scripts/base_train.py`, most of the compute). The model reads web text and predicts the next token at every position. The "answer" is simply the real next token, so no labels or rewards are needed (this is called *self-supervised*). It doesn't update after each token. It predicts every token in a big batch at once (hundreds of thousands of tokens, e.g. 524,288), averages the error, and takes one gradient step for the whole batch.

3. **Midtraining.** Same mechanics, but on chat-formatted conversations, multiple-choice questions and tool-use examples, so the model learns the format and its special tokens.

4. **SFT, supervised fine-tuning** (`scripts/chat_sft.py`). Same mechanics again, on curated example conversations, with the loss counted only on the assistant's replies.

5. **RL** (`scripts/chat_rl.py`, optional, GSM8K only). This is the first stage where the model generates its own text. It writes several attempts at each problem, a checker gives each one a reward (right or wrong), and gradient descent then makes the better-than-average attempts more likely. (The "advantage" is just the reward minus the mean reward of the group.) The signal is a score on a whole answer, not a known next token.

> **Note on this repo's code:** in the current version of this fork there's no separate midtraining script. Stages 3 and 4 are one run of `chat_sft.py`, whose training mixture combines general conversations (SmolTalk), multiple-choice (MMLU), math with calculator tool use (GSM8K) and spelling tasks. The mechanics are the same either way.

## The one-line summary

Stages 2 to 4 say *"here is the right next token,"* and stage 5 says *"that whole answer was good or bad."* Both turn into a loss, and gradient descent updates the weights the same way.

| Stage | Who writes the text? | Training signal |
|---|---|---|
| Pretraining | the dataset (web text) | the real next token |
| Midtraining / SFT | the dataset (conversations) | the real next token, assistant turns only |
| RL | the model itself | a reward on the whole answer |

## Why the grader matters in RL

In RL, the grader *is* the reward. If the grader is wrong, the model is taught the wrong thing. For example, nanochat's calculator tool returns Python's `48/2` as `24.0`, while the GSM8K reference answer is `24`. An exact string match marks the correct `24.0` wrong, so RL pushes the model away from an answer whose arithmetic was right. (See the 2026-12-05 exploration, "What happens to a number on nanochat's math path?", for details.)
