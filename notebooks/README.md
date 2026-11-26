<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/brian_kerio_banner.png" alt="Brian Kerio" width="600">
  </a>
</p>

<p align="center">
  <a href="https://briankerio.com" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/Website-briankerio.com-%23000000.svg?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Website">
  </a>
  <a href="https://linkedin.com/in/briankerio" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/linkedin-%230077B5.svg?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn">
  </a>
  <a href="https://x.com/_briankerio" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/X-%23000000.svg?style=for-the-badge&logo=X&logoColor=white" alt="X">
  </a>
  <a href="https://github.com/BKerio" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/GitHub-%23181717.svg?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">
  </a>
</p>


### Tokenization

Tokenization is the process of splitting a text into smaller units called tokens. These tokens are the fundamental building blocks an LLM works with. 

Input Sentence: “Every moment is a beginning”

Tokens: [“Every”, “moment”, “is”, “a”, “beginning”] 

This shows how a tokenizer can split a sentence into tokens. After tokenization, each unique token is assigned a unique numerical ID. 

Here’s a simple visual showing tokenization:

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_tokenization.gif" >
  </a>
</p>

### Token Embeddings

Now we have a list of numbers, but these numbers alone don’t carry any meaning. The ID “15745” for “Every” doesn’t tell the machine that “Every” is a determiner used to describe a noun. This is where embeddings help.

Token Embeddings are essentially numerical representations (vectors) of tokens basically a long list of numbers (a vector) that describes its characteristics.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_token_embedding.gif" >
  </a>
</p>

### Positional Embeddings

Imagine the sentences:

- The dog jumps on the cat.
- The cat jumps on the dog.

The words are the same, but the meaning is entirely different because their positions are different. Our numerical token IDs and token embeddings, by themselves, don’t tell the LLM anything about the order of words.

This is solved with Positional Embeddings.

Positional embeddings are another list of numbers (a vector) added to the token embeddings. These numbers are carefully designed to tell the LLM about the absolute or relative position of each token in the input sequence.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_position_embedding.gif" >
  </a>
</p>

### Self Attention Mechanism

After embedding, each token's vector is computed without looking at the other tokens. But the meaning of a word depends on its neighbours: "bank" means something different in "river bank" and "bank account".

Self attention lets every token look at the other tokens in the sequence and build a **context vector**, a weighted mix of their information. Each token is projected into a **query** (what am I looking for?), a **key** (what do I contain?) and a **value** (what do I pass on?). Query–key similarity decides the weights.

GPT uses **causal** attention: a mask hides future tokens, so while reading "Every moment is" the model cannot peek at "a beginning".

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_self_attention.svg" >
  </a>
</p>

### Multi-Head Self Attention

One attention head learns one way of relating tokens. Multi-head attention runs several heads in parallel, each free to focus on a different kind of relationship (grammar, meaning, what "it" refers to), and combines their outputs. GPT-2 small uses 12 heads.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_multi_head_attention.svg" >
  </a>
</p>

### FeedForward Neural Networks

After attention lets tokens exchange information, a small two-layer network processes **each token on its own**. It expands the vector to 4x its size, applies a GELU activation, and projects it back. These layers hold most of a GPT model's parameters.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_feedforward.svg" >
  </a>
</p>

### Residual Connections

Deep networks suffer from vanishing gradients: the learning signal shrinks as it travels back through many layers. A residual (skip) connection adds a layer's input to its output, `x + layer(x)`, giving the gradient a direct path back and making deep stacks trainable.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_residual_connections.svg" >
  </a>
</p>

### Layer Normalization

Layer normalization rescales each token vector to mean 0 and variance 1, with a trainable scale and shift. It keeps values in a stable range as they flow through many layers. GPT applies it before attention, before the feed forward network, and once more at the end.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_layer_normalization.svg" >
  </a>
</p>

### Transformer Block

A transformer block combines everything above: layer norm → masked multi-head attention → residual connection, then layer norm → feed forward → residual connection. GPT stacks this block N times (12 in GPT-2 small), then a final layer norm and a linear output head turn each token vector into scores (logits) over the whole vocabulary.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_transformer_block.svg" >
  </a>
</p>

### Cross Entropy Loss

To train, we need a number that says how wrong the predictions are. The targets are the input tokens shifted by one position. Cross entropy loss is the average of −log(probability the model gave to the correct next token): confident correct predictions give a loss near 0, confident wrong ones give a large loss.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_cross_entropy_loss.svg" >
  </a>
</p>

### Training and Generation

Training repeats four steps: forward pass, compute the loss, backpropagate gradients, update the weights. To generate text, the model predicts one token at a time and appends it to its input. **Greedy decoding** always picks the most likely token; **temperature** and **top-k sampling** trade predictability for variety.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_training_and_generation.svg" >
  </a>
</p>

### Quantization

A trained model stores each weight as a 32-bit float (4 bytes). Quantization stores the weights with fewer bits, such as 8-bit or 4-bit integers, plus a scale factor: `w ≈ q × scale`. The model becomes 4x to 8x smaller, and faster on hardware with low-precision support, at the cost of a small rounding error. Using one scale per row or per small group of weights protects against outliers and keeps 4-bit models accurate.

<p align="center">
  <a href="https://briankerio.com">
    <img src="../assets/llms_quantization.svg" >
  </a>
</p>

## Code

Dive into the hands-on examples for each LLM component using interactive Jupyter notebooks.

| Topic                       | Code |
|-----------------------------|------|
| Tokenization                | [01_tokenization.ipynb](./01_tokenization.ipynb) |
| Token Embeddings            | [02_token_embeddings.ipynb](./02_token_embeddings.ipynb) |
| Positional Embeddings       | [03_positional_embeddings.ipynb](./03_positional_embeddings.ipynb) |
| Self Attention Mechanism    | [04_self_attention.ipynb](./04_self_attention.ipynb) |
| Multi-Head Self Attention   | [05_multi_head_attention.ipynb](./05_multi_head_attention.ipynb) |
| FeedForward Neural Networks | [06_feedforward.ipynb](./06_feedforward.ipynb) |
| Residual Connections        | [07_residual_connections.ipynb](./07_residual_connections.ipynb) |
| Layer Normalization         | [08_layer_normalization.ipynb](./08_layer_normalization.ipynb) |
| Transformer Block           | [09_transformer_block.ipynb](./09_transformer_block.ipynb) |
| Cross Entropy Loss          | [10_cross_entropy_loss.ipynb](./10_cross_entropy_loss.ipynb) |
| Training and Generation     | [11_training_and_generation.ipynb](./11_training_and_generation.ipynb) |
| Quantization                | [12_quantization.ipynb](./12_quantization.ipynb) |

## Credits

This project builds on [llms-from-scratch](https://github.com/analyticalrohit/llms-from-scratch) by Rohit Kumar Tiwari (MIT License), including the original tokenization and embedding notebooks and animations. His write-up [A Visual Guide to LLMs (Part 1)](https://awesomeneuron.substack.com/p/a-visual-guide-to-llms-part-1) is a good companion read.
