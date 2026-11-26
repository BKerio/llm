# LLMs from Scratch

## Overview
This repository is a hands on guide to building a ChatGPT like LLM in PyTorch. It breaks the architecture into simple parts and explains each one step by step.

## LLM Architecture

Let us have a bird's eye view of the Generative Pretrained Transformer (GPT) like LLM architecture.

Example: *Every moment is a beginning*

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_birds_eye_view.gif" width="75%">
  </a>
</p>


LLMs work by predicting one token at a time. LLMs generate text iteratively. Each predicted token is appended to the previous input to form the context for the next prediction.

## Contents

- [Tokenization](#tokenization)
- [Token Embeddings](#token-embeddings)
- [Positional Embeddings](#positional-embeddings)
- [Self Attention Mechanism](#self-attention-mechanism)
- [Masked Multi-Head Attention](#masked-multi-head-attention)
- [Feedforward Neural Networks](#feedforward-neural-networks)
- [Residual Connections](#residual-connections)
- [Layer Normalization](#layer-normalization)
- [Transformer Block](#transformer-block)
- [GPT Model](#gpt-model)
- [Cross Entropy Loss](#cross-entropy-loss)
- [Training and Generation](#training-and-generation)
- [Quantization](#quantization)

## Code Notebook

Dive into the hands-on examples for each LLM component using interactive Jupyter notebooks.

| Topic                     | Code |
|---------------------------|------|
| Tokenization              | [01_tokenization.ipynb](./notebooks/01_tokenization.ipynb) |
| Token Embeddings          | [02_token_embeddings.ipynb](./notebooks/02_token_embeddings.ipynb) |
| Positional Embeddings     | [03_positional_embeddings.ipynb](./notebooks/03_positional_embeddings.ipynb) |
| Self Attention Mechanism  | [04_self_attention.ipynb](./notebooks/04_self_attention.ipynb) |
| Masked Multi-Head Attention | [05_multi_head_attention.ipynb](./notebooks/05_multi_head_attention.ipynb) |
| Feedforward Neural Networks| [06_feedforward.ipynb](./notebooks/06_feedforward.ipynb) |
| Residual Connections      | [07_residual_connections.ipynb](./notebooks/07_residual_connections.ipynb) |
| Layer Normalization       | [08_layer_normalization.ipynb](./notebooks/08_layer_normalization.ipynb) |
| Transformer Block & GPT Model | [09_transformer_block.ipynb](./notebooks/09_transformer_block.ipynb) |
| Cross Entropy Loss        | [10_cross_entropy_loss.ipynb](./notebooks/10_cross_entropy_loss.ipynb) |
| Training and Generation   | [11_training_and_generation.ipynb](./notebooks/11_training_and_generation.ipynb) |
| Quantization              | [12_quantization.ipynb](./notebooks/12_quantization.ipynb) |

## Install Dependencies
```
pip install -r requirements.txt
```
If you're installing torch with CUDA support, make sure to use the correct installation command from [PyTorch's official website](https://pytorch.org/get-started/locally/), as some versions require a specific installation method.

## Tokenization

Tokenization is the process of splitting a text into smaller units called tokens. These tokens are the fundamental building blocks an LLM works with.

Input Sentence: “Every moment is a beginning”

Tokens: [“Every”, “moment”, “is”, “a”, “beginning”]

This shows how a tokenizer can split a sentence into tokens. After tokenization, each unique token is assigned a unique numerical ID.

Here’s a simple visual showing tokenization:

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_tokenization.gif" width="60%">
  </a>
</p>

## Token Embeddings

Now we have a list of numbers, but these numbers alone don’t carry any meaning. The ID “15745” for “Every” does not contain information about how the token is used in language. This is where embeddings help.

Token Embeddings are essentially numerical representations (vectors) of tokens basically a long list of numbers (a vector) that describes its characteristics.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_token_embedding.gif" width="60%">
  </a>
</p>

## Positional Embeddings

Imagine the sentences:

- The dog jumps on the cat.
- The cat jumps on the dog.

The words are the same, but the meaning is entirely different because their positions are different. Our numerical token IDs and token embeddings, by themselves, don’t tell the LLM anything about the order of words.

This is solved with Positional Embeddings.

Positional embeddings are another list of numbers (a vector) added to the token embeddings. These vectors help the model understand the absolute or relative position of each token in the sequence.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_position_embedding.gif" width="60%">
  </a>
</p>

## Self Attention Mechanism

The Self Attention Mechanism allows the model to understand how words relate to each other. Instead of reading each word in isolation, every token looks at the other tokens and decides which ones matter most.

Take this sentence:

“Every moment is a beginning.”

To understand the word “beginning”, the model pays attention to words like “moment” and “Every”. This gives context and helps the model capture the idea that each moment can represent a fresh start.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right).V$$

**Step 1**: To achieve this mathematically, the model uses three vectors derived from the input embeddings: Queries (Q), Keys (K), and Values (V).

**Step 2**: We compute the dot product between all Queries and Keys to measure how well they match.

$$\text{Attention Scores} = QK^T$$

**Step 3**: The result is scaled by the square root of the key dimension dk to keep values stable during training.

$$\text{Scaled Attention Scores} = \frac{QK^T}{\sqrt{d_k}}$$

**Step 4**: Apply softmax to obtain attention weights.

$$\text{Attention Weights} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)$$

**Step 5**: Calculate context vectors.

$$\text{Context Vectors} = \text{Attention Weights} \cdot V = \text{Attention}(Q, K, V)$$

After attention, each token now contains information gathered from other tokens in the sequence. This is the core idea behind transformers.

In standard self attention, each token can attend to all other tokens in the sequence. But in language models, future tokens should not be visible during prediction.

Causal self attention solves this using a mask that blocks access to future tokens.

The mask looks like this:

$$\begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 1 & 0 \\
1 & 1 & 1 & 1 & 1
\end{bmatrix}$$

- `1` means attention is allowed
- `0` means attention is blocked

This is implemented by masking the blocked positions and replacing their attention scores with negative infinity before applying the softmax function. After softmax, these positions receive a probability of 0, preventing the model from attending to future tokens.

**Complete Causal Self Attention**

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_self_attention.svg" >
  </a>
</p>

This ensures:

- token 1 sees only itself
- token 2 sees tokens 1 and 2
- token 3 sees tokens 1, 2, and 3

Now each token can only attend to itself and previous tokens. This is the mechanism used in decoder only transformer models like GPT.

## Masked Multi-Head Attention

A single attention mechanism can only learn one type of relationship at a time. To capture grammar, meaning, long-range dependencies, and subject-object relationships simultaneously, the model uses Masked Multi-Head Attention. Multiple attention heads run in parallel, looking at the exact same sentence differently.

For “Every moment is a beginning,” different heads might focus on different nuances:

Attention Head 1 (Meaning): Connects “moment” ←→ “beginning” to understand the concept of renewal.

Attention Head 2 (Grammar): Connects “Every” ←→ “moment” to understand that “Every” is describing “moment”.

Attention Head 3 (Structure): Connects “is”  ←→ “beginning” to anchor the main statement of the sentence.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_multi_head_attention.svg">
  </a>
</p>

How it works:

- The input embeddings are split into smaller parts called heads.
- Each head performs attention independently.
- The outputs from all heads are concatenated together.
- A final linear layer combines the information into one representation.

## Feedforward Neural Networks

Attention allows tokens to communicate with each other and exchange information across the sequence.

For example, in the sentence:

"Every moment is a beginning."

Attention helps the token "beginning" gather context from words like "moment" and "Every".

But after this information is mixed together, each token still needs additional processing to learn more complex patterns. This is the role of the Feed Forward Network, often called the FFN or MLP block.

A Feedforward Neural Network typically consists of two linear layers with an activation function (like GELU) in between, temporarily expanding the hidden dimension (often by 4x) to help the model learn more complex patterns.

- Linear layer
- Activation function
- Second linear layer

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_feedforward.svg" width="80%">
  </a>
</p>

## Residual Connections

Deep neural networks are difficult to train.

As networks become deeper, gradients can become extremely small or extremely large during backpropagation. This is known as the vanishing gradient or exploding gradient problem.

When gradients vanish, earlier layers learn very slowly because the training signal fades as it moves backward through many layers.

Residual connections, also called skip connections, help solve this problem. Instead of learning a completely new transformation, the model learns how to modify the input relative to its original value.

The original input is added back to the output of a layer:

$$\text{Output} = x + \text{Sublayer}(x)$$

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_residual_connections.svg" width="75%">
  </a>
</p>

Transformers use residual connections around both:

- Masked multi-head attention
- Feedforward neural networks

Residual connections help transformers:

- train deeper networks
- stabilize gradients
- preserve information

They are one of the core building blocks of modern deep learning architectures.

## Layer Normalization

Neural network activations can become unstable during training. As data passes through many layers, the values can grow too large or become too small. This makes optimization difficult and can slow down learning.

Layer Normalization helps stabilize these activations. It normalizes the features of each token independently so that the values maintain:

- mean ≈ 0
- standard deviation ≈ 1

This makes training faster, more stable, and more reliable.

Suppose a token embedding is:

$$x = [x_1, x_2, x_3]$$

LayerNorm computes:

The mean

$$\mu = \frac{1}{n}\sum x_i$$

The variance

$$\sigma^2 = \frac{1}{n}\sum (x_i - \mu)^2$$

The normalized output

$$\hat{x}_i =\frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

This transforms the features so they have approximately zero mean and unit variance.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_layer_normalization.svg" width="80%">
  </a>
</p>

Layer normalization is applied multiple times inside each transformer block.

## Transformer Block

A transformer block combines:

- Masked multi-head attention
- Feedforward neural network
- Residual connections
- Layer normalization

The flow through a Transformer block is:

- Layer Normalization: Normalizes the input representations to improve training stability.

- Masked Multi-Head Attention: Allows each token to gather information from itself and previous tokens while preventing access to future tokens.

- Residual Connection (Add): The original input is added back to the attention output, helping preserve information and improve gradient flow.

- Layer Normalization: Re-normalizes the updated representations before further processing.

- Feedforward Neural Network (FFN): Applies non linear transformations to learn more complex patterns and relationships.

- Residual Connection (Add): The input from before the second Layer Normalization is added to the FFN output, preserving information while incorporating the new transformations.

Note: Dropout is often applied after the attention and feedforward operations during training. This helps reduce overfitting and improves the model’s ability to generalize.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_transformer_block.svg" width="60%">
  </a>
</p>

Modern GPT models stack many transformer blocks on top of each other. Each block refines the token representations.

## GPT Model

`GPTModel` is a GPT style language model built using transformer blocks. Notebook 09 builds it at GPT-2 small size (124M parameters), and notebook 11 trains a small version of it.

It combines:

- Token embeddings
- Positional embeddings
- Transformer blocks
- Layer normalization
- Output layer

The model processes input tokens and predicts the next token in the sequence.

### Parameters

| Parameter | Description |
|---|---|
| `vocab_size` | Total number of tokens in the vocabulary |
| `context_length` | Maximum sequence length |
| `emb_dim` | Size of token embeddings |
| `n_heads` | Number of attention heads |
| `n_layers` | Number of transformer blocks |
| `drop_rate` | Dropout rate |
| `qkv_bias` | Whether the query, key and value projections use a bias |

The feedforward hidden size is fixed at `4 * emb_dim`.

### Overall Flow

```text
Input Tokens
     ↓
Token Embeddings
     ↓
Positional Embeddings
     ↓
Transformer Blocks
     ↓
LayerNorm
     ↓
Output Layer
```

The model is trained autoregressively. It predicts the next token using previous tokens. This is the core idea behind GPT style language models.

## Cross Entropy Loss

To train the model, we need a number that says how wrong its predictions are. The targets are the input tokens shifted by one position, so every position learns to predict the token that comes after it.

Cross entropy loss is the average of −log(probability the model gave to the correct next token). Confident correct predictions give a loss near 0, and confident wrong ones give a large loss.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_cross_entropy_loss.svg" width="80%">
  </a>
</p>

## Training and Generation

Training repeats four steps for every batch: forward pass, compute the loss, backpropagate the gradients, and update the weights.

To generate text, the model predicts one token at a time and appends it to its input. **Greedy decoding** always picks the most likely token, while **temperature** and **top-k sampling** trade predictability for variety.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_training_and_generation.svg" width="80%">
  </a>
</p>

## Quantization

A trained model stores every weight as a 32-bit float, which takes 4 bytes per parameter. Quantization stores the weights with fewer bits, such as 8-bit or 4-bit integers, plus a small scale factor to convert them back:

$$\text{scale} = \frac{\max |w|}{127} \qquad q = \text{round}\left(\frac{w}{\text{scale}}\right) \qquad w \approx q \cdot \text{scale}$$

The model becomes 4x (int8) to 8x (int4) smaller, and faster on hardware with low-precision support, at the cost of a small rounding error. Using more scales, one per row or per small group of weights, protects against outlier weights and keeps 4-bit models accurate.

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_quantization.svg" width="80%">
  </a>
</p>

This is how large LLMs run on a single GPU or a laptop, using tools such as llama.cpp (GGUF), GPTQ, AWQ and bitsandbytes.

## Contributing

We welcome contributions! If you have improvements, new notebooks, or fixes to suggest:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/YourTopic`.
3. Add or update notebooks in the `notebooks/` folder.
4. Commit your changes: `git commit -m 'Add or update YourTopic notebook'`.
5. Push your branch: `git push origin feature/YourTopic`.
6. Open a pull request for review.

## License

This project is licensed under [MIT License](./LICENSE)

---

⭐️ If you find this repository helpful, please consider giving it a star!

Keywords: AI, Machine Learning, Deep Learning, PyTorch, Generative AI, LLMs, Transformers
