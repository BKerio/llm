<p align="center">
  <a href="https://www.linkedin.com/in/analyticalrohit" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/linkedin-%230077B5.svg?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn">
  </a>
  <a href="https://awesomeneuron.substack.com/" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/Substack-%23006f5c.svg?style=for-the-badge&logo=substack&logoColor=FF6719" alt="Substack">
  </a>
   <a href="https://x.com/_rohit_tiwari_" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/X-%23000000.svg?style=for-the-badge&logo=X&logoColor=white" alt="X">
  </a>
     <a href="https://www.youtube.com/@awesomeneuron?sub_confirmation=1" style="text-decoration:none;">
    <img src="https://img.shields.io/badge/YouTube-%23FF0000.svg?style=for-the-badge&logo=YouTube&logoColor=white" alt="Youtube">
  </a>
     <a href="https://topmate.io/analyticalrohit" style="text-decoration:none;">
    <img src="https://raw.githubusercontent.com/analyticalrohit/analyticalrohit/refs/heads/main/assets/topmate_logo.png" alt="Topmate">
  </a>
</p>

# LLMs from Scratch

## Overview
This repository is a hands on guide to building a ChatGPT like LLM in PyTorch. It breaks the architecture into simple parts and explains each one step by step.

## LLM Architecture

Let us have a birds eye view of the Generative Pretrained Transformer (GPT) like LLM architecture.

Example: *Every moment is a beginning*

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_birds_eye_view.gif" >
  </a>
</p>


LLMs work by predicting one word or token at a time. LLMs generate text iteratively. Each predicted word token is appended to the previous input to form the context for the next prediction.

Inside the model, token and positional embeddings flow through a stack of transformer blocks:

<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="./assets/llms_transformer_block.svg" width="600">
  </a>
</p>

The editable Excalidraw sources for all diagrams are in [assets/excalidraw/](./assets/excalidraw/). Open any `.excalidraw` file at [excalidraw.com](https://excalidraw.com/) to edit or re-export it.

## Contents

- [Tokenization](./notebooks/README.md#tokenization)
- [Token Embeddings](./notebooks/README.md#token-embeddings)
- [Positional Embeddings](./notebooks/README.md#positional-embeddings)
- [Self Attention Mechanism](./notebooks/README.md#self-attention-mechanism)
- [Multi-Head Self Attention](./notebooks/README.md#multi-head-self-attention)
- [FeedForward Neural Networks](./notebooks/README.md#feedforward-neural-networks)
- [Residual Connections](./notebooks/README.md#residual-connections)
- [Layer Normalization](./notebooks/README.md#layer-normalization)
- [Transformer Block](./notebooks/README.md#transformer-block)
- [Cross Entropy Loss](./notebooks/README.md#cross-entropy-loss)
- [Training and Generation](./notebooks/README.md#training-and-generation)

## Code Notebook

Dive into the hands-on examples for each LLM component using interactive Jupyter notebooks.

| Topic                     | Code |
|---------------------------|------|
| Tokenization              | [01_tokenization.ipynb](./notebooks/01_tokenization.ipynb) |
| Token Embeddings          | [02_token_embeddings.ipynb](./notebooks/02_token_embeddings.ipynb) |
| Positional Embeddings     | [03_positional_embeddings.ipynb](./notebooks/03_positional_embeddings.ipynb) |
| Self Attention Mechanism  | [04_self_attention.ipynb](./notebooks/04_self_attention.ipynb) |
| Multi-Head Self Attention | [05_multi_head_attention.ipynb](./notebooks/05_multi_head_attention.ipynb) |
| FeedForward Neural Networks| [06_feedforward.ipynb](./notebooks/06_feedforward.ipynb) |
| Residual Connections      | [07_residual_connections.ipynb](./notebooks/07_residual_connections.ipynb) |
| Layer Normalization       | [08_layer_normalization.ipynb](./notebooks/08_layer_normalization.ipynb) |
| Transformer Block         | [09_transformer_block.ipynb](./notebooks/09_transformer_block.ipynb) |
| Cross Entropy Loss        | [10_cross_entropy_loss.ipynb](./notebooks/10_cross_entropy_loss.ipynb) |
| Training and Generation   | [11_training_and_generation.ipynb](./notebooks/11_training_and_generation.ipynb) |

## Install Dependencies
```
pip install -r requirements.txt
```
If you're installing torch with CUDA support, make sure to use the correct installation command from [PyTorch's official website](https://pytorch.org/get-started/locally/), as some versions require a specific installation method.

## Blog Post

Read the full breakdown and insights in the accompanying blogs.

- [A Visual Guide to LLMs (Part 1): Text to Numbers: Tokenization and Embeddings](https://awesomeneuron.substack.com/p/a-visual-guide-to-llms-part-1)
- A Visual Guide to LLMs (Part 2): Inside the Transformer Architecture

## Newsletter
<div style="text-align: left;">
📌 Join 10,000+ ML enthusiasts and professionals from 150+ countries.<br>
✅ Learn AI for FREE with visuals, easy-to-follow insights.<br>
✅ Get cutting-edge topics like GenAI, RAGs, and LLMs in your inbox every week.
</div>
<br>
<div align="center">

[![Subscribe to AwesomeNeuron Newsletter](https://raw.githubusercontent.com/analyticalrohit/analyticalrohit/5ab83e498b11eefe57c91bc4f4cac10414276920/assets/subscribe_button.svg)](https://awesomeneuron.substack.com/)

</div>
<div style="text-align: left;">
    <a href="https://awesomeneuron.substack.com/">
        <img src="https://raw.githubusercontent.com/analyticalrohit/analyticalrohit/refs/heads/main/assets/awesomeneuron_logo.png" alt="AwesomeNeuron Newsletter">
</div>
<p align="center">
  <a href="https://awesomeneuron.substack.com/">
    <img src="https://raw.githubusercontent.com/analyticalrohit/analyticalrohit/refs/heads/main/assets/awesomeneuron_blog.gif" alt="AwesomeNeuron Newsletter">
  </a>
</p>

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

[![Star History Chart](https://api.star-history.com/svg?repos=analyticalrohit/llms-from-scratch&type=date&legend=top-left)](https://www.star-history.com/#analyticalrohit/llms-from-scratch&type=date&legend=top-left)

Keywords: AI, Machine Learning, Deep Learning, PyTorch, Generative AI, LLMs, Transformers