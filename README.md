# Building LLM

A fifteen-version educational project that constructs a small language model step by step, from adjacent-character counts and trainable next-token predictions to a decoder-only Transformer with BPE tokenization, parallel attention heads and response-masked fine-tuning.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/building-llm)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/building-llm) · [GitHub repository](https://github.com/lucalullo/building-llm) · [Technical report](project-report.pdf)

[![Project roadmap and architecture](project-infographic.png)](project-infographic.png)

## Overview

The series emphasizes the transition from probability estimation to trainable context representations, recurrence, attention, causal decoding and a reproducible training workflow. The early experiments use a tiny character corpus. V11 introduces a limited WikiText-103 Raw v1 subset, and V14-V15 add a small Dolly instruction subset. These are learning systems, not production-scale LLMs.

## Current capabilities

- Build statistical and neural next-character models; introduce validation and automatic differentiation.
- Learn context embeddings, recurrent hidden states and GRU gates.
- Implement attention, causal masking, residual connections, normalization and stacked decoder blocks.
- Train a BPE tokenizer on the training text and resume training with best-checkpoint selection.
- Evaluate cross-entropy, perplexity and top-k token accuracy; control autoregressive sampling and fine-tune on response targets.
- Split the final attention projection into two parallel eight-dimensional heads.

## Architecture

The final version is summarized below.

```text
BPE tokens (vocab 2,048; context 16)
    → token + position embeddings (width 8)
    → causal decoder block × 2
        Q/K/V projections (width 16)
        → [head 1 (8) | head 2 (8)] in parallel
        → concatenate → output projection (width 8)
        → residual / normalization / feed-forward transformations
    → next-token logits → controlled generation
Base training → validation-selected checkpoint → response-masked instruction tuning
```

## Version guide

The sequence is organized by version. Each original export has its own detailed report and visual explanation.

| Version | Focus | Notebook | Report | Infographic |
| --- | --- | --- | --- | --- |
| V01 | **Character statistical model** - Build a character-level language model from adjacent transition counts in standard Python. | [Notebook](v01-character-model/building-llm.ipynb) | [PDF](v01-character-model/version-report.pdf) | [PNG](v01-character-model/version-infographic.png) |
| V02 | **NumPy neural model** - Replace transition counts with a trainable next-character weight matrix. | [Notebook](v02-numpy-neural-model/building-llm.ipynb) | [PDF](v02-numpy-neural-model/version-report.pdf) | [PNG](v02-numpy-neural-model/version-infographic.png) |
| V03 | **Training foundations** - Introduce reproducible training and validation workflows without changing the one-character architecture. | [Notebook](v03-training-foundations/building-llm.ipynb) | [PDF](v03-training-foundations/version-report.pdf) | [PNG](v03-training-foundations/version-infographic.png) |
| V04 | **TensorFlow introduction** - Move the neural model into TensorFlow while retaining its small task and architecture. | [Notebook](v04-tensorflow-introduction/building-llm.ipynb) | [PDF](v04-tensorflow-introduction/version-report.pdf) | [PNG](v04-tensorflow-introduction/version-infographic.png) |
| V05 | **Embeddings and context** - Learn character embeddings and use a four-character context instead of a single preceding character. | [Notebook](v05-embeddings-context/building-llm.ipynb) | [PDF](v05-embeddings-context/version-report.pdf) | [PNG](v05-embeddings-context/version-infographic.png) |
| V06 | **Recurrent language model** - Process the context sequentially using a tanh recurrent hidden state. | [Notebook](v06-recurrent-language-model/building-llm.ipynb) | [PDF](v06-recurrent-language-model/version-report.pdf) | [PNG](v06-recurrent-language-model/version-infographic.png) |
| V07 | **GRU language model** - Replace the plain tanh recurrence with gated recurrent updates. | [Notebook](v07-gru-language-model/building-llm.ipynb) | [PDF](v07-gru-language-model/version-report.pdf) | [PNG](v07-gru-language-model/version-infographic.png) |
| V08 | **Attention** - Use scaled dot-product attention to combine positions in a fixed context. | [Notebook](v08-attention/building-llm.ipynb) | [PDF](v08-attention/version-report.pdf) | [PNG](v08-attention/version-infographic.png) |
| V09 | **Transformer block** - Build a causal self-attention block with position-wise targets and residual transformations. | [Notebook](v09-transformer-block/building-llm.ipynb) | [PDF](v09-transformer-block/version-report.pdf) | [PNG](v09-transformer-block/version-infographic.png) |
| V10 | **Decoder-only Transformer** - Stack two reusable causal Transformer blocks into a small decoder-only model. | [Notebook](v10-decoder-only-transformer/building-llm.ipynb) | [PDF](v10-decoder-only-transformer/version-report.pdf) | [PNG](v10-decoder-only-transformer/version-infographic.png) |
| V11 | **Subword tokenization and public data** - Move from the toy character corpus to a separate train, validation and test subset of WikiText-103 Raw v1. | [Notebook](v11-subword-tokenization-and-public-dataset/building-llm.ipynb) | [PDF](v11-subword-tokenization-and-public-dataset/version-report.pdf) | [PNG](v11-subword-tokenization-and-public-dataset/version-infographic.png) |
| V12 | **Training pipeline and checkpoints** - Introduce resumable training and best-checkpoint selection by validation loss. | [Notebook](v12-training-pipeline-and-checkpoints/building-llm.ipynb) | [PDF](v12-training-pipeline-and-checkpoints/version-report.pdf) | [PNG](v12-training-pipeline-and-checkpoints/version-infographic.png) |
| V13 | **Evaluation and controlled generation** - Expand held-out evaluation and expose controllable next-token sampling. | [Notebook](v13-evaluation-and-controlled-generation/building-llm.ipynb) | [PDF](v13-evaluation-and-controlled-generation/version-report.pdf) | [PNG](v13-evaluation-and-controlled-generation/version-infographic.png) |
| V14 | **Instruction tuning** - Fine-tune a restored subword model on a small response-focused Dolly 15K subset. | [Notebook](v14-instruction-tuning/building-llm.ipynb) | [PDF](v14-instruction-tuning/version-report.pdf) | [PNG](v14-instruction-tuning/version-infographic.png) |
| V15 | **Multi-head Transformer capstone** - Replace single-head attention with two heads while retaining the educational training and instruction pipeline. | [Notebook](v15-multi-head-transformer-capstone/building-llm.ipynb) | [PDF](v15-multi-head-transformer-capstone/version-report.pdf) | [PNG](v15-multi-head-transformer-capstone/version-infographic.png) |

## Observed results

V15 contains **34,496 trainable parameters**. Its saved base test perplexity is 163.701 (top-1 token accuracy 9.86%, top-5 24.01%); instruction test perplexity is 178.082 on the separate response-masked objective. Different tokenizations, datasets and objectives prevent direct cross-stage loss comparisons. These metrics do not establish instruction-following quality.

## Getting started

### Requirements

Python 3 and Jupyter. V01 uses the standard library, V02-V03 use NumPy, V04 onward adds TensorFlow, and V11-V15 also use pandas and Hugging Face Tokenizers. Use notebook-specific setup instructions for the training environment.

Install the main dependencies in a suitable Python environment if running locally. The requirements are indicative, not a version lock.

```bash
pip install jupyter numpy tensorflow pandas tokenizers
```

### Data and execution

V01-V10 use the corpus embedded in the notebooks. V11 onward uses [WikiText-103 Raw v1](https://www.kaggle.com/datasets/lucalullo/wiki-text-103-raw-v1); V14-V15 also use [Dolly 15K](https://www.kaggle.com/datasets/lucalullo/databricks-dolly-15k-official-dataset-mirror). Attach the corresponding inputs and follow the checkpoint instructions. Neither dataset is redistributed here.

For the hosted environment, open the Kaggle notebook linked above and attach any required inputs. For local study, clone or download the repository and start Jupyter in the project directory:

```bash
jupyter notebook
```

For example, open:

```text
v15-multi-head-transformer-capstone/building-llm.ipynb
```

Read the cells in order. If local paths, dependencies or runtime settings need adjustment for execution, work on a separate copy of the notebook; keep the original export intact.

## Repository structure

The structure below follows the standardized project files. Each version folder keeps the original notebook filename unchanged.

```text
building-llm/
├── README.md
├── project-report.pdf
├── project-infographic.png
├── v01-character-model/
│   ├── building-llm.ipynb
│   ├── version-report.pdf
│   └── version-infographic.png
├── ...
└── v15-multi-head-transformer-capstone/
    ├── building-llm.ipynb
    ├── version-report.pdf
    └── version-infographic.png
```

## Documentation

- [Project report](project-report.pdf) - technical explanation, evidence and interpretation.
- [Project infographic](project-infographic.png) - visual overview of the series.
- Version-specific reports and infographics are linked individually in the version guide.
- Reports and figures interpret the original saved outputs. Cell references use one-based notebook positions, including Markdown cells. The local export is the exact archived version; the Kaggle series link may show a newer revision.

## Limitations

- In V05 through V10, the random split follows the creation of overlapping windows. Training and validation windows can share text, so validation loss does not measure performance on a separate corpus.
- In V14 and V15, some response windows can omit the question. The reported metrics score the response tokens included in each window.
- Toy character data and selected public-data subsets limit generalization and training scale.
- The character and subword objectives, and the base and response-masked objectives, are not directly comparable.
- The final saved run does not isolate the effect of adding attention heads from other training differences.
- Perplexity and token accuracy are not reliable measurements of reasoning, coherence or instruction-following.

## Project status

The educational roadmap concludes at V15 with the multi-head causal Transformer capstone. The supplied Kaggle notebook exports are preserved byte-for-byte; code, metadata and outputs have not been edited or rerun.

## Related projects

- [Building LLM Technologies](https://github.com/lucalullo/building-llm-technologies)
- [Neuralese Textual vs. Latent Reasoning](https://github.com/lucalullo/neuralese-textual-vs-latent-reasoning)

## License

This project is licensed under the [MIT License](LICENSE). Third-party datasets, models and dependencies remain subject to their own terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
