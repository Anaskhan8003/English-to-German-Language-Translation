# LinguaAI v2
### English-to-German Neural Machine Translation

LinguaAI v2 is an experimental neural machine translation project built from scratch using PyTorch.

It implements an Encoder-Decoder Transformer trained for English-to-German translation using the OPUS-100 dataset and SentencePiece BPE tokenization.

## Project Overview

- Task: English-to-German translation
- Architecture: Encoder-Decoder Transformer
- Framework: PyTorch
- Tokenizer: SentencePiece BPE
- Vocabulary size: 8,000
- Maximum sequence length: 128
- Training epochs completed: 6

## Model Architecture

| Component | Configuration |
|---|---:|
| Embedding dimension | 256 |
| Attention heads | 4 |
| Encoder layers | 3 |
| Decoder layers | 3 |
| Feed-forward dimension | 1,024 |
| Dropout | 0.1 |
| Vocabulary size | 8,000 |
| Maximum sequence length | 128 |

## Training Configuration

- Optimizer: AdamW
- Batch size: 32
- Learning rate: 0.0003
- Weight decay: 0.00001
- Gradient clipping: 1.0
- Loss: Cross Entropy
- Scheduler: ReduceLROnPlateau

## Training Results

Training was completed for 6 epochs. The model showed consistent improvement in both training and validation loss.

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 4.3346 | 3.6606 |
| 2 | 3.6454 | 3.3852 |
| 3 | 3.4627 | 3.2575 |
| 4 | 3.3619 | 3.1709 |
| 5 | 3.2938 | 3.1177 |
| 6 | 3.2429 | 3.0637 |

## Test Evaluation

The epoch 4 and epoch 6 checkpoints were evaluated on the same test set containing 1,976 examples.

| Metric | Epoch 4 | Epoch 6 |
|---|---:|---:|
| Test Loss | 3.1387 | 3.0372 |
| Token Accuracy | 40.42% | 41.97% |
| Sentence Accuracy | 1.57% | 1.57% |
| BLEU | 9.43 | 11.86 |
| chrF | 28.37 | 29.69 |

Epoch 6 showed improvement in test loss, token accuracy, BLEU, and chrF compared with epoch 4.

## Selected Checkpoint

The selected experimental checkpoint is:

`v2/checkpoints/continuation_epoch6/best_model.pth`

## Limitations

- Translation quality is still experimental and not production-ready.
- Some generated translations may be incomplete or grammatically incorrect.
- Repetitions and errors involving numbers or named entities may occur.
- Evaluation metrics should be interpreted cautiously because the test set was also used for checkpoint comparison and selection.

## Project Structure

```text
v2/
├── config.py
├── evaluate.py
├── evaluate_epoch_comparison.py
├── src/
│   ├── dataset.py
│   ├── trainer.py
│   └── inference.py
└── tokenizer/
    ├── linguaai_bpe.model
    └── linguaai_bpe.vocab
```

## Setup

Install dependencies:

```bash
pip install -r v2/requirements.txt
```

## Inference

The project includes a greedy-decoding inference pipeline. Configure the Translator with the model checkpoint and SentencePiece tokenizer paths, then call its translate() method.

Model checkpoints and datasets are stored locally and are not included in the Git repository.

## Future Improvements

- Train on a larger and cleaner parallel corpus.
- Implement beam search decoding.
- Improve translation quality and named-entity handling.
- Evaluate on an independent benchmark dataset.

## Author

**Anas Khan**

GitHub: https://github.com/Anaskhan8003
