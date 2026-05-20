# Stage 4: Text Classification and Generation with RNN Models

This project implements text classification and text generation using recurrent neural network models.

## Models

For text classification, I implemented and compared:

- RNN
- LSTM
- GRU

For text generation, I implemented and compared:

- RNN
- LSTM
- GRU

## Text Classification

The classification task uses a train/test text dataset. The model reads text files, builds a vocabulary from the training set, converts each text into token IDs, and trains recurrent models for classification.

Best test accuracy:

| Model | Best Test Accuracy |
|---|---:|
| RNN | 86.33% |
| LSTM | 87.64% |
| GRU | 88.06% |

The GRU model achieved the best performance.

## Text Generation

The generation task uses a short joke dataset. Each joke is treated as an independent sequence. The model uses three starting words and generates the following words.

The optimized generation code includes:

- separate joke sequences
- `<eos>` end token
- punctuation tokenization
- RNN / LSTM / GRU comparison
- loss curve output
- generated examples saved to `generation_examples.txt`

## Files

- `rnn_classification.py`: text classification code
- `rnn_generation.py`: text generation code
- `results/`: loss curves, accuracy curves, and generated examples

## Requirements

```bash
pip install torch matplotlib tqdm