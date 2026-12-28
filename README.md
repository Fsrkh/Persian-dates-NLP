# Persian date normalization

How can a model recognize that different Persian expressions refer to the same calendar date? This experiment uses an LSTM encoder–decoder to map informal written dates to a numeric Solar Hijri date.

| Persian expression | Normalized date |
| --- | --- |
| یک فروردین ۱۴۰۰ | `1400/01/01` |
| اول فروردین ماه ۱۴۰۰ | `1400/01/01` |
| دهم اردیبهشت هزار و چهارصد | `1400/02/10` |

[Explore the data](dates.csv) · [Read the notebook](date_translation.ipynb) · [Open in Colab](https://colab.research.google.com/github/Fsrkh/Persian-dates-NLP/blob/main/date_translation.ipynb)

## Data

The CSV contains **761 distinct formal dates** and 4,357 nonempty example fields. Some expressions appear more than once. Removing identical expression–date pairs leaves 3,619 distinct pairs. Each row has a formal date followed by five or nine variants, including dates with Persian digits and dates written entirely in words.

## Experiment

The notebook joins the variants for each row into a single input, creates a random training and validation split, and uses Keras text vectorization. The encoder passes its hidden and cell states to the decoder. Both use 128 LSTM units and 64-dimensional embeddings.

To inspect the stored training run, open the notebook on GitHub. To run it in Colab, upload `dates.csv` to the runtime working directory and execute the cells in order. The notebook installs TensorFlow Text. The random split can change between runs.

## What the metric measures

The saved token accuracy reaches 1.0, but that score does **not** measure exact date predictions. The default tokenizer treats each formatted date as a single token after stripping punctuation. Shifting that token out of the decoder target leaves padding. A model can score well by emitting padding alone.

A useful follow-up would train on individual expressions, keep all variants of a given date in the same split, fit the vocabulary only on training examples and decode one character at a time with explicit start and end markers. The evaluation should compare the entire predicted `YYYY/MM/DD` string against the reference.
