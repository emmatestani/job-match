# 💼 Job Match

A Streamlit app that takes a list of job skills and recommends the best-fit job position.

| Find my job | Explore the dataset | Evaluate |
|---|---|---|
| ![Find my job](docs/find-my-job.png) | ![Explore](docs/explore.png) | ![Evaluate](docs/evaluate.png) |

## Quick start

Requires Python 3.10 to 3.13 (I used 3.12).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the model (~90 MB) and the dataset, which are cached afterwards.
To score the model without the interface, run `python evaluate.py`.

## The model

**sentence-transformers/all-MiniLM-L6-v2**: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

all-MiniLM-L6-v2 is a sentence-embedding model from the sentence-transformers library. It reads a piece of text and turns it into a list of 384 numbers (a vector) so that texts with similar meanings end up with similar numbers. It is a small version of Microsoft's MiniLM, fine-tuned on over a billion pairs of related sentences, and it has about 22 million parameters (roughly 90 MB). I chose it because comparing lists of skills is a similarity problem rather than a classification problem. 

## The data

**keerthanshetty/resume-skill-extractor-dataset**: https://huggingface.co/datasets/keerthanshetty/resume-skill-extractor-dataset

[WRITE YOUR OWN: what the dataset contains, how many rows, which roles dominate, and where
the labels came from.]

## How it works

[WRITE YOUR OWN: 4 to 6 sentences on how a list of skills becomes a recommended position.]

## How I built it

[WRITE YOUR OWN: your real steps and the problems you hit.]

## Results

[PASTE YOUR NUMBERS from python evaluate.py and explain them.]

## Limitations

[WRITE YOUR OWN: what the app gets wrong or cannot do.]

## The app

[WRITE YOUR OWN: one sentence on each of the three tabs.]

## Project layout

```
app.py            Streamlit interface (3 tabs)
matcher.py        Loading, matching and evaluation logic
evaluate.py       Evaluation without the interface
requirements.txt  Dependencies
docs/             Screenshots used in this README
```

## References

- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT.* https://arxiv.org/abs/1908.10084
- Model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Dataset: https://huggingface.co/datasets/keerthanshetty/resume-skill-extractor-dataset