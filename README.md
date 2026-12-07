# Neural Encoding and Decoding

This project examines whether neural firing rates and experimental conditions can predict a rhesus macaque's choice between two targets (T1 or T2). It uses Seaborn's `dots` dataset, focusing on stimulus-aligned (`dots`) observations.

The notebook explores the data and compares logistic regression with a multilayer perceptron. It evaluates performance overall and separately before and after 200 ms, when choice-related neural activity becomes more distinguishable.

## Video: [Neural Decoding Video](https://docs.google.com/videos/d/14kfFGk_bYhFPzj51B0R2BjojN12VtP4h8EU9qJN_oFQ/play?usp=sharing)

## Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open and run `neural_decoding.ipynb` in Jupyter. The notebook loads the `dots` dataset through Seaborn. `eval.py` contains the helper used to compare model accuracy and log loss.
