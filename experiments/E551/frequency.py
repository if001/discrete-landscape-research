"""Fit unigram and bigram counts on train and score the fixed validation mask."""

import math

import numpy as np


def tokens(rows, eos):
    mask = rows[:, :-1] != eos
    return rows[:, :-1][mask].astype(np.int64), rows[:, 1:][mask].astype(np.int64)


def references(packs, alpha):
    vocab, eos = packs.manifest["vocab"], packs.manifest["eos"]
    val_x, val_y = tokens(packs.split("validation"), eos)
    codes, positions = np.unique(val_x * vocab + val_y, return_inverse=True)
    next_count = np.zeros(vocab, dtype=np.int64)
    context_count = np.zeros_like(next_count)
    pair_count = np.zeros(len(codes), dtype=np.int64)
    train = packs.split("train")
    for start in range(0, len(train), 4096):
        x, y = tokens(train[start:start + 4096], eos)
        next_count += np.bincount(y, minlength=vocab)
        context_count += np.bincount(x, minlength=vocab)
        keys = x * vocab + y
        index = np.searchsorted(codes, keys).clip(max=len(codes) - 1)
        matched = index[codes[index] == keys]
        pair_count += np.bincount(matched, minlength=len(codes))
    unigram = (next_count[val_y] + alpha) / (next_count.sum() + alpha * vocab)
    bigram = (pair_count[positions] + alpha) / (context_count[val_x] + alpha * vocab)
    result = {"train_tokens": int(next_count.sum()), "validation_tokens": len(val_x), "alpha": alpha}
    for name, probabilities in (("unigram", unigram), ("bigram", bigram)):
        nll = -float(np.log(probabilities).mean())
        result[name] = {"nll": nll, "ppl": math.exp(nll)}
    return result
