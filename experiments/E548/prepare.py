"""Download a fixed Japanese Wikipedia subset and create reusable token packs."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import requests
import sentencepiece as spm


ROOT = Path(__file__).resolve().parents[2]
SPACE = re.compile(r"\s+")


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(source, target):
    for attempt in range(4):
        try:
            with requests.get(source, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                with target.open("wb") as f:
                    for chunk in response.iter_content(2**20):
                        f.write(chunk)
            return
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def articles(plan, scratch, used_shards):
    seen = set()
    cfg = plan["data"]
    base = f'https://huggingface.co/datasets/{cfg["id"]}/resolve/{cfg["revision"]}/{cfg["subset"]}'
    for index in cfg["shards"]:
        name = f'train-{index:05d}-of-{cfg["shard_count"]:05d}.parquet'
        local = scratch / name
        if not local.is_file():
            download(base + "/" + name, local)
        used_shards.append({"file": name, "sha256": hash_file(local)})
        print("source", name, flush=True)
        source = pq.ParquetFile(local)
        for batch in source.iter_batches(batch_size=512, columns=["id", "url", "text"]):
            for row in batch.to_pylist():
                text = SPACE.sub(" ", unicodedata.normalize("NFC", row["text"])).strip()
                if not cfg["min_chars"] <= len(text) <= cfg["max_chars"]:
                    continue
                key = hashlib.sha256(text.encode("utf-8")).digest()
                if key in seen:
                    continue
                seen.add(key)
                fold = int.from_bytes(key[:8], "big") % 100
                split = "train" if fold < cfg["train_percent"] else (
                    "validation" if fold < cfg["train_percent"] + cfg["validation_percent"] else "test")
                yield split, row["id"], row["url"], key.hex(), text
        source.close()
        local.unlink()


class Packer:
    def __init__(self, output, context, eos, target, seen):
        self.output = output
        self.context, self.eos, self.target = context, eos, target
        self.rows, self.tokens, self.duplicates = 0, 0, 0
        self.tail = []
        self.seen = seen

    def push(self, tokens):
        data = self.tail + tokens + [self.eos]
        offset = 0
        while self.tokens < self.target and offset + self.context < len(data):
            row = np.asarray(data[offset:offset + self.context + 1], dtype="<u2")
            offset += self.context
            key = hashlib.sha256(row).digest()
            if key in self.seen:
                self.duplicates += 1
                continue
            self.seen.add(key)
            self.output.write(row.tobytes())
            self.rows += 1
            self.tokens += int((row[:-1] != self.eos).sum())
        self.tail = data[offset:] if self.tokens < self.target else []


def json_lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def prepare(plan, scratch, target):
    cfg = plan["data"]
    context, vocab = plan["model"]["context"], plan["model"]["vocab"]
    staged = scratch / "output"
    staged.mkdir()
    seen_packs = set()
    used_shards = []
    iterator = articles(plan, scratch, used_shards)
    count = 0
    spool = scratch / "sample.jsonl"
    with spool.open("w") as sample, (scratch / "subword.txt").open("w") as sentences:
        for row in iterator:
            sample.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row[0] == "train":
                sentences.write(row[-1] + "\n")
                count += 1
            if count == cfg["tokenizer_train_documents"]:
                break
    if count != cfg["tokenizer_train_documents"]:
        raise RuntimeError("Insufficient tokenizer training documents")
    spm.SentencePieceTrainer.train(input=str(scratch / "subword.txt"), model_prefix=str(staged / "tokenizer"),
                                   vocab_size=vocab, model_type="bpe", character_coverage=0.9995,
                                   normalization_rule_name="identity", byte_fallback=True,
                                   shuffle_input_sentence=False, num_threads=1, max_sentence_length=400000,
                                   bos_id=-1, eos_id=1, unk_id=0, pad_id=-1, minloglevel=1)
    tokenizer = spm.SentencePieceProcessor(model_file=str(staged / "tokenizer.model"))
    outputs = {s: (staged / f"{s}.bin").open("wb") for s in cfg["tokens"]}
    packers = {s: Packer(outputs[s], context, tokenizer.eos_id(), n, seen_packs) for s, n in cfg["tokens"].items()}
    documents = dict.fromkeys(packers, 0)
    checkpoint = 0
    try:
        with (staged / "sources.jsonl").open("w") as origins:
            for split, doc_id, url, digest, text in itertools.chain(json_lines(spool), iterator):
                pk = packers[split]
                if pk.tokens >= pk.target:
                    continue
                pk.push(tokenizer.encode(text, out_type=int))
                documents[split] += 1
                origins.write(json.dumps({"split": split, "id": doc_id, "url": url, "sha256": digest}) + "\n")
                if packers["train"].tokens >= checkpoint:
                    print("valid prediction tokens", {k: p.tokens for k, p in packers.items()}, flush=True)
                    checkpoint += 5_000_000
                if all(p.tokens >= p.target for p in packers.values()):
                    break
    finally:
        for output in outputs.values():
            output.close()
    if any(p.tokens < p.target for p in packers.values()):
        raise RuntimeError(f"Data target not reached: {[(s,p.tokens) for s,p in packers.items()]}")
    manifest = {"source": cfg, "context": context, "vocab": tokenizer.vocab_size(), "eos": tokenizer.eos_id(),
                "shards_used": used_shards, "sentencepiece": spm.__version__,
                "packing": "Stride context with one lookahead token; causal attention can cross EOS; mask EOS-to-next loss",
                "normalization": "NFC; collapse whitespace; filter by normalized character count",
                "splits": {k: {"documents": documents[k], "sequences": p.rows, "valid_tokens": p.tokens,
                               "identical_pack_rejections": p.duplicates} for k, p in packers.items()},
                "files": {p.name: hash_file(p) for p in sorted(staged.iterdir())}}
    target.mkdir(parents=True, exist_ok=False)
    for source in staged.iterdir():
        dest = target / source.name
        with source.open("rb") as i, dest.open("xb") as o:
            shutil.copyfileobj(i, o, length=2**20)
        if hash_file(dest) != manifest["files"][source.name]:
            raise IOError(f"Drive verification failed: {dest}")
    with (target / "manifest.json").open("x") as saved:
        json.dump(manifest, saved, ensure_ascii=False, indent=2)
    print(target / "manifest.json", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    options = cli.parse_args()
    plan = json.loads((ROOT / "configs/experiments/E548.json").read_text())
    destination = options.drive / "data" / plan["data"]["version"]
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix="e548-data-") as folder:
        prepare(plan, Path(folder), destination)
