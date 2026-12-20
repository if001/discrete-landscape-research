import json

import torch

from landscape.baseline import evaluate, token_loss


def train_reference(model, config, datasets, directory, batch_seed):
    batch_size = config["batch_size"]
    steps = config["steps"]
    milestones = sorted({0, steps // 2, steps})
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batch_rng = torch.Generator().manual_seed(batch_seed)
    train = datasets["train"]
    context = train.shape[1] - 1
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir()
    validation = {}
    tokens = 0

    with (directory / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(steps + 1):
            metrics = {"step": step, "training_tokens": tokens}
            if step:
                indices = torch.randint(len(train), (batch_size,), generator=batch_rng)
                batch = train[indices.to(train.device)]
                optimizer.zero_grad(set_to_none=True)
                loss = token_loss(model, batch)
                loss.backward()
                optimizer.step()
                tokens += batch_size * context
                metrics.update(train_loss=loss.item(), training_tokens=tokens)

            if step in milestones:
                validation[step] = evaluate(model, datasets["validation"], batch_size)
                metrics["validation_loss"] = validation[step]
                torch.save({"step": step, "model": model.state_dict()}, checkpoints / f"step-{step}.pt")
            print(json.dumps(metrics, allow_nan=False), file=log)
    return milestones, validation, tokens
