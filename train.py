"""Train a small causal Transformer on CPU, or sample from its saved weights."""
import argparse
import json
import string
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# The boundary marker starts and ends names. -100 is used only for ignored targets.
ALPHABET = "." + string.ascii_lowercase
CONTEXT = 16
WIDTH = 48
STEPS = 1000


class NameModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(len(ALPHABET), WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.block = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0, batch_first=True)
        self.head = nn.Linear(WIDTH, len(ALPHABET))
        self.register_buffer("mask", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1))

    def forward(self, tokens):
        length = tokens.size(1)
        hidden = self.letters(tokens) + self.positions(torch.arange(length))
        hidden = self.block(hidden, src_mask=self.mask[:length, :length])
        return self.head(hidden)


def dataset(label):
    names = Path(f"data/{label}.txt").read_text().splitlines()
    inputs = torch.zeros(len(names), CONTEXT, dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    for i, name in enumerate(names):
        ids = [ALPHABET.index(c) for c in name]
        inputs[i, :len(ids) + 1] = torch.tensor([0] + ids)
        targets[i, :len(ids) + 1] = torch.tensor(ids + [0])
    return inputs, targets


def loss(model, x, y, reduction="mean"):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction=reduction)


@torch.no_grad()
def evaluate(model, data):
    inputs, targets = data
    total = sum(loss(model, x, y, "sum").item()
                for x, y in zip(inputs.split(256), targets.split(256)))
    return total / (targets != -100).sum().item()


@torch.no_grad()
def sample(model):
    torch.manual_seed(27)
    names = []
    for _ in range(8):
        prefix = [0]
        for _ in range(CONTEXT):
            logits = model(torch.tensor([prefix]))[0, -1]
            letter = torch.multinomial(logits.softmax(0), 1).item()
            if letter == 0:
                break
            prefix.append(letter)
        names.append("".join(ALPHABET[i] for i in prefix[1:]))
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="load slim.pt and print eight samples")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2024)
    model = NameModel()
    if args.sample:
        model.load_state_dict(torch.load("slim.pt", map_location="cpu", weights_only=True))
        print(sample(model.eval()))
        return

    train, heldout = dataset("train"), dataset("heldout")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.perf_counter()
    for _ in range(STEPS):
        rows = torch.randint(len(train[0]), (64,))
        optimizer.zero_grad()
        loss(model, train[0][rows], train[1][rows]).backward()
        optimizer.step()
    elapsed = time.perf_counter() - start
    model.eval()
    results = dict(parameters=sum(p.numel() for p in model.parameters()), steps=STEPS,
                   training_seconds=elapsed, train_loss=evaluate(model, train),
                   heldout_loss=evaluate(model, heldout), examples=sample(model))
    torch.save(model.state_dict(), "slim.pt")
    report = json.dumps(results, indent=2)
    Path("results.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
