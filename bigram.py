"""Count adjacent symbols in training names and score the held-out names."""
import torch

from train import ALPHABET, dataset


def observed_pairs(split):
    inputs, targets = dataset(split)
    observed = targets != -100
    return inputs[observed], targets[observed]


def main():
    torch.set_num_threads(1)
    size = len(ALPHABET)
    previous, following = observed_pairs("train")
    counts = torch.bincount(previous * size + following, minlength=size * size)
    counts = counts.reshape(size, size).double() + 1  # Add one to each possible pair.
    probabilities = counts / counts.sum(dim=1, keepdim=True)
    previous, following = observed_pairs("heldout")
    loss = -probabilities[previous, following].log().mean()
    print(f"Held-out bigram loss: {loss.item():.4f} nats per target ({len(following):,} targets)")


if __name__ == "__main__":
    main()
