"""Command-line settings for LiSA."""

import argparse
import math
import torch
from pathlib import Path


# (alpha, beta)
PRESETS = {
    "Ali-Display": (0.4, 0.9),
    "Epinions": (0.1, 0.8),
    "Amazon-Music": (0.2, 0.8),
    "Amazon-CPA": (0.1, 0.9),
    "Yelp2018": (2.0, 0.5),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate LiSA.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="GPU index, cuda:N, cuda or cpu (automatic by default)")

    # Data
    parser.add_argument("--data", default="Ali-Display", help="dataset folder under data/")

    # Model
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--alpha", type=float, help="sigmoid slope")
    parser.add_argument("--beta", type=float, help="residual gate")

    # Train
    parser.add_argument("--learning_rate", "--lr", type=float, default=0.1)
    parser.add_argument("--reg_lambda", "--reg", type=float, default=1e-4,
                        help="sampled embedding L2 coefficient")
    parser.add_argument("--max_epochs", "--epochs", type=int, default=2000)

    parser.add_argument("--show_loss_interval", type=int, default=1)

    # Validation and test
    parser.add_argument("--test_batch_size", "--eval-batch-size", type=int, default=1000)
    parser.add_argument("--valid_interval", type=int, default=1)
    parser.add_argument("--stopping_step", "--patience", type=int, default=100,
                        help="validation checks without improvement before stopping")
    args = parser.parse_args(argv)

    alpha, beta = PRESETS.get(args.data, (0.2, 0.8))
    if args.alpha is None:
        args.alpha = alpha
    if args.beta is None:
        args.beta = beta
    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.device.isdecimal():
        args.device = f"cuda:{args.device}"

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable, use --device cpu")
    args.device = torch.device(args.device)
    args.topks = [20]

    for key in ("show_loss_interval", "hidden_dim", "layers", "max_epochs", "test_batch_size",
                "valid_interval", "stopping_step"):
        if getattr(args, key) < 1:
            parser.error(f"--{key} must be positive")
    if not all(math.isfinite(x) for x in (args.alpha, args.beta, args.learning_rate, args.reg_lambda)):
        parser.error("model and optimizer parameters must be finite")
    if args.alpha <= 0 or not 0 <= args.beta <= 1:
        parser.error("expected alpha > 0 and 0 <= beta <= 1")
    if args.learning_rate <= 0 or args.reg_lambda < 0:
        parser.error("expected learning_rate > 0 and reg_lambda >= 0")
    return args


args = parse_args()
if args.seed != -1:
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True

path = Path(__file__).resolve().parents[1] / "data" / args.data
args.train_file = path / "train.txt"
args.valid_file = path / "valid.txt"
args.test_file = path / "test.txt"

print("Using", args.device)
print(f"seed: {args.seed}, data: {args.data}")
print(f"layers: {args.layers}, hidden dim: {args.hidden_dim}, alpha: {args.alpha}, beta: {args.beta}")
print(f"learning rate: {args.learning_rate}, reg_lambda: {args.reg_lambda}, max epochs: {args.max_epochs}")
