import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from ett import ETTTestWindows, LOOKBACK, REFERENCE_BATCH_SIZE
from models import UniPatchTLDAdapter

REPO_DIR = Path(__file__).resolve().parent
DATASETS = ("ETTh1", "ETTh2")
HORIZONS = (96, 192, 336, 720)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a TempoSteer checkpoint.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--horizon", required=True, type=int, choices=HORIZONS)
    parser.add_argument("--data-root", type=Path, default=REPO_DIR / "datasets" / "ETT-small")
    parser.add_argument("--batch-size", type=int, default=REFERENCE_BATCH_SIZE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def load_model(checkpoint, horizon):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    configs = SimpleNamespace(
        seq_len=LOOKBACK,
        pred_len=horizon,
        enc_in=7,
        d_model=768,
        llm_layers=4,
        period_len=24,
        decomp_kernel=25,
        token_num=24,
        token_dim=64,
        tld_hidden_dim=state["tld_adapter.stat_mlp.0.weight"].shape[0],
    )
    model = UniPatchTLDAdapter(configs)
    frozen_gpt2_keys = {
        key for key in model.state_dict()
        if key.startswith("gpt2.") and ".ln_" not in key
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != frozen_gpt2_keys or unexpected:
        raise ValueError(f"Incompatible checkpoint: {checkpoint.name}")
    return model.eval()


@torch.inference_mode()
def evaluate(model, loader, device):
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    for inputs, targets in loader:
        error = model(inputs.to(device)) - targets.to(device)
        squared_error += error.square().sum(dtype=torch.float64).item()
        absolute_error += error.abs().sum(dtype=torch.float64).item()
        count += error.numel()
    return squared_error / count, absolute_error / count


def main():
    args = parse_args()
    device = torch.device(args.device)
    data_path = args.data_root / f"{args.dataset}.csv"
    if not data_path.is_file():
        raise SystemExit(f"Dataset CSV not found: {data_path}")

    checkpoint = REPO_DIR / "checkpoints" / f"TempoSteer_{args.dataset}_{args.horizon}.pth"
    dataset = ETTTestWindows(data_path, args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_model(checkpoint, args.horizon).to(device)
    mse, mae = evaluate(model, loader, device)
    print(f"{args.dataset}, horizon {args.horizon}, {len(dataset)} test windows")
    print(f"MSE: {mse:.6f}   MAE: {mae:.6f}")


if __name__ == "__main__":
    main()
