import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

LOOKBACK = 512
TRAIN_END = 12 * 30 * 24
TEST_START = TRAIN_END + 4 * 30 * 24
TEST_END = TEST_START + 4 * 30 * 24
REFERENCE_BATCH_SIZE = 256


class ETTTestWindows(Dataset):
    """Standardized, multivariate hourly ETT test windows."""

    def __init__(self, csv_path, horizon):
        values = pd.read_csv(csv_path).drop(columns="date").to_numpy()
        if values.shape[0] < TEST_END or values.shape[1] != 7:
            raise ValueError(f"Expected a complete, seven-channel ETT CSV: {csv_path}")

        scaler = StandardScaler().fit(values[:TRAIN_END])
        test_values = values[TEST_START - LOOKBACK:TEST_END]
        self.values = torch.from_numpy(scaler.transform(test_values)).float()
        self.horizon = horizon

        windows = len(self.values) - LOOKBACK - horizon + 1
        # Keep the same test subset when the inference batch size changes.
        self.window_count = windows - windows % REFERENCE_BATCH_SIZE

    def __len__(self):
        return self.window_count

    def __getitem__(self, index):
        forecast_start = index + LOOKBACK
        forecast_end = forecast_start + self.horizon
        return self.values[index:forecast_start], self.values[forecast_start:forecast_end]
