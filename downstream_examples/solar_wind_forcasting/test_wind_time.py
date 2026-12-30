"""Standalone pytest cases to run inside the solar wind example after patching.

Copy into downstream_examples/solar_wind_forcasting/test_wind_time.py in a
disposable checkout. Run pytest on that file with the repository in PYTHONPATH.
"""
import logging
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
import torch
from dataset import WindSpeedDSDataset
from finetune import custom_collate_fn
from infer import infer_single_sample


def sample(tmp_path, offset):
    t = pd.Timestamp("2020-01-01")
    times = pd.date_range(t, periods=3, freq="h")
    inputs = tmp_path / "sdo.csv"
    labels = tmp_path / "solarwind.csv"
    pd.DataFrame({"timestep": times, "present": 1, "path": ["a", "b", "c"]}).to_csv(
        inputs, index=False
    )
    valid = times[:2] + pd.Timedelta(days=4, minutes=offset)
    pd.DataFrame({"timestamp": valid, "V": [340.0, 430.0]}).to_csv(labels, index=False)
    ds = WindSpeedDSDataset(
        index_path=str(inputs), time_delta_input_minutes=[0], time_delta_target_minutes=60,
        n_input_timestamps=1, rollout_steps=0, ds_solar_wind_path=str(labels),
        ds_time_column="timestamp", ds_time_delta_in_out="4D", ds_time_tolerance="1h",
        ds_match_direction="forward", ds_normalize=False,
    )
    ds.logger = logging.getLogger("wind-test")

    def read(path, timestep, channels):
        return np.zeros((len(channels), 2, 2), dtype=np.float32)

    with patch.object(ds, "load_nc_data", side_effect=read), patch.object(
        ds, "transform_data", side_effect=lambda x: x
    ):
        batch, meta = custom_collate_fn([ds[0]])
    return ds, batch, meta


@pytest.mark.parametrize("offset", [0, 12, 48])
def test_wind_time_in_table(tmp_path, capsys, offset):
    ds, batch, meta = sample(tmp_path, offset)
    assert pd.Timestamp(meta["timestamps_targets"][0][0]) == pd.Timestamp("2020-01-01 01:00")
    target = pd.Timestamp("2020-01-05") + pd.Timedelta(minutes=offset)
    assert pd.Timestamp(meta["timestamps_wind"][0][0]) == target

    class Predictor(torch.nn.Module):
        def forward(self, batch):
            return torch.tensor([0.5])

    class Loader(list):
        dataset = [0]

    infer_single_sample(Predictor(), "cpu", Loader([(batch, meta)]), False,
                        torch.bfloat16, device_type="cpu", dataset=ds)
    row = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("2020-"))
    assert [x.strip() for x in row.split("|")] == [
        "2020-01-01T00:00", target.strftime("%Y-%m-%dT%H:%M"), "385.00", "340.00"
    ]
