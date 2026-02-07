from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any


class ExperimentLogger:
    def __init__(self, logdir: str, run_name: str, enable_tensorboard: bool = True) -> None:
        self.run_dir = Path(logdir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.run_dir / "metrics.csv"
        self._csv_file = self.csv_path.open("w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["step", "tag", "value"])

        self.tb = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb = SummaryWriter(log_dir=str(self.run_dir))
            except Exception:
                self.tb = None

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self._csv_writer.writerow([step, tag, value])
        self._csv_file.flush()
        if self.tb is not None:
            self.tb.add_scalar(tag, value, step)

    def log_config(self, config: dict[str, Any]) -> None:
        config_path = self.run_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2))

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
        self._csv_file.close()


def config_to_dict(config: Any) -> dict[str, Any]:
    try:
        return asdict(config)
    except Exception:
        return {"value": str(config)}
