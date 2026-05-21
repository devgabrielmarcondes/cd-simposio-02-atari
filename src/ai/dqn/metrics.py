from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable


class CSVLogger:
    def __init__(self, path: Path, fieldnames: Iterable[str], append: bool = False) -> None:
        self.path = path
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.path.exists()
        self.file = self.path.open("a" if append else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)

        if not append or not file_exists or self.path.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

    def write(self, row: dict[str, Any]) -> None:
        clean_row = {field: row.get(field, "") for field in self.fieldnames}
        self.writer.writerow(clean_row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

