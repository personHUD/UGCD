from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @classmethod
    def discover(cls) -> "ProjectPaths":
        return cls(Path(__file__).resolve().parents[3])

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def forecasters(self) -> Path:
        return self.root / "artifacts" / "forecasters" / "validated"

    @property
    def ctd(self) -> Path:
        return self.root / "model" / "CTD_Mamba_Diff"
