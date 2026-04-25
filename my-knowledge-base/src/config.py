from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    root_dir: Path
    raw_dir: Path
    wiki_dir: Path
    outputs_dir: Path

    # Optional: when you later plug in an LLM, you can read these
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None

    @staticmethod
    def load(root_dir: str | Path | None = None) -> "Config":
        root = Path(root_dir) if root_dir else Path(__file__).resolve().parents[1]
        raw_dir = root / "raw"
        wiki_dir = root / "wiki"
        outputs_dir = root / "outputs"

        return Config(
            root_dir=root,
            raw_dir=raw_dir,
            wiki_dir=wiki_dir,
            outputs_dir=outputs_dir,
            llm_provider=os.getenv("KB_LLM_PROVIDER"),
            llm_api_key=os.getenv("KB_LLM_API_KEY"),
            llm_base_url=os.getenv("KB_LLM_BASE_URL"),
            llm_model=os.getenv("KB_LLM_MODEL"),
        )

