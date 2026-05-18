"""
Application-wide settings loaded from config.yaml.

All scripts, the backend, and the RAG pipelines import `settings` from here.
There are no CLI arguments or environment-variable overrides — edit config.yaml directly.

Usage:
    from src.config import settings
    print(settings.qdrant.host)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml

# ---------------------------------------------------------------------------
# Locate config.yaml relative to this file (works regardless of cwd)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = _REPO_ROOT / "config.yaml"


def _load_yaml() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"config.yaml not found at '{CONFIG_PATH}'. "
            "Make sure you are running from the repository root."
        )
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Typed config sections (plain dataclasses — no external deps)
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    base_model: str
    approach1_adapter_path: str
    approach2_adapter_path: str
    max_seq_length: int
    load_in_4bit: bool


@dataclass
class QdrantCollections:
    us_laws: str
    indian_laws: str


@dataclass
class QdrantConfig:
    host: str
    port: int
    collections: QdrantCollections


@dataclass
class EmbeddingsConfig:
    model: str
    dim: int


@dataclass
class RAGConfig:
    top_k: int
    chunk_size: int
    chunk_overlap: int


@dataclass
class APIConfig:
    host: str
    port: int
    cors_origins: List[str]


@dataclass
class DataConfig:
    us_laws_json: Path
    indian_ipc_pdf: Path
    indian_raw_dir: Path
    indian_augmented_dir: Path
    indian_processed_dir: Path
    indian_json_dir: Path
    indian_finetune_json: Path
    us_finetune_json: Path


@dataclass
class TrainingRunConfig:
    output_dir: str
    num_epochs: int
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    warmup_steps: int
    seed: int
    weight_decay: float = 0.01
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0


@dataclass
class TrainingConfig:
    approach1: TrainingRunConfig
    approach2_pretrain: TrainingRunConfig
    approach2_finetune: TrainingRunConfig


@dataclass
class Settings:
    llm: LLMConfig
    qdrant: QdrantConfig
    embeddings: EmbeddingsConfig
    rag: RAGConfig
    api: APIConfig
    data: DataConfig
    training: TrainingConfig


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def _build_settings(raw: dict) -> Settings:
    llm_raw = raw["llm"]
    llm = LLMConfig(
        base_model=llm_raw["base_model"],
        approach1_adapter_path=llm_raw["approach1_adapter_path"],
        approach2_adapter_path=llm_raw["approach2_adapter_path"],
        max_seq_length=llm_raw["max_seq_length"],
        load_in_4bit=llm_raw["load_in_4bit"],
    )

    q_raw = raw["qdrant"]
    qdrant = QdrantConfig(
        host=q_raw["host"],
        port=q_raw["port"],
        collections=QdrantCollections(**q_raw["collections"]),
    )

    embeddings = EmbeddingsConfig(**raw["embeddings"])
    rag = RAGConfig(**raw["rag"])

    api_raw = raw["api"]
    api = APIConfig(
        host=api_raw["host"],
        port=api_raw["port"],
        cors_origins=api_raw["cors_origins"],
    )

    d_raw = raw["data"]
    data = DataConfig(
        us_laws_json=Path(d_raw["us_laws_json"]),
        indian_ipc_pdf=Path(d_raw["indian_ipc_pdf"]),
        indian_raw_dir=Path(d_raw["indian_raw_dir"]),
        indian_augmented_dir=Path(d_raw["indian_augmented_dir"]),
        indian_processed_dir=Path(d_raw["indian_processed_dir"]),
        indian_json_dir=Path(d_raw["indian_json_dir"]),
        indian_finetune_json=Path(d_raw["indian_finetune_json"]),
        us_finetune_json=Path(d_raw["us_finetune_json"]),
    )

    t_raw = raw["training"]

    def _run(key: str) -> TrainingRunConfig:
        r = t_raw[key]
        return TrainingRunConfig(
            output_dir=r["output_dir"],
            num_epochs=r["num_epochs"],
            learning_rate=r["learning_rate"],
            batch_size=r["batch_size"],
            gradient_accumulation_steps=r["gradient_accumulation_steps"],
            warmup_steps=r["warmup_steps"],
            seed=r["seed"],
            weight_decay=r.get("weight_decay", 0.01),
            lora_r=r.get("lora_r", 16),
            lora_alpha=r.get("lora_alpha", 16),
            lora_dropout=r.get("lora_dropout", 0.0),
        )

    training = TrainingConfig(
        approach1=_run("approach1"),
        approach2_pretrain=_run("approach2_pretrain"),
        approach2_finetune=_run("approach2_finetune"),
    )

    return Settings(
        llm=llm,
        qdrant=qdrant,
        embeddings=embeddings,
        rag=rag,
        api=api,
        data=data,
        training=training,
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
settings: Settings = _build_settings(_load_yaml())
