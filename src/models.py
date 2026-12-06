"""Hugging Face Hub discovery and local transformers.pipeline loader with memory management."""

import gc
import importlib.util
import inspect
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

import torch

from .config import MODEL_REGISTRY, ModelSpec

# Limit CPU threads to avoid contention on low-vCPU environments (e.g., Streamlit Community Cloud)
torch.set_num_threads(min(4, os.cpu_count() or 2))

HAS_ACCELERATE = importlib.util.find_spec("accelerate") is not None


def search_hub_models(
    search: Optional[str] = None,
    pipeline_tag: Optional[str] = None,
    sort: str = "downloads",
    limit: int = 5,
    author: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Search public models on Hugging Face Hub using HfApi.list_models() (Report Section 3)."""
    from huggingface_hub import HfApi

    api = HfApi()
    kwargs: Dict[str, Any] = {
        "search": search,
        "pipeline_tag": pipeline_tag,
        "sort": sort,
        "limit": limit,
        "author": author,
    }
    # Compatible with both huggingface_hub < 1.0 (which accepted `direction`) and >= 1.0
    if "direction" in inspect.signature(api.list_models).parameters:
        kwargs["direction"] = -1

    models = api.list_models(**kwargs)
    results: List[Dict[str, Any]] = []
    for m in models:
        results.append(
            {
                "id": m.id,
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "downloads": getattr(m, "downloads", 0) or 0,
                "likes": getattr(m, "likes", 0) or 0,
                "tags": (getattr(m, "tags", None) or [])[:8],
            }
        )
    return results


def get_model_metadata(model_id: str) -> Dict[str, Any]:
    """Fetch detailed model metadata from Hugging Face Hub using HfApi.model_info()."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(model_id)
    safetensors_files = [
        s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")
    ]
    return {
        "id": info.id,
        "pipeline_tag": info.pipeline_tag,
        "downloads": info.downloads or 0,
        "likes": info.likes or 0,
        "library_name": info.library_name,
        "has_safetensors": len(safetensors_files) > 0,
        "safetensors_files": safetensors_files,
        "last_modified": str(info.last_modified),
    }


def _build_pipeline(spec: ModelSpec, local_files_only: bool = False):
    """Instantiate a local CPU transformers.pipeline from a ModelSpec."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    device = 0 if torch.cuda.is_available() else -1
    load_kwargs: Dict[str, Any] = {}
    if local_files_only:
        load_kwargs["local_files_only"] = True
    if HAS_ACCELERATE:
        load_kwargs["low_cpu_mem_usage"] = True

    if spec.task == "text-classification" and not spec.use_fast_tokenizer:
        # PhoBERT requires use_fast=False for accurate BPE word-segmented tokenization
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id,
            use_fast=False,
            local_files_only=local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.model_id,
            **load_kwargs,
        )
        return pipeline(
            task="text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )

    if spec.task == "token-classification":
        return pipeline(
            task="token-classification",
            model=spec.model_id,
            aggregation_strategy="simple",
            device=device,
            model_kwargs=load_kwargs,
        )

    return pipeline(
        task=spec.task,
        model=spec.model_id,
        device=device,
        model_kwargs=load_kwargs,
    )


@lru_cache(maxsize=4)
def get_cached_pipeline(model_key: str, local_files_only: bool = False):
    """Load and cache up to 4 pipelines in memory for notebook / CLI usage."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key '{model_key}'. Valid keys: {list(MODEL_REGISTRY.keys())}")
    spec = MODEL_REGISTRY[model_key]
    return _build_pipeline(spec, local_files_only=local_files_only)


def clear_pipeline_cache() -> None:
    """Free cached models from RAM and trigger garbage collection."""
    get_cached_pipeline.cache_clear()
    gc.collect()
