import gc
import os
import re
import logging
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

# ==========================================
# Configuration
# ==========================================
OUTPUT_DIR = Path.cwd() / "music_output"

@dataclass
class AppConfig:
    output_dir: str = str(OUTPUT_DIR)
    sample_rate: int = 32000
    cache_dir: str = r"E:\cacheAI"  # Strict cache folder
    
    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        
    def to_dict(self) -> Dict:
        return asdict(self)

# ==========================================
# Exceptions
# ==========================================
class MusicStudioError(Exception): pass
class BackendInitializationError(MusicStudioError): pass

# ==========================================
# Model Cache Manager
# ==========================================
class ModelCacheManager:
    """
    Manages model downloading and caching directly in E:\cacheAI.
    """
    def __init__(self, cache_dir: str):
        self.cache_root = Path(cache_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        
        # Force environment variables to this folder
        os.environ['HF_HOME'] = str(self.cache_root)
        os.environ['HUGGINGFACE_HUB_CACHE'] = str(self.cache_root)
        os.environ['TORCH_HOME'] = str(self.cache_root)
        
        logger.info(f"Cache Root set to: {self.cache_root}")

    def get_model_path(self, model_name: str) -> Path:
        """Returns folder directly inside cache root, e.g. E:\cacheAI\ACE-Step"""
        folder_name = model_name.replace("/", "_").replace("\\", "_")
        path = self.cache_root / folder_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def is_model_cached(self, model_name: str) -> bool:
        path = self.get_model_path(model_name)
        return path.exists() and any(path.iterdir())

    def download_huggingface_repo(self, repo_id: str, progress_callback=None):
        from huggingface_hub import snapshot_download
        local_dir = self.get_model_path(repo_id)
        
        if not any(local_dir.iterdir()):
            logger.info(f"Downloading {repo_id} to {local_dir}...")
            if progress_callback: progress_callback(f"Downloading {repo_id}...")
            
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                local_dir_use_symlinks=False
            )
            logger.info("Download complete.")
        else:
            logger.info(f"Model found in cache: {local_dir}")
            
        return local_dir

# ==========================================
# Smart Text Splitter
# ==========================================
class SmartSplitter:
    SECTION_PATTERN = re.compile(r'\[(.*?)\]')
    
    @staticmethod
    def split_lyrics(text: str, max_chunk_chars: int = 300) -> List[Dict]:
        if not text: return []
        parts = SmartSplitter.SECTION_PATTERN.split(text)
        chunks = []
        if len(parts) == 1:
             # No headers found
             chunks.append({'section_name': 'Segment', 'text': text})
        else:
             # Parse headers (parts: prefix, header1, content1, header2...)
             for i in range(1, len(parts), 2):
                 if i+1 < len(parts):
                    chunks.append({
                        'section_name': parts[i], 
                        'text': parts[i+1]
                    })
        return chunks

# ==========================================
# Audio Utils
# ==========================================
def save_audio(audio: np.ndarray, path: str, sample_rate: int = 32000):
    try:
        import soundfile as sf
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if audio.size > 0:
            max_val = np.max(np.abs(audio))
            if max_val > 0: audio = audio * (0.9 / max_val)
        sf.write(str(path), audio.astype(np.float32), sample_rate)
        logger.info(f"Saved: {path}")
    except ImportError: raise RuntimeError("pip install soundfile")

def concatenate_audio(segments: list, crossfade_ms: int = 50) -> np.ndarray:
    if not segments: return np.array([], dtype=np.float32)
    sr = 32000
    samples = int(sr * (crossfade_ms / 1000.0))
    
    if samples == 0:
        return np.concatenate(segments)
    
    merged = segments[0]
    for next_seg in segments[1:]:
        if len(merged) < samples or len(next_seg) < samples:
            merged = np.concatenate([merged, next_seg]); continue
        fade_out = np.linspace(1.0, 0.0, samples)
        fade_in = np.linspace(0.0, 1.0, samples)
        crossfaded = (merged[-samples:] * fade_out) + (next_seg[:samples] * fade_in)
        merged = np.concatenate([merged[:-samples], crossfaded, next_seg[samples:]])
    return merged

def force_gc():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except: pass
