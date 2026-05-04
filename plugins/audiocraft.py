import os
import sys
import torch
import numpy as np
from typing import List, Tuple, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import save_audio, BackendInitializationError, ModelCacheManager, force_gc
from .base import BaseMusicBackend

class AudiocraftBackend(BaseMusicBackend):
    def get_backend_name(self) -> str:
        return "MusicGen"

    def initialize(self):
        self._report_progress("init", 0, 3, "Checking Audiocraft...")
        try:
            cache_dir = self.config.get('cache_dir', r"E:\cacheAI")
            ModelCacheManager(cache_dir)
            
            try:
                from audiocraft.models import MusicGen
            except ImportError:
                raise BackendInitializationError(
                    self.get_backend_name(), 
                    "Install audiocraft: pip install audiocraft"
                )

            model_size = self.config.get('model_size', 'medium') 
            
            self._report_progress("init", 1, 3, f"Loading {model_size} model...")
            
            self.model = MusicGen.get_pretrained(f'facebook/musicgen-{model_size}')
            
            if torch.cuda.is_available():
                self.model.to("cuda")

            self._report_progress("init", 2, 3, "Configuring...")
            self.model.set_generation_params(duration=30, use_sampling=True, top_k=250)
            
            self._is_initialized = True
            self._report_progress("init", 3, 3, "Ready")

        except Exception as e:
             raise BackendInitializationError(self.get_backend_name(), str(e))

    def get_settings_schema(self) -> List[Dict]:
        return [
            {'key': 'duration', 'type': 'float', 'label': 'Duration (s)', 'min': 5.0, 'max': 120.0, 'default': 30.0},
            {'key': 'temperature', 'type': 'float', 'label': 'Temperature', 'min': 0.1, 'max': 2.0, 'default': 1.0, 'step': 0.1},
            {'key': 'top_k', 'type': 'int', 'label': 'Top-K Sampling', 'min': 0, 'max': 500, 'default': 250},
            {'key': 'cfg_scale', 'type': 'float', 'label': 'CFG Scale', 'min': 1.0, 'max': 10.0, 'default': 3.0},
        ]

    def generate_batch(self, tags_list, output_paths, durations, lyrics_list) -> Tuple[bool, List[str]]:
        if not self._is_initialized: raise RuntimeError("Not initialized")
        errors = []
        
        for i, (tags, path, dur) in enumerate(zip(tags_list, output_paths, durations)):
            try:
                self._report_progress("gen", 0, 1, f"Generating: {tags[:30]}...")

                self.model.set_generation_params(
                    duration=dur,
                    temperature=self.get_setting('temperature', 1.0),
                    top_k=self.get_setting('top_k', 250),
                    cfg_coef=self.get_setting('cfg_scale', 3.0)
                )
                
                wav = self.model.generate([tags], progress=True)
                audio = wav[0].cpu().numpy().T
                save_audio(audio, path, 32000)
                
            except Exception as e:
                errors.append(str(e))
                force_gc()
        return len(errors) == 0, errors

    def cleanup(self):
        self.model = None
        force_gc()
