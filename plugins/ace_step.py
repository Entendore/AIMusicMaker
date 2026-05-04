import os
import sys
import torch
import numpy as np
from typing import List, Tuple, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import save_audio, BackendInitializationError, ModelCacheManager, force_gc
from .base import BaseMusicBackend

class AceStepBackend(BaseMusicBackend):
    def get_backend_name(self) -> str:
        return "ACE-Step"

    def initialize(self):
        self._report_progress("init", 0, 3, "Checking dependencies...")
        try:
            cache_dir = self.config.get('cache_dir', r"E:\cacheAI")
            cache = ModelCacheManager(cache_dir)
            
            try:
                from diffusers import DiffusionPipeline
            except ImportError:
                raise BackendInitializationError(
                    self.get_backend_name(), 
                    "Install diffusers: pip install diffusers transformers accelerate"
                )

            self._report_progress("init", 1, 3, "Loading ACE-Step Model...")
            
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            repo_id = "ACE-Step/ACE-Step-v1.0" # Placeholder ID
            
            self.pipeline = DiffusionPipeline.from_pretrained(
                repo_id,
                torch_dtype=dtype,
                cache_dir=cache.get_model_path(repo_id)
            )
            
            if torch.cuda.is_available():
                self.pipeline.to("cuda")
                
            self._report_progress("init", 2, 3, "Warming up...")
            self._is_initialized = True
            self._report_progress("init", 3, 3, "Ready")

        except Exception as e:
             raise BackendInitializationError(self.get_backend_name(), str(e))

    def get_settings_schema(self) -> List[Dict]:
        return [
            {'key': 'duration', 'type': 'float', 'label': 'Duration (s)', 'min': 10.0, 'max': 240.0, 'default': 30.0},
            {'key': 'steps', 'type': 'int', 'label': 'Inference Steps', 'min': 10, 'max': 100, 'default': 27},
            {'key': 'guidance_scale', 'type': 'float', 'label': 'Guidance Scale', 'min': 1.0, 'max': 15.0, 'default': 7.5},
        ]

    def generate_batch(self, tags_list, output_paths, durations, lyrics_list) -> Tuple[bool, List[str]]:
        if not self._is_initialized: raise RuntimeError("Not initialized")
        errors = []
        
        for i, (tags, path, dur) in enumerate(zip(tags_list, output_paths, durations)):
            try:
                lyrics = lyrics_list[i] if i < len(lyrics_list) else ""
                prompt = tags
                if lyrics:
                    prompt = f"Genre: {tags}. Lyrics: {lyrics}"

                self._report_progress("gen", 0, 1, f"Generating: {prompt[:30]}...")

                output = self.pipeline(
                    prompt=prompt,
                    num_inference_steps=self.get_setting('steps', 27),
                    guidance_scale=self.get_setting('guidance_scale', 7.5),
                    audio_length_in_s=int(dur)
                )
                
                if hasattr(output, 'audios'):
                    audio = output.audios[0]
                else:
                    audio = np.array(output[0])

                save_audio(audio, path, self.config.get('sample_rate', 32000))
                
            except Exception as e:
                errors.append(str(e))
                force_gc()
        return len(errors) == 0, errors

    def cleanup(self):
        self.pipeline = None
        force_gc()
