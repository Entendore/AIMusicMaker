import os
import sys
import numpy as np
import torch
from typing import List, Tuple, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import (save_audio, BackendInitializationError, ModelCacheManager, 
                  SmartSplitter, concatenate_audio, force_gc)
from .base import BaseMusicBackend

class HeartMuLaBackend(BaseMusicBackend):
    MAX_SINGLE_GEN_DURATION = 30.0
    
    def get_backend_name(self) -> str:
        return "HeartMuLa"

    def initialize(self):
        self._report_progress("init", 0, 3, "Checking cache...")
        try:
            cache = ModelCacheManager(self.config.get('cache_dir', r"E:\cacheAI"))
            llm_id = "HeartMuLa/HeartMuLa-3B"
            
            if not cache.is_model_cached(llm_id):
                self._report_progress("init", 1, 3, "Downloading LLM...")
                # REAL: cache.download_huggingface_repo(llm_id)
                # MOCK:
                with open(cache.get_model_path(llm_id) / "llm.bin", "w") as f: f.write("weights")
            else:
                self._report_progress("init", 1, 3, "LLM Cached")

            self._report_progress("init", 2, 3, "Loading...")
            # REAL: self.mula = HeartMuLa.from_pretrained(cache.get_model_path(llm_id))
            self.mula = "MockLLM"
            self._is_initialized = True
            self._report_progress("init", 3, 3, "Ready")
        except Exception as e:
            raise BackendInitializationError(self.get_backend_name(), str(e))

    def get_settings_schema(self) -> List[Dict]:
        return [
            {'key': 'duration', 'type': 'float', 'label': 'Target Duration (s)', 'min': 10.0, 'max': 180.0, 'default': 60.0},
            {'key': 'temperature', 'type': 'float', 'label': 'Temperature', 'min': 0.1, 'max': 2.0, 'default': 1.0}
        ]

    def generate_batch(self, tags_list, output_paths, durations, lyrics_list) -> Tuple[bool, List[str]]:
        if not self._is_initialized: raise RuntimeError("Not initialized")
        errors = []
        
        for i, (tags, path, target_duration) in enumerate(zip(tags_list, output_paths, durations)):
            lyrics = lyrics_list[i] if i < len(lyrics_list) else ""
            try:
                chunks = SmartSplitter.split_lyrics(lyrics)
                if not chunks: chunks = [{'section_name': 'Instrumental', 'text': ''}]
                
                seg_dur = min(target_duration / len(chunks), self.MAX_SINGLE_GEN_DURATION)
                audio_segments = []
                
                for j, chunk in enumerate(chunks):
                    self._report_progress("gen", j+1, len(chunks), f"Gen: {chunk['section_name']}")
                    
                    # MOCK Gen
                    sr = self.config.get('sample_rate', 32000)
                    audio_segments.append(np.random.randn(int(sr * seg_dur)).astype(np.float32) * 0.05)
                    
                    if self._stop_event: raise InterruptedError()
                    force_gc()
                
                save_audio(concatenate_audio(audio_segments), path, sr)
                
            except InterruptedError:
                errors.append("Cancelled"); return False, errors
            except Exception as e:
                errors.append(str(e))
            finally:
                force_gc()
        return len(errors) == 0, errors

    def cleanup(self):
        self.mula = None
        force_gc()
