from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional, Callable
import threading

class BaseMusicBackend(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._is_initialized = False
        self._stop_event = False
        self._lock = threading.Lock()
        self._progress_callback: Optional[Callable] = None
        self._settings: Dict = {}

    def set_progress_callback(self, callback: Callable):
        self._progress_callback = callback

    def _report_progress(self, stage: str, current: int, total: int, message: str):
        if self._stop_event:
            raise InterruptedError("Generation cancelled")
        if self._progress_callback:
            self._progress_callback(stage, current, total, message)

    def request_stop(self):
        with self._lock:
            self._stop_event = True
            
    def update_settings(self, settings: Dict): 
        self._settings = settings

    def get_setting(self, key, default=None):
        return self._settings.get(key, default)

    def get_settings_schema(self) -> List[Dict]: return []

    @abstractmethod
    def get_backend_name(self) -> str: pass
    @abstractmethod
    def initialize(self): pass
    @abstractmethod
    def generate_batch(self, tags_list, output_paths, durations, lyrics_list) -> Tuple[bool, List[str]]: pass
    @abstractmethod
    def cleanup(self): pass
