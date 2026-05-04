import sys
import pytest
from unittest.mock import MagicMock, patch

# ==========================================
# Mock Heavy Dependencies
# ==========================================
# This prevents the tests from needing actual PyTorch or Diffusers installs

# Mock Torch
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.float32 = "float32"
mock_torch.float16 = "float16"
sys.modules['torch'] = mock_torch

# Mock Diffusers
mock_diffusers_pipeline = MagicMock()
sys.modules['diffusers'] = MagicMock()
sys.modules['diffusers.DiffusionPipeline'] = mock_diffusers_pipeline

# Mock Audiocraft
mock_musicgen = MagicMock()
sys.modules['audiocraft'] = MagicMock()
sys.modules['audiocraft.models'] = MagicMock()
sys.modules['audiocraft.models'].MusicGen = mock_musicgen

# Mock Soundfile (to prevent actual file writing during logic tests)
sys.modules['soundfile'] = MagicMock()

# Mock Huggingface Hub
sys.modules['huggingface_hub'] = MagicMock()

# ==========================================
# Fixtures
# ==========================================

@pytest.fixture
def app_config(tmp_path):
    """Provides a temporary config for testing file operations."""
    from core import AppConfig
    cfg = AppConfig(
        output_dir=str(tmp_path / "output"),
        cache_dir=str(tmp_path / "cache")
    )
    return cfg

@pytest.fixture
def mock_backend():
    """Provides a mock backend object for Worker threads."""
    backend = MagicMock()
    backend.generate_batch.return_value = (True, [], "test_path.wav")
    return backend