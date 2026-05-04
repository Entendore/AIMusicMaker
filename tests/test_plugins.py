import pytest
from plugins import PluginManager
from core import BackendInitializationError

class TestPluginManager:
    def test_discovery(self):
        """Tests if the manager finds the plugins in the folder."""
        manager = PluginManager()
        backends = manager.list_backends()
        
        # Assuming your files are named ace_step.py, audiocraft.py, etc.
        # The names come from the class method get_backend_name()
        assert "ace-step" in backends
        assert "musicgen" in backends
        assert "heartmula" in backends

    def test_get_backend(self):
        manager = PluginManager()
        cls = manager.get_backend("ace-step")
        assert cls is not None
        
        # Verify it's the correct class by instantiating
        instance = cls({})
        assert instance.get_backend_name() == "ACE-Step"

class TestBackendLogic:
    def test_schema_population(self, app_config):
        """Tests if settings schema is correctly defined."""
        from plugins.ace_step import AceStepBackend
        backend = AceStepBackend(app_config.to_dict())
        
        schema = backend.get_settings_schema()
        keys = [s['key'] for s in schema]
        
        assert 'duration' in keys
        assert 'steps' in keys
        assert 'guidance_scale' in keys

    def test_initialization_flow(self, app_config, monkeypatch):
        """Tests the init flow without loading real torch models."""
        from plugins.ace_step import AceStepBackend
        
        backend = AceStepBackend(app_config.to_dict())
        
        # Mock the internal pipeline loader
        mock_pipeline = MagicMock()
        monkeypatch.setattr("plugins.ace_step.DiffusionPipeline.from_pretrained", mock_pipeline)
        
        # Run init
        backend.initialize()
        
        # Verify pipeline was called
        mock_pipeline.assert_called_once()
        assert backend._is_initialized is True