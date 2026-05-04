import pytest
from PyQt6.QtWidgets import QApplication, QListWidgetItem
from gui import MusicGenApp, Worker
from unittest.mock import MagicMock, patch

# Ensure a QApplication exists for all tests in this module
@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app

@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    """Creates the main window with a mocked config."""
    # Patch AppConfig to use temp directories
    with patch('gui.AppConfig') as MockConfig:
        mock_cfg = MagicMock()
        mock_cfg.output_dir = str(tmp_path)
        mock_cfg.cache_dir = str(tmp_path)
        MockConfig.return_value = mock_cfg
        
        # Patch PluginManager to avoid scanning real files
        with patch('gui.PluginManager') as MockManager:
            mock_manager = MagicMock()
            mock_manager.list_backends.return_value = ["MockEngine"]
            mock_manager.get_backend.return_value = MagicMock # Returns a mock class
            
            win = MusicGenApp()
            yield win

def test_window_init(window):
    assert window.windowTitle() == "AI Music Studio"
    assert window.btn_gen.isEnabled() is False # Should be disabled initially

def test_backend_selection(window):
    # Check if combo box was populated by the mock
    assert window.combo_backends.count() == 1
    assert window.combo_backends.currentText() == "MockEngine"

def test_initialize_backend_ui_update(window, qtbot):
    # Mock the backend initialization
    mock_backend_instance = MagicMock()
    mock_backend_instance.get_settings_schema.return_value = [
        {'key': 'test_val', 'type': 'int', 'label': 'Test', 'default': 5, 'min': 0, 'max': 10}
    ]
    
    # When get_backend is called, return a class that creates our mock instance
    window.manager.get_backend.return_value = MagicMock(return_value=mock_backend_instance)
    
    # Click load
    window.initialize_backend()
    
    # Verify UI updated
    assert window.btn_gen.isEnabled() is True
    assert window.grp_settings.layout().count() > 0 # Settings were added

def test_history_interaction(window, qtbot, tmp_path):
    # Add a fake item to history
    fake_file = tmp_path / "test_song.wav"
    fake_file.touch()
    
    item = QListWidgetItem("test_song.wav")
    item.setData(0, str(fake_file))
    window.list_history.addItem(item)
    
    # Mock the player
    window.player.setSource = MagicMock()
    window.player.play = MagicMock()
    
    # Simulate double click
    window.play_history_item(item)
    
    window.player.setSource.assert_called_once()
    window.player.play.assert_called_once()