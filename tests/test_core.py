import pytest
import numpy as np
from core import SmartSplitter, AppConfig, concatenate_audio, save_audio
from unittest.mock import patch, MagicMock

class TestSmartSplitter:
    def test_split_with_headers(self):
        text = "[Verse] This is a verse [Chorus] This is a chorus"
        result = SmartSplitter.split_lyrics(text)
        assert len(result) == 2
        assert result[0]['section_name'] == "Verse"
        assert result[0]['text'].strip() == "This is a verse"
        assert result[1]['section_name'] == "Chorus"

    def test_split_no_headers(self):
        text = "Just some lyrics without sections"
        result = SmartSplitter.split_lyrics(text)
        assert len(result) == 1
        assert result[0]['section_name'] == "Segment"

    def test_empty_text(self):
        assert SmartSplitter.split_lyrics("") == []

class TestAudioUtils:
    def test_concatenate_audio(self):
        sr = 32000
        # Create two 1-second silent segments
        seg1 = np.zeros(sr, dtype=np.float32)
        seg2 = np.zeros(sr, dtype=np.float32)
        
        merged = concatenate_audio([seg1, seg2], crossfade_ms=0)
        # Without crossfade, length should be exact sum
        assert len(merged) == sr * 2

    def test_concatenate_with_crossfade(self):
        sr = 32000
        seg1 = np.ones(sr, dtype=np.float32) # 1s of ones
        seg2 = np.ones(sr, dtype=np.float32) # 1s of ones
        
        # Crossfade 100ms
        merged = concatenate_audio([seg1, seg2], crossfade_ms=100)
        
        # Expected length: len1 + len2 - overlap
        overlap_samples = int(sr * (100 / 1000.0))
        expected_len = (sr * 2) - overlap_samples
        assert len(merged) == expected_len

class TestAppConfig:
    def test_directory_creation(self, tmp_path):
        # Use the fixture from conftest
        cfg = AppConfig(
            output_dir=str(tmp_path / "new_out"),
            cache_dir=str(tmp_path / "new_cache")
        )
        assert (tmp_path / "new_out").exists()
        assert (tmp_path / "new_cache").exists()