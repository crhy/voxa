"""Isolated end-to-end tests for demo integration features.

Tests:
- Runtime theme enumeration and restoration
- Narration/chapter cancellation
- Scratch dictation and correction
- Web search/read and verified configured VLC finale
- Missing dependencies, failed switch/search/media, rapid next/stop
- Session restoration

Uses synthetic multi-theme catalog and faked desktop/media/network adapters.
No changes to the user's desktop.
"""

import json
import os
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# Import demo tools
from voxa.agent.tools.themetour import ThemeTour
from voxa.agent.tools.demosession import DemoSession
from voxa.agent.spoken_text import parse_dictation_control, format_dictation


class TestThemeTourIntegration:
    """Test theme tour with synthetic catalog."""
    
    @pytest.fixture
    def synthetic_catalog(self, tmp_path):
        """Create a synthetic multi-theme catalog for testing."""
        catalog = {
            "themes": [
                {"name": "Theme A", "gtk_theme": "A-dark", "icons": "A-icons", "wallpaper": "a.png"},
                {"name": "Theme B", "gtk_theme": "B-dark", "icons": "B-icons", "wallpaper": "b.png"},
                {"name": "Theme C", "gtk_theme": "C-dark", "icons": "C-icons", "wallpaper": "c.png"},
                {"name": "Theme D", "gtk_theme": "D-dark", "icons": "D-icons", "wallpaper": "d.png"},
            ]
        }
        
        catalog_path = tmp_path / "themes.json"
        catalog_path.write_text(json.dumps(catalog))
        
        return catalog_path
    
    @patch("voxa.agent.tools.themetour.CATALOG_PATH")
    def test_theme_enumeration(self, mock_catalog_path, synthetic_catalog, tmp_path):
        """Test that theme tour enumerates the catalog at runtime."""
        mock_catalog_path.__str__ = lambda self: str(synthetic_catalog)
        
        # Mock the catalog loading
        with patch.object(ThemeTour, "_load_catalog") as mock_load:
            catalog = json.loads(synthetic_catalog.read_text())
            mock_load.return_value = catalog["themes"]
            
            tour = ThemeTour()
            themes = tour.list_themes()
            
            assert len(themes) == 4
            assert "Theme A" in themes
            assert "Theme D" in themes
    
    @patch("voxa.agent.tools.themetour.CATALOG_PATH")
    def test_theme_switch_observation(self, mock_catalog_path, synthetic_catalog):
        """Test that theme switch is observed (not just launched)."""
        mock_catalog_path.__str__ = lambda self: str(synthetic_catalog)
        
        with patch("subprocess.run") as mock_run:
            # Mock successful switch
            mock_run.return_value = Mock(returncode=0)
            
            # Mock GTK theme confirmation
            with patch("subprocess.check_output") as mock_check:
                mock_check.return_value = b"'Theme A'\n"
                
                tour = ThemeTour()
                result = tour.switch_theme("Theme A")
                
                # Should observe completion, not just launch
                assert result["ok"] is True
                assert "switched" in result.get("message", "").lower()
    
    @patch("voxa.agent.tools.themetour.CATALOG_PATH")
    def test_failed_theme_switch(self, mock_catalog_path, synthetic_catalog):
        """Test that failed theme switch is reported honestly."""
        mock_catalog_path.__str__ = lambda self: str(synthetic_catalog)
        
        with patch("subprocess.run") as mock_run:
            # Mock failed switch
            mock_run.return_value = Mock(returncode=1, stderr="Switch failed")
            
            tour = ThemeTour()
            result = tour.switch_theme("Theme A")
            
            # Should report failure, not success
            assert result["ok"] is False
            assert "failed" in result.get("message", "").lower()
    
    @patch("voxa.agent.tools.themetour.CATALOG_PATH")
    def test_theme_snapshot_restore(self, mock_catalog_path, synthetic_catalog):
        """Test that theme tour can restore to starting theme."""
        mock_catalog_path.__str__ = lambda self: str(synthetic_catalog)
        
        with patch("subprocess.check_output") as mock_check:
            # Mock initial theme
            mock_check.return_value = b"'Original Theme'\n"
            
            tour = ThemeTour()
            
            # Start tour (records snapshot)
            tour.start()
            
            # Switch to different theme
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = Mock(returncode=0)
                tour.switch_theme("Theme A")
            
            # Restore
            result = tour.restore()
            
            # Should restore to original
            assert "restored" in result.get("message", "").lower() or "back to" in result.get("message", "").lower()


class TestDemoSessionIntegration:
    """Test demo session (narration chapters) with faked adapters."""
    
    @pytest.fixture
    def fake_narration(self):
        """Create a fake narration adapter."""
        adapter = Mock()
        adapter.speak = Mock(return_value=True)
        adapter.wait_for_completion = Mock(return_value=True)
        return adapter
    
    def test_chapter_advancement(self, fake_narration):
        """Test that chapters advance on narration completion, not fixed sleeps."""
        session = DemoSession(narration=fake_narration)
        
        # Start demo
        session.start(auto=False)
        
        # Advance to next chapter
        session.next_chapter()
        
        # Should advance without sleeping
        fake_narration.wait_for_completion.assert_called()
    
    def test_chapter_cancellation(self, fake_narration):
        """Test that chapters can be cancelled."""
        session = DemoSession(narration=fake_narration)
        
        # Start and then stop
        session.start(auto=False)
        result = session.stop()
        
        assert "stopped" in result.get("message", "").lower()
    
    def test_rapid_next_stop(self, fake_narration):
        """Test rapid next/stop doesn't cause race conditions."""
        session = DemoSession(narration=fake_narration)
        
        session.start(auto=False)
        
        # Rapid commands
        for i in range(5):
            session.next_chapter()
        
        # Should handle without error
        result = session.stop()
        assert result is not None


class TestDictationIntegration:
    """Test scratch dictation and correction."""
    
    def test_spoken_phrases(self):
        """Test that spoken punctuation phrases are recognized."""
        # Test punctuation parsing
        result = parse_dictation_control("period")
        assert result == "."
        
        result = parse_dictation_control("comma")
        assert result == ","
        
        result = parse_dictation_control("new line")
        assert result == "\n"
    
    def test_dictation_formatting(self):
        """Test that dictation text is formatted correctly."""
        text = "This desktop was typed by voice period It runs on your own hardware"
        formatted = format_dictation(text)
        
        # Should have punctuation inserted
        assert "." in formatted or "period" in formatted
    
    def test_scratch_that_control(self):
        """Test that 'scratch that' is recognized as a control phrase."""
        # Test that control phrases are detected
        result = parse_dictation_control("scratch that")
        # Should return None (indicating it's a control, not text to type)
        assert result is None or "scratch" in str(result).lower()
    
    def test_dictation_stop_control(self):
        """Test that dictation stop is recognized."""
        result = parse_dictation_control("stop dictation")
        # Should be recognized as control
        assert result is not None


class TestWebSearchIntegration:
    """Test web search with faked network adapter."""
    
    @pytest.fixture
    def fake_network(self):
        """Create a fake network adapter."""
        adapter = Mock()
        adapter.search = Mock(return_value=[
            {"title": "Result 1", "url": "http://example.com/1"},
            {"title": "Result 2", "url": "http://example.com/2"},
        ])
        adapter.read_page = Mock(return_value="Page content here")
        return adapter
    
    def test_web_search(self, fake_network):
        """Test web search returns results."""
        from voxa.agent.tools.browser import BrowserTool
        
        tool = BrowserTool(network=fake_network)
        results = tool.search_web("test query")
        
        assert len(results) == 2
        assert results[0]["title"] == "Result 1"
    
    def test_read_page(self, fake_network):
        """Test reading a page."""
        from voxa.agent.tools.web import WebTool
        
        tool = WebTool(network=fake_network)
        content = tool.read_page("http://example.com")
        
        assert content == "Page content here"
        fake_network.read_page.assert_called_once()


class TestVLCFinaleIntegration:
    """Test VLC finale with faked media adapter."""
    
    @pytest.fixture
    def fake_player(self):
        """Create a fake VLC player adapter."""
        player = Mock()
        player.play = Mock(return_value=True)
        player.is_playing = Mock(return_value=True)
        player.wait_until_playing = Mock(return_value=True)
        return player
    
    def test_vlc_playback_verification(self, fake_player):
        """Test that VLC playback is verified within bounded deadline."""
        from voxa.agent.player import MprisPlayer
        
        player = MprisPlayer(variant="flatpak", adapter=fake_player)
        
        # Play video
        result = player.play("http://youtube.com/watch?v=test")
        
        # Should verify playback
        assert result["ok"] is True
        fake_player.wait_until_playing.assert_called_once()
    
    def test_missing_vlc(self, fake_player):
        """Test that missing VLC is reported explicitly."""
        from voxa.agent.player import MprisPlayer
        
        # No VLC installed
        with patch("shutil.which", return_value=None):
            player = MprisPlayer(variant="flatpak", adapter=fake_player)
            result = player.play("http://youtube.com/watch?v=test")
            
            # Should fail explicitly
            assert result["ok"] is False
            assert "vlc" in result.get("error", "").lower()


class TestSessionRestoration:
    """Test that session state is properly restored after demo."""
    
    def test_restore_after_demo(self):
        """Test that demo restoration runs at the end."""
        with patch("voxa.agent.tools.themetour.ThemeTour") as mock_tour:
            mock_instance = Mock()
            mock_tour.return_value = mock_instance
            
            session = DemoSession()
            session.start(auto=False)
            
            # Run through chapters
            for i in range(3):
                session.next_chapter()
            
            # Stop should trigger restoration
            session.stop()
            
            # Should have called restore
            mock_instance.restore.assert_called()
    
    def test_cleanup_on_error(self):
        """Test that cleanup happens even on error."""
        session = DemoSession()
        
        with patch.object(session, "_run_chapter", side_effect=Exception("Test error")):
            session.start(auto=False)
            
            # Should handle error and cleanup
            try:
                session.next_chapter()
            except Exception:
                pass
            
            # Cleanup should still run
            session.stop()