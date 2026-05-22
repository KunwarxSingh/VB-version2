"""
Unit tests for signal handler functionality in chat_app.py
"""

import signal
import sys
import pytest
from unittest.mock import patch, MagicMock
import chat_app


def test_signal_handler_sets_shutdown_flag():
    """Test that signal_handler sets the _shutdown_requested flag."""
    # Reset the flag
    chat_app._shutdown_requested = False
    
    # Call signal handler
    chat_app.signal_handler(signal.SIGINT, None)
    
    # Verify flag is set
    assert chat_app._shutdown_requested is True


def test_signal_handler_prints_message(capsys):
    """Test that signal_handler prints an interrupt message."""
    # Reset the flag
    chat_app._shutdown_requested = False
    
    # Call signal handler
    chat_app.signal_handler(signal.SIGINT, None)
    
    # Capture stderr output
    captured = capsys.readouterr()
    
    # Verify message is printed to stderr
    assert "Interrupt received" in captured.err
    assert "Saving transcript" in captured.err


def test_signal_handler_registered_in_main():
    """Test that signal handler is registered in main function."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.OllamaClient') as mock_ollama:
                with patch('chat_app.BotEngine') as mock_engine:
                    with patch('signal.signal') as mock_signal:
                        # Setup mocks to raise SystemExit early
                        mock_parse.side_effect = SystemExit(1)

                        # Call main (will exit early due to mock)
                        try:
                            chat_app.main()
                        except SystemExit:
                            pass

                        # Verify signal.signal was called with SIGINT and signal_handler
                        mock_signal.assert_called_once_with(
                            signal.SIGINT,
                            chat_app.signal_handler
                        )


def test_conversation_loop_checks_shutdown_flag():
    """Test that conversation loop checks _shutdown_requested flag."""
    # This test verifies the loop condition includes the shutdown flag
    # We'll check the source code structure
    import inspect
    
    source = inspect.getsource(chat_app.main)
    
    # Verify the loop condition includes _shutdown_requested
    assert "_shutdown_requested" in source
    assert "is_call_ended()" in source


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
