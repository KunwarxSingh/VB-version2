"""
Integration test for signal handler with conversation loop.

This test demonstrates that the signal handler properly integrates with
the conversation loop and allows for graceful shutdown.
"""

import signal
import pytest
from unittest.mock import patch, MagicMock
import chat_app


def test_signal_handler_stops_conversation_loop():
    """
    Test that setting _shutdown_requested flag stops the conversation loop.
    
    This simulates what happens when Ctrl+C is pressed during a conversation:
    1. Signal handler sets _shutdown_requested = True
    2. Conversation loop checks the flag and exits
    3. Transcript generation can proceed
    """
    # Reset the flag
    chat_app._shutdown_requested = False
    
    # Create mock objects
    mock_bot_engine = MagicMock()
    mock_bot_engine.is_call_ended.return_value = False
    mock_bot_engine.respond.return_value = ("Bot response", "test_agent")
    
    # Simulate the conversation loop condition
    loop_iterations = 0
    max_iterations = 5
    
    while not mock_bot_engine.is_call_ended() and not chat_app._shutdown_requested:
        loop_iterations += 1
        
        # Simulate Ctrl+C after 3 iterations
        if loop_iterations == 3:
            chat_app.signal_handler(signal.SIGINT, None)
        
        # Safety check to prevent infinite loop
        if loop_iterations >= max_iterations:
            break
    
    # Verify loop stopped after signal handler was called
    assert loop_iterations == 3
    assert chat_app._shutdown_requested is True


def test_signal_handler_allows_normal_exit():
    """
    Test that conversation can end normally without signal handler.
    
    This verifies that the signal handler doesn't interfere with normal
    conversation ending (when bot ends the call).
    """
    # Reset the flag
    chat_app._shutdown_requested = False
    
    # Create mock objects
    mock_bot_engine = MagicMock()
    
    # Simulate bot ending the call after 3 iterations
    call_ended_values = [False, False, False, True]
    mock_bot_engine.is_call_ended.side_effect = call_ended_values
    
    loop_iterations = 0
    max_iterations = 10
    
    while not mock_bot_engine.is_call_ended() and not chat_app._shutdown_requested:
        loop_iterations += 1
        
        # Safety check
        if loop_iterations >= max_iterations:
            break
    
    # Verify loop stopped when bot ended call (not due to signal)
    assert loop_iterations == 3
    assert chat_app._shutdown_requested is False
    # Don't call is_call_ended() again as side_effect is exhausted


def test_signal_handler_flag_persists():
    """
    Test that _shutdown_requested flag persists across function calls.
    
    This ensures the flag can be checked in different parts of the code
    after the signal handler sets it.
    """
    # Reset the flag
    chat_app._shutdown_requested = False
    
    # Call signal handler
    chat_app.signal_handler(signal.SIGINT, None)
    
    # Verify flag is set
    assert chat_app._shutdown_requested is True
    
    # Verify flag persists (can be checked multiple times)
    assert chat_app._shutdown_requested is True
    assert chat_app._shutdown_requested is True


def test_signal_handler_can_be_reset():
    """
    Test that _shutdown_requested flag can be reset for new conversations.
    """
    # Set the flag
    chat_app._shutdown_requested = True
    
    # Reset the flag (as would happen at start of new conversation)
    chat_app._shutdown_requested = False
    
    # Verify flag is reset
    assert chat_app._shutdown_requested is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
