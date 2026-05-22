"""
Integration test for main entry point with actual bot.json

This test verifies that the main() function can successfully:
- Load the example bot.json file
- Initialize all components
- Handle the conversation flow

Task 10.4: Implement main entry point
Requirements: 11.7, 11.8, 11.9
"""

import pytest
import sys
from unittest.mock import patch, MagicMock
import chat_app


def test_main_with_actual_bot_json():
    """
    Integration test: Verify main() works with the actual bot.json file.
    
    This test mocks only the Ollama client and user input to avoid
    requiring a running Ollama instance, but uses the real bot.json
    configuration file.
    """
    with patch('chat_app.OllamaClient') as mock_ollama_class:
        with patch('chat_app.get_user_input') as mock_input:
            with patch('signal.signal'):
                with patch('sys.argv', ['chat_app.py', '--model', 'llama3.2']):
                    # Setup mock Ollama client
                    mock_ollama = MagicMock()
                    mock_ollama.generate.return_value = "Hello! How can I help you today?"
                    mock_ollama.quick_decision.return_value = "info_agent"
                    mock_ollama_class.return_value = mock_ollama
                    
                    # Setup mock user input to end conversation immediately
                    mock_input.side_effect = EOFError("User ended conversation")
                    
                    # Run main - should not raise any exceptions
                    try:
                        chat_app.main()
                    except EOFError:
                        # Expected - user ended conversation
                        pass
                    
                    # Verify OllamaClient was initialized
                    mock_ollama_class.assert_called_once_with(model='llama3.2')
                    
                    # Verify opening message was generated
                    assert mock_ollama.generate.called


def test_main_with_custom_arguments():
    """
    Integration test: Verify main() works with custom command-line arguments.
    """
    with patch('chat_app.OllamaClient') as mock_ollama_class:
        with patch('chat_app.get_user_input') as mock_input:
            with patch('signal.signal'):
                with patch('sys.argv', [
                    'chat_app.py',
                    '--model', 'mistral',
                    '--bot-config', 'bot.json',
                    '--customer', 'Test Customer',
                    '--advisor', 'Test Advisor'
                ]):
                    # Setup mock Ollama client
                    mock_ollama = MagicMock()
                    mock_ollama.generate.return_value = "Hello Test Customer!"
                    mock_ollama.quick_decision.return_value = "info_agent"
                    mock_ollama_class.return_value = mock_ollama
                    
                    # Setup mock user input to end conversation immediately
                    mock_input.side_effect = EOFError("User ended conversation")
                    
                    # Run main - should not raise any exceptions
                    try:
                        chat_app.main()
                    except EOFError:
                        # Expected - user ended conversation
                        pass
                    
                    # Verify OllamaClient was initialized with correct model
                    mock_ollama_class.assert_called_once_with(model='mistral')


def test_main_without_required_model_argument():
    """
    Test that main() exits with error when --model argument is missing.
    """
    with patch('signal.signal'):
        with patch('sys.argv', ['chat_app.py']):
            # Run main and expect SystemExit
            with pytest.raises(SystemExit) as exc_info:
                chat_app.main()
            
            # argparse exits with code 2 for missing required arguments
            assert exc_info.value.code in [1, 2]


def test_main_with_nonexistent_bot_config():
    """
    Test that main() exits with error when bot config file doesn't exist.
    """
    with patch('signal.signal'):
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', 'nonexistent_file.json'
        ]):
            # Run main and expect SystemExit
            with pytest.raises(SystemExit) as exc_info:
                chat_app.main()
            
            assert exc_info.value.code == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
