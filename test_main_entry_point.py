"""
Unit tests for main entry point in chat_app.py

This test file verifies that the main() function correctly orchestrates:
- Parse args
- Load config
- Validate config
- Run conversation loop
- Generate transcript

Task 10.4: Implement main entry point
Requirements: 11.7, 11.8, 11.9
"""

import pytest
import sys
from unittest.mock import patch, MagicMock, call
from datetime import datetime
import chat_app


def test_main_orchestration_flow():
    """
    Test that main() orchestrates all components in the correct order:
    1. Parse arguments
    2. Load bot config
    3. Validate bot config
    4. Initialize OllamaClient
    5. Initialize BotEngine
    6. Run conversation loop
    7. Generate transcript
    """
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config') as mock_validate:
                with patch('chat_app.OllamaClient') as mock_ollama_class:
                    with patch('chat_app.BotEngine') as mock_engine_class:
                        with patch('chat_app.generate_transcript') as mock_transcript:
                            with patch('chat_app.get_user_input') as mock_input:
                                with patch('signal.signal'):
                                    # Setup mocks
                                    mock_args = MagicMock()
                                    mock_args.model = "llama3.2"
                                    mock_args.bot_config = "bot.json"
                                    mock_args.customer = "Test Customer"
                                    mock_args.advisor = "Test Advisor"
                                    mock_parse.return_value = mock_args
                                    
                                    mock_config = {"agents": {}, "supervisor_config": {"initial_agent": "test"}}
                                    mock_load.return_value = mock_config
                                    
                                    mock_ollama = MagicMock()
                                    mock_ollama_class.return_value = mock_ollama
                                    
                                    mock_engine = MagicMock()
                                    mock_engine.get_opening_message.return_value = ("Hello!", "greeting_agent")
                                    mock_engine.is_call_ended.return_value = True  # End immediately
                                    mock_engine_class.return_value = mock_engine
                                    
                                    # Run main
                                    chat_app.main()
                                    
                                    # Verify orchestration order
                                    mock_parse.assert_called_once()
                                    mock_load.assert_called_once_with("bot.json")
                                    mock_validate.assert_called_once_with(mock_config)
                                    mock_ollama_class.assert_called_once_with(model="llama3.2")
                                    mock_engine_class.assert_called_once()
                                    mock_engine.get_opening_message.assert_called_once()
                                    mock_transcript.assert_called_once()


def test_main_passes_variables_to_bot_engine():
    """Test that main() passes template variables from args to BotEngine."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config'):
                with patch('chat_app.OllamaClient') as mock_ollama_class:
                    with patch('chat_app.BotEngine') as mock_engine_class:
                        with patch('chat_app.generate_transcript'):
                            with patch('signal.signal'):
                                # Setup mocks
                                mock_args = MagicMock()
                                mock_args.model = "llama3.2"
                                mock_args.bot_config = "bot.json"
                                mock_args.customer = "Rajesh Kumar"
                                mock_args.advisor = "Amit Sharma"
                                mock_parse.return_value = mock_args
                                
                                mock_config = {"agents": {}, "supervisor_config": {"initial_agent": "test"}}
                                mock_load.return_value = mock_config
                                
                                mock_ollama = MagicMock()
                                mock_ollama_class.return_value = mock_ollama
                                
                                mock_engine = MagicMock()
                                mock_engine.get_opening_message.return_value = ("Hello!", "greeting_agent")
                                mock_engine.is_call_ended.return_value = True
                                mock_engine_class.return_value = mock_engine
                                
                                # Run main
                                chat_app.main()
                                
                                # Verify BotEngine was initialized with correct variables
                                call_args = mock_engine_class.call_args
                                assert call_args[1]['bot_config'] == mock_config
                                assert call_args[1]['variables'] == {
                                    "customer_name": "Rajesh Kumar",
                                    "advisor_name": "Amit Sharma"
                                }
                                assert call_args[1]['ollama_client'] == mock_ollama


def test_main_handles_config_load_error():
    """Test that main() exits with error when config loading fails."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('signal.signal'):
                # Setup mocks
                mock_args = MagicMock()
                mock_args.bot_config = "nonexistent.json"
                mock_parse.return_value = mock_args
                
                mock_load.side_effect = FileNotFoundError("File not found")
                
                # Run main and expect SystemExit
                with pytest.raises(SystemExit) as exc_info:
                    chat_app.main()
                
                assert exc_info.value.code == 1


def test_main_handles_config_validation_error():
    """Test that main() exits with error when config validation fails."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config') as mock_validate:
                with patch('signal.signal'):
                    # Setup mocks
                    mock_args = MagicMock()
                    mock_args.bot_config = "bot.json"
                    mock_parse.return_value = mock_args
                    
                    mock_config = {"invalid": "config"}
                    mock_load.return_value = mock_config
                    
                    mock_validate.side_effect = ValueError("Missing required field")
                    
                    # Run main and expect SystemExit
                    with pytest.raises(SystemExit) as exc_info:
                        chat_app.main()
                    
                    assert exc_info.value.code == 1


def test_main_handles_bot_engine_initialization_error():
    """Test that main() exits with error when BotEngine initialization fails."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config'):
                with patch('chat_app.OllamaClient') as mock_ollama_class:
                    with patch('chat_app.BotEngine') as mock_engine_class:
                        with patch('signal.signal'):
                            # Setup mocks
                            mock_args = MagicMock()
                            mock_args.model = "llama3.2"
                            mock_args.bot_config = "bot.json"
                            mock_args.customer = "Test"
                            mock_args.advisor = "Test"
                            mock_parse.return_value = mock_args
                            
                            mock_config = {"agents": {}, "supervisor_config": {"initial_agent": "test"}}
                            mock_load.return_value = mock_config
                            
                            mock_ollama = MagicMock()
                            mock_ollama_class.return_value = mock_ollama
                            
                            mock_engine_class.side_effect = ValueError("Invalid configuration")
                            
                            # Run main and expect SystemExit
                            with pytest.raises(SystemExit) as exc_info:
                                chat_app.main()
                            
                            assert exc_info.value.code == 1


def test_main_displays_configuration_settings(capsys):
    """Test that main() displays configuration settings to stdout."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config'):
                with patch('chat_app.OllamaClient') as mock_ollama_class:
                    with patch('chat_app.BotEngine') as mock_engine_class:
                        with patch('chat_app.generate_transcript'):
                            with patch('signal.signal'):
                                # Setup mocks
                                mock_args = MagicMock()
                                mock_args.model = "llama3.2"
                                mock_args.bot_config = "test_bot.json"
                                mock_args.customer = "John Doe"
                                mock_args.advisor = "Jane Smith"
                                mock_parse.return_value = mock_args
                                
                                mock_config = {"agents": {}, "supervisor_config": {"initial_agent": "test"}}
                                mock_load.return_value = mock_config
                                
                                mock_ollama = MagicMock()
                                mock_ollama_class.return_value = mock_ollama
                                
                                mock_engine = MagicMock()
                                mock_engine.get_opening_message.return_value = ("Hello!", "greeting_agent")
                                mock_engine.is_call_ended.return_value = True
                                mock_engine_class.return_value = mock_engine
                                
                                # Run main
                                chat_app.main()
                                
                                # Capture stdout
                                captured = capsys.readouterr()
                                
                                # Verify configuration is displayed
                                assert "Configuration:" in captured.out
                                assert "Model: llama3.2" in captured.out
                                assert "Bot Config: test_bot.json" in captured.out
                                assert "Customer: John Doe" in captured.out
                                assert "Advisor: Jane Smith" in captured.out


def test_main_has_name_guard():
    """Test that chat_app.py has the if __name__ == '__main__': main() guard."""
    import inspect
    
    # Read the source file
    source_file = inspect.getsourcefile(chat_app)
    with open(source_file, 'r') as f:
        source = f.read()
    
    # Verify the guard exists
    assert 'if __name__ == "__main__":' in source
    assert 'main()' in source


def test_main_initializes_global_variables():
    """Test that main() initializes global variables for transcript generation."""
    with patch('chat_app.parse_arguments') as mock_parse:
        with patch('chat_app.load_bot_config') as mock_load:
            with patch('chat_app.validate_bot_config'):
                with patch('chat_app.OllamaClient') as mock_ollama_class:
                    with patch('chat_app.BotEngine') as mock_engine_class:
                        with patch('chat_app.generate_transcript'):
                            with patch('signal.signal'):
                                # Setup mocks
                                mock_args = MagicMock()
                                mock_args.model = "llama3.2"
                                mock_args.bot_config = "bot.json"
                                mock_args.customer = "Test"
                                mock_args.advisor = "Test"
                                mock_parse.return_value = mock_args
                                
                                mock_config = {"agents": {}, "supervisor_config": {"initial_agent": "test"}}
                                mock_load.return_value = mock_config
                                
                                mock_ollama = MagicMock()
                                mock_ollama_class.return_value = mock_ollama
                                
                                mock_engine = MagicMock()
                                mock_engine.get_opening_message.return_value = ("Hello!", "greeting_agent")
                                mock_engine.is_call_ended.return_value = True
                                mock_engine_class.return_value = mock_engine
                                
                                # Run main
                                chat_app.main()
                                
                                # Verify global variables are initialized
                                assert chat_app._start_time is not None
                                assert isinstance(chat_app._start_time, datetime)
                                assert isinstance(chat_app._conversation_events, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
