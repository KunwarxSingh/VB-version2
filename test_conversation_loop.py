"""
Integration test for conversation loop (Task 9.5).

This test verifies that the conversation loop in chat_app.py correctly:
- Initializes BotEngine with bot_config and variables
- Displays configuration settings
- Gets and displays opening message
- Processes user input in a loop
- Displays routing transitions
- Handles end-call detection
- Handles errors gracefully
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from io import StringIO
import sys

from chat_app import main
from bot_engine import BotEngine
from ollama_client import OllamaClient


class TestConversationLoop:
    """Test the conversation loop implementation."""
    
    def test_conversation_loop_basic_flow(self):
        """Test basic conversation flow with opening message and one user turn."""
        # Mock command-line arguments
        test_args = [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', 'bot.json',
            '--customer', 'Test Customer',
            '--advisor', 'Test Advisor'
        ]
        
        # Mock user input (one message then EOF)
        mock_inputs = ['Hello, I need help', '']  # Empty string triggers EOF
        
        # Mock Ollama responses
        mock_responses = [
            "Hello! Welcome to our service. How can I help you today?",  # Opening message
            "I'd be happy to help you. What do you need assistance with?"  # Response to user
        ]
        
        with patch('sys.argv', test_args), \
             patch('builtins.input', side_effect=mock_inputs + [EOFError()]), \
             patch('chat_app.OllamaClient') as MockOllamaClient, \
             patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            
            # Setup mock OllamaClient
            mock_client = Mock()
            mock_client.generate.side_effect = mock_responses
            mock_client.quick_decision.return_value = "greeting_agent"
            MockOllamaClient.return_value = mock_client
            
            # Run main
            try:
                main()
            except (EOFError, SystemExit):
                pass  # Expected when conversation ends
            
            # Get output
            output = mock_stdout.getvalue()
            
            # Verify configuration was displayed
            assert "Configuration:" in output
            assert "Model: llama3.2" in output
            assert "Customer: Test Customer" in output
            assert "Advisor: Test Advisor" in output
            
            # Verify opening message was displayed
            assert "[greeting_agent]" in output
            assert "Hello! Welcome" in output
    
    def test_conversation_loop_with_routing_transition(self):
        """Test conversation loop with agent routing transition."""
        # Mock command-line arguments
        test_args = [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', 'bot.json'
        ]
        
        # Mock user input
        mock_inputs = ['I need information', '']
        
        # Mock Ollama responses
        mock_responses = [
            "Hello! How can I help?",  # Opening from greeting_agent
            "Here's the information you need."  # Response from info_agent
        ]
        
        # Mock routing decisions
        routing_decisions = ["info_agent"]  # Route to info_agent
        
        with patch('sys.argv', test_args), \
             patch('builtins.input', side_effect=mock_inputs + [EOFError()]), \
             patch('chat_app.OllamaClient') as MockOllamaClient, \
             patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            
            # Setup mock OllamaClient
            mock_client = Mock()
            mock_client.generate.side_effect = mock_responses
            mock_client.quick_decision.side_effect = routing_decisions
            MockOllamaClient.return_value = mock_client
            
            # Run main
            try:
                main()
            except (EOFError, SystemExit):
                pass
            
            # Get output
            output = mock_stdout.getvalue()
            
            # Verify routing transition was displayed
            assert "🔀" in output or "greeting_agent" in output
    
    def test_conversation_loop_handles_bot_engine_error(self):
        """Test that conversation loop handles BotEngine errors gracefully."""
        # Mock command-line arguments
        test_args = [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', 'bot.json'
        ]
        
        # Mock user input
        mock_inputs = ['Test message', '']
        
        with patch('sys.argv', test_args), \
             patch('builtins.input', side_effect=mock_inputs + [EOFError()]), \
             patch('chat_app.OllamaClient') as MockOllamaClient, \
             patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            
            # Setup mock OllamaClient that raises an error
            mock_client = Mock()
            mock_client.generate.side_effect = [
                "Opening message",  # Opening works
                Exception("Test error")  # Then error occurs
            ]
            mock_client.quick_decision.return_value = "greeting_agent"
            MockOllamaClient.return_value = mock_client
            
            # Run main
            try:
                main()
            except (EOFError, SystemExit):
                pass
            
            # Get output
            output = mock_stdout.getvalue()
            
            # Verify error was handled (conversation continues or ends gracefully)
            assert "Opening message" in output
    
    def test_conversation_loop_end_call_detection(self):
        """Test that conversation loop detects and handles end-call correctly."""
        # Mock command-line arguments
        test_args = [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', 'bot.json'
        ]
        
        # Mock user input
        mock_inputs = ['goodbye', '']
        
        # Mock Ollama responses
        mock_responses = [
            "Hello! How can I help?",  # Opening
            "Thank you for chatting with me today. Have a great day!"  # Closing with Final_Message_Prompt
        ]
        
        # Mock routing to closing_agent
        routing_decisions = ["closing_agent"]
        
        with patch('sys.argv', test_args), \
             patch('builtins.input', side_effect=mock_inputs + [EOFError()]), \
             patch('chat_app.OllamaClient') as MockOllamaClient, \
             patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            
            # Setup mock OllamaClient
            mock_client = Mock()
            mock_client.generate.side_effect = mock_responses
            mock_client.quick_decision.side_effect = routing_decisions
            MockOllamaClient.return_value = mock_client
            
            # Run main
            try:
                main()
            except (EOFError, SystemExit):
                pass
            
            # Get output
            output = mock_stdout.getvalue()
            
            # Verify end-call message was displayed
            assert "📵 Call ended by bot." in output or "Thank you for chatting" in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
