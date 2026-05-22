"""
Unit tests for _generate_response method (Task 7.3).

Tests cover:
- Building system prompt and calling OllamaClient
- Including last 30 conversation messages as context
- Formatting messages with role="system", "user", "assistant"
- Using max_tokens=250, temperature=0.5
- Catching Ollama errors and returning fallback message
"""

import pytest
from unittest.mock import Mock, MagicMock
from bot_engine import BotEngine


class TestGenerateResponse:
    """Test _generate_response method."""
    
    def test_generate_response_calls_ollama_with_correct_parameters(self):
        """Test that _generate_response calls OllamaClient.generate with correct parameters."""
        config = {
            "agents": {
                "agent1": {
                    "system_prompt": "You are a helpful assistant."
                }
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        # Create mock OllamaClient
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Hello! How can I help you?")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        # Call _generate_response
        conversation_history = [
            {"role": "user", "content": "Hi there"}
        ]
        response = engine._generate_response("agent1", conversation_history)
        
        # Verify OllamaClient.generate was called
        assert mock_ollama.generate.called
        
        # Verify parameters
        call_args = mock_ollama.generate.call_args
        assert call_args.kwargs["temperature"] == 0.5
        assert call_args.kwargs["max_tokens"] == 250
        
        # Verify messages format
        messages = call_args.kwargs["messages"]
        assert len(messages) == 2  # system + user message
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Hi there"
    
    def test_generate_response_includes_system_prompt(self):
        """Test that _generate_response includes system prompt as first message."""
        config = {
            "agents": {
                "agent1": {
                    "system_prompt": "You are a helpful assistant."
                }
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = []
        engine._generate_response("agent1", conversation_history)
        
        # Verify system prompt is first message
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "You are a helpful assistant." in messages[0]["content"]
    
    def test_generate_response_formats_user_messages_correctly(self):
        """Test that user messages are formatted with role='user'."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = [
            {"role": "user", "content": "First message"},
            {"role": "user", "content": "Second message"}
        ]
        engine._generate_response("agent1", conversation_history)
        
        # Verify user messages are formatted correctly
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        user_messages = [m for m in messages if m["role"] == "user"]
        assert len(user_messages) == 2
        assert user_messages[0]["content"] == "First message"
        assert user_messages[1]["content"] == "Second message"
    
    def test_generate_response_formats_bot_messages_as_assistant(self):
        """Test that bot messages are formatted with role='assistant'."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = [
            {"role": "user", "content": "Hello"},
            {"role": "bot", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"}
        ]
        engine._generate_response("agent1", conversation_history)
        
        # Verify bot messages are formatted as assistant
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        assistant_messages = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_messages) == 1
        assert assistant_messages[0]["content"] == "Hi there!"
    
    def test_generate_response_includes_last_30_messages(self):
        """Test that only last 30 conversation messages are included."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        # Create 40 messages
        conversation_history = []
        for i in range(40):
            conversation_history.append({"role": "user", "content": f"Message {i}"})
        
        engine._generate_response("agent1", conversation_history)
        
        # Verify only last 30 messages are included (plus system prompt)
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        # Should be 1 system + 30 user messages = 31 total
        assert len(messages) == 31
        
        # Verify the messages are the last 30
        user_messages = [m for m in messages if m["role"] == "user"]
        assert len(user_messages) == 30
        assert user_messages[0]["content"] == "Message 10"  # First of last 30
        assert user_messages[-1]["content"] == "Message 39"  # Last message
    
    def test_generate_response_includes_all_messages_when_less_than_30(self):
        """Test that all messages are included when less than 30."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        # Create 5 messages
        conversation_history = [
            {"role": "user", "content": f"Message {i}"}
            for i in range(5)
        ]
        
        engine._generate_response("agent1", conversation_history)
        
        # Verify all 5 messages are included (plus system prompt)
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        assert len(messages) == 6  # 1 system + 5 user
    
    def test_generate_response_returns_fallback_on_ollama_error(self):
        """Test that fallback message is returned when Ollama fails."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(side_effect=Exception("Connection failed"))
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = [{"role": "user", "content": "Hello"}]
        response = engine._generate_response("agent1", conversation_history)
        
        # Verify fallback message is returned
        assert response == "माफ करें, कुछ technical issue आ गई।"
    
    def test_generate_response_returns_fallback_when_no_ollama_client(self):
        """Test that fallback message is returned when no OllamaClient is available."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables, ollama_client=None)
        
        conversation_history = [{"role": "user", "content": "Hello"}]
        response = engine._generate_response("agent1", conversation_history)
        
        # Verify fallback message is returned
        assert response == "माफ करें, कुछ technical issue आ गई।"
    
    def test_generate_response_returns_ollama_response(self):
        """Test that _generate_response returns the response from OllamaClient."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="This is the bot response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = [{"role": "user", "content": "Hello"}]
        response = engine._generate_response("agent1", conversation_history)
        
        # Verify the response is returned
        assert response == "This is the bot response"
    
    def test_generate_response_builds_system_prompt_correctly(self):
        """Test that _generate_response builds system prompt using _build_system_prompt."""
        config = {
            "agents": {
                "agent1": {
                    "system_prompt": "You are agent 1.",
                    "knowledge_base": ["Fact 1", "Fact 2"]
                }
            },
            "global_instructions": {
                "agent_persona": "You are helpful."
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = []
        engine._generate_response("agent1", conversation_history)
        
        # Verify system prompt includes all sections
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        system_prompt = messages[0]["content"]
        
        assert "You are helpful." in system_prompt
        assert "You are agent 1." in system_prompt
        assert "- Fact 1" in system_prompt
        assert "- Fact 2" in system_prompt
    
    def test_generate_response_handles_empty_conversation_history(self):
        """Test that _generate_response handles empty conversation history."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        mock_ollama = Mock()
        mock_ollama.generate = Mock(return_value="Response")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = []
        response = engine._generate_response("agent1", conversation_history)
        
        # Verify only system prompt is included
        messages = mock_ollama.generate.call_args.kwargs["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "system"
        assert response == "Response"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
