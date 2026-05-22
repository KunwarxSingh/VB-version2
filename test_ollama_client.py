"""
Unit tests for OllamaClient class.

Tests cover initialization, request formatting, response parsing,
error handling, and the quick_decision method.
"""

import pytest
import requests
from unittest.mock import Mock, patch, MagicMock
from ollama_client import OllamaClient


class TestOllamaClientInit:
    """Tests for OllamaClient initialization."""
    
    def test_init_with_defaults(self):
        """Test initialization with default base_url."""
        client = OllamaClient(model="llama3.2")
        assert client.model == "llama3.2"
        assert client.base_url == "http://localhost:11434"
    
    def test_init_with_custom_base_url(self):
        """Test initialization with custom base_url."""
        client = OllamaClient(model="mistral", base_url="http://custom:8080")
        assert client.model == "mistral"
        assert client.base_url == "http://custom:8080"


class TestFormatRequest:
    """Tests for _format_request method."""
    
    def test_format_request_basic(self):
        """Test basic request formatting."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        result = client._format_request(messages, temperature=0.5, max_tokens=250)
        
        assert result["model"] == "llama3.2"
        assert result["messages"] == messages
        assert result["stream"] is False
        assert result["temperature"] == 0.5
        assert result["max_tokens"] == 250
    
    def test_format_request_multiple_messages(self):
        """Test request formatting with multiple messages."""
        client = OllamaClient(model="qwen")
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"}
        ]
        
        result = client._format_request(messages, temperature=0.0, max_tokens=100)
        
        assert result["messages"] == messages
        assert len(result["messages"]) == 4
    
    def test_format_request_temperature_range(self):
        """Test request formatting with different temperature values."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Test"}]
        
        # Test minimum temperature
        result = client._format_request(messages, temperature=0.0, max_tokens=50)
        assert result["temperature"] == 0.0
        
        # Test maximum temperature
        result = client._format_request(messages, temperature=2.0, max_tokens=50)
        assert result["temperature"] == 2.0
    
    def test_format_request_max_tokens_range(self):
        """Test request formatting with different max_tokens values."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Test"}]
        
        # Test minimum max_tokens
        result = client._format_request(messages, temperature=0.5, max_tokens=1)
        assert result["max_tokens"] == 1
        
        # Test maximum max_tokens
        result = client._format_request(messages, temperature=0.5, max_tokens=4096)
        assert result["max_tokens"] == 4096


class TestParseResponse:
    """Tests for _parse_response method."""
    
    def test_parse_response_valid(self):
        """Test parsing valid Ollama response."""
        client = OllamaClient(model="llama3.2")
        response_json = {
            "message": {
                "content": "This is the generated text"
            }
        }
        
        result = client._parse_response(response_json)
        assert result == "This is the generated text"
    
    def test_parse_response_empty_content(self):
        """Test parsing response with empty content."""
        client = OllamaClient(model="llama3.2")
        response_json = {
            "message": {
                "content": ""
            }
        }
        
        result = client._parse_response(response_json)
        assert result == ""
    
    def test_parse_response_missing_message(self):
        """Test parsing response with missing message field."""
        client = OllamaClient(model="llama3.2")
        response_json = {"other_field": "value"}
        
        with pytest.raises(ValueError, match="Invalid Ollama response format"):
            client._parse_response(response_json)
    
    def test_parse_response_missing_content(self):
        """Test parsing response with missing content field."""
        client = OllamaClient(model="llama3.2")
        response_json = {
            "message": {
                "role": "assistant"
            }
        }
        
        with pytest.raises(ValueError, match="Invalid Ollama response format"):
            client._parse_response(response_json)
    
    def test_parse_response_none_value(self):
        """Test parsing response with None value."""
        client = OllamaClient(model="llama3.2")
        
        with pytest.raises(ValueError, match="Invalid Ollama response format"):
            client._parse_response(None)


class TestGenerate:
    """Tests for generate method."""
    
    @patch('ollama_client.requests.post')
    def test_generate_success(self, mock_post):
        """Test successful generation."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        # Mock successful response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Generated response"}
        }
        mock_post.return_value = mock_response
        
        result = client.generate(messages)
        
        assert result == "Generated response"
        mock_post.assert_called_once()
        
        # Verify request parameters
        call_args = mock_post.call_args
        assert call_args[1]['timeout'] == 120
        assert call_args[0][0] == "http://localhost:11434/api/chat"
    
    @patch('ollama_client.requests.post')
    def test_generate_with_custom_parameters(self, mock_post):
        """Test generation with custom temperature and max_tokens."""
        client = OllamaClient(model="mistral")
        messages = [{"role": "user", "content": "Test"}]
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Response"}
        }
        mock_post.return_value = mock_response
        
        result = client.generate(
            messages, 
            temperature=0.8, 
            max_tokens=500, 
            timeout=60
        )
        
        assert result == "Response"
        
        # Verify payload
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['temperature'] == 0.8
        assert payload['max_tokens'] == 500
        assert call_args[1]['timeout'] == 60
    
    @patch('ollama_client.requests.post')
    def test_generate_connection_error(self, mock_post):
        """Test handling of connection error when Ollama is not running."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")
        
        with pytest.raises(ConnectionError, match="Ollama is not running"):
            client.generate(messages)
    
    @patch('ollama_client.requests.post')
    def test_generate_timeout_error(self, mock_post):
        """Test handling of timeout error."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        mock_post.side_effect = requests.exceptions.Timeout("Request timed out")
        
        with pytest.raises(TimeoutError, match="Ollama request timed out after 120 seconds"):
            client.generate(messages)
    
    @patch('ollama_client.requests.post')
    def test_generate_http_error_4xx(self, mock_post):
        """Test handling of HTTP 4xx error."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.text = "Bad request"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_post.return_value = mock_response
        
        with pytest.raises(requests.HTTPError, match="Ollama returned error status 400"):
            client.generate(messages)
    
    @patch('ollama_client.requests.post')
    def test_generate_http_error_5xx(self, mock_post):
        """Test handling of HTTP 5xx error."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_post.return_value = mock_response
        
        with pytest.raises(requests.HTTPError, match="Ollama returned error status 500"):
            client.generate(messages)
    
    @patch('ollama_client.requests.post')
    def test_generate_invalid_response_format(self, mock_post):
        """Test handling of invalid response format."""
        client = OllamaClient(model="llama3.2")
        messages = [{"role": "user", "content": "Hello"}]
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"invalid": "structure"}
        mock_post.return_value = mock_response
        
        with pytest.raises(ValueError, match="Invalid Ollama response format"):
            client.generate(messages)


class TestQuickDecision:
    """Tests for quick_decision method."""
    
    @patch('ollama_client.requests.post')
    def test_quick_decision_uses_temperature_zero(self, mock_post):
        """Test that quick_decision uses temperature=0.0."""
        client = OllamaClient(model="llama3.2")
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "greeting_agent"}
        }
        mock_post.return_value = mock_response
        
        result = client.quick_decision("Which agent?")
        
        assert result == "greeting_agent"
        
        # Verify temperature is 0.0
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['temperature'] == 0.0
    
    @patch('ollama_client.requests.post')
    def test_quick_decision_default_max_tokens(self, mock_post):
        """Test that quick_decision uses default max_tokens=20."""
        client = OllamaClient(model="llama3.2")
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "agent_name"}
        }
        mock_post.return_value = mock_response
        
        result = client.quick_decision("Decide")
        
        # Verify max_tokens is 20
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['max_tokens'] == 20
    
    @patch('ollama_client.requests.post')
    def test_quick_decision_custom_max_tokens(self, mock_post):
        """Test quick_decision with custom max_tokens."""
        client = OllamaClient(model="llama3.2")
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "response"}
        }
        mock_post.return_value = mock_response
        
        result = client.quick_decision("Prompt", max_tokens=50)
        
        # Verify custom max_tokens
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['max_tokens'] == 50
    
    @patch('ollama_client.requests.post')
    def test_quick_decision_formats_as_user_message(self, mock_post):
        """Test that quick_decision formats prompt as user message."""
        client = OllamaClient(model="llama3.2")
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "result"}
        }
        mock_post.return_value = mock_response
        
        result = client.quick_decision("Test prompt")
        
        # Verify message format
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['messages'] == [{"role": "user", "content": "Test prompt"}]
    
    @patch('ollama_client.requests.post')
    def test_quick_decision_connection_error(self, mock_post):
        """Test that quick_decision propagates connection errors."""
        client = OllamaClient(model="llama3.2")
        
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")
        
        with pytest.raises(ConnectionError, match="Ollama is not running"):
            client.quick_decision("Prompt")


class TestEndToEnd:
    """End-to-end integration tests."""
    
    @patch('ollama_client.requests.post')
    def test_multiple_messages_conversation(self, mock_post):
        """Test generating response with conversation history."""
        client = OllamaClient(model="llama3.2")
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "Tell me about Python"}
        ]
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Python is a programming language..."}
        }
        mock_post.return_value = mock_response
        
        result = client.generate(messages, temperature=0.5, max_tokens=250)
        
        assert result == "Python is a programming language..."
        
        # Verify all messages were sent
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert len(payload['messages']) == 4
        assert payload['messages'][0]['role'] == 'system'
        assert payload['messages'][-1]['content'] == 'Tell me about Python'
