"""
Unit tests for two-signal routing implementation (Task 5.4).

Tests cover:
- _supervisor_signal method
- _agent_signal method
- _route method with conflict detection
- _log_conflict method
"""

import pytest
from unittest.mock import Mock, MagicMock
from bot_engine import BotEngine


class TestTwoSignalRouting:
    """Test two-signal routing with conflict detection."""
    
    def create_test_config(self):
        """Create a test bot configuration."""
        return {
            "agents": {
                "greeting_agent": {
                    "name": "Greeting Agent",
                    "description": "Greets users",
                    "system_prompt": "You are a greeting agent.",
                    "available_agents": ["info_agent", "closing_agent"],
                    "next_agent_description": "Route to info_agent if user asks for information"
                },
                "info_agent": {
                    "name": "Info Agent",
                    "description": "Provides information",
                    "system_prompt": "You provide information.",
                    "available_agents": ["closing_agent"],
                    "next_agent_description": "Route to closing_agent when done"
                },
                "closing_agent": {
                    "name": "Closing Agent",
                    "description": "Closes conversations",
                    "system_prompt": "You close conversations.",
                    "available_agents": [],
                    "metadata": {
                        "tools": [
                            {
                                "tool_id": "end_call",
                                "Final_Message_Prompt": "Thank you, goodbye!"
                            }
                        ]
                    }
                }
            },
            "supervisor_config": {
                "initial_agent": "greeting_agent",
                "system_prompt": "Route to the appropriate agent based on conversation."
            }
        }
    
    def test_supervisor_signal_returns_agent_name(self):
        """Test that _supervisor_signal returns a valid agent name."""
        config = self.create_test_config()
        variables = {}
        
        # Create mock OllamaClient
        mock_ollama = Mock()
        mock_ollama.quick_decision = Mock(return_value="info_agent")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        
        conversation_history = [
            {"role": "user", "content": "Hello"},
            {"role": "bot", "content": "Hi there!"}
        ]
        
        result = engine._supervisor_signal(conversation_history)
        
        assert result == "info_agent"
        assert mock_ollama.quick_decision.called
    
    def test_agent_signal_returns_agent_name(self):
        """Test that _agent_signal returns a valid agent name."""
        config = self.create_test_config()
        variables = {}
        
        # Create mock OllamaClient
        mock_ollama = Mock()
        mock_ollama.quick_decision = Mock(return_value="info_agent")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "greeting_agent"
        
        conversation_history = [
            {"role": "user", "content": "I need information"}
        ]
        
        result = engine._agent_signal(conversation_history)
        
        assert result == "info_agent"
        assert mock_ollama.quick_decision.called
    
    def test_agent_signal_returns_none_for_terminal_agent(self):
        """Test that _agent_signal returns None for terminal agents."""
        config = self.create_test_config()
        variables = {}
        
        mock_ollama = Mock()
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "closing_agent"
        
        conversation_history = [
            {"role": "user", "content": "Goodbye"}
        ]
        
        result = engine._agent_signal(conversation_history)
        
        # Terminal agent has empty available_agents, so should return None
        assert result is None
    
    def test_log_conflict_records_conflict(self):
        """Test that _log_conflict records routing conflicts."""
        config = self.create_test_config()
        variables = {}
        
        engine = BotEngine(config, variables)
        engine.current_agent = "greeting_agent"
        engine._turn_count = 5
        
        conversation_history = [
            {"role": "user", "content": "I need help with something"}
        ]
        
        # Log a conflict
        engine._log_conflict("info_agent", "closing_agent", conversation_history, note="Test conflict")
        
        # Check that conflict was recorded
        assert len(engine.routing_conflicts) == 1
        conflict = engine.routing_conflicts[0]
        
        assert conflict["turn"] == 5
        assert conflict["current_agent"] == "greeting_agent"
        assert conflict["supervisor_pick"] == "info_agent"
        assert conflict["agent_pick"] == "closing_agent"
        assert conflict["last_user_msg"] == "I need help with something"
        assert conflict["note"] == "Test conflict"
    
    def test_route_returns_supervisor_pick_when_no_conflict(self):
        """Test that _route returns supervisor's pick when there's no conflict."""
        config = self.create_test_config()
        variables = {}
        
        # Create mock OllamaClient
        mock_ollama = Mock()
        # Both supervisor and agent agree on info_agent
        mock_ollama.quick_decision = Mock(return_value="info_agent")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "greeting_agent"
        
        conversation_history = [
            {"role": "user", "content": "I need information"}
        ]
        
        result = engine._route(conversation_history)
        
        assert result == "info_agent"
        # No conflict should be logged
        assert len(engine.routing_conflicts) == 0
    
    def test_route_logs_conflict_when_signals_differ(self):
        """Test that _route logs conflict when supervisor and agent signals differ."""
        config = self.create_test_config()
        variables = {}
        
        # Create mock OllamaClient
        mock_ollama = Mock()
        # Supervisor picks info_agent, agent picks closing_agent
        call_count = [0]
        
        def mock_decision(prompt, max_tokens):
            call_count[0] += 1
            if call_count[0] == 1:  # First call is supervisor
                return "info_agent"
            else:  # Second call is agent
                return "closing_agent"
        
        mock_ollama.quick_decision = Mock(side_effect=mock_decision)
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "greeting_agent"
        engine._turn_count = 3
        
        conversation_history = [
            {"role": "user", "content": "I need information"}
        ]
        
        result = engine._route(conversation_history)
        
        # Supervisor has final say
        assert result == "info_agent"
        # Conflict should be logged
        assert len(engine.routing_conflicts) == 1
        conflict = engine.routing_conflicts[0]
        assert conflict["supervisor_pick"] == "info_agent"
        assert conflict["agent_pick"] == "closing_agent"
    
    def test_route_stays_on_terminal_agent(self):
        """Test that _route doesn't route away from terminal agents."""
        config = self.create_test_config()
        variables = {}
        
        mock_ollama = Mock()
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "closing_agent"
        
        conversation_history = [
            {"role": "user", "content": "Goodbye"}
        ]
        
        result = engine._route(conversation_history)
        
        # Should stay on closing_agent (terminal agent)
        assert result == "closing_agent"
        # OllamaClient should not be called
        assert not mock_ollama.quick_decision.called
    
    def test_route_fallback_to_initial_agent_for_nonexistent_agent(self):
        """Test that _route falls back to initial_agent if supervisor picks non-existent agent."""
        config = self.create_test_config()
        variables = {}
        
        # Create mock OllamaClient that returns non-existent agent
        mock_ollama = Mock()
        mock_ollama.quick_decision = Mock(return_value="nonexistent_agent")
        
        engine = BotEngine(config, variables, ollama_client=mock_ollama)
        engine.current_agent = "greeting_agent"
        
        conversation_history = [
            {"role": "user", "content": "Hello"}
        ]
        
        result = engine._route(conversation_history)
        
        # Should fallback to initial_agent
        assert result == "greeting_agent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
