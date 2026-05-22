"""
Test the public API methods of BotEngine.

This test file verifies that the public API methods (get_opening_message, respond,
is_call_ended, routing_conflicts, ending_agent) work correctly.
"""

import pytest
from unittest.mock import Mock, MagicMock
from bot_engine import BotEngine


class TestPublicAPIMethods:
    """Test suite for BotEngine public API methods."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.bot_config = {
            "supervisor_config": {
                "initial_agent": "greeting_agent",
                "system_prompt": "Route to appropriate agent"
            },
            "agents": {
                "greeting_agent": {
                    "name": "Greeting Agent",
                    "description": "Greets users",
                    "system_prompt": "You are a friendly greeter",
                    "available_agents": ["info_agent", "closing_agent"],
                    "next_agent_description": "Route to info_agent for questions"
                },
                "info_agent": {
                    "name": "Info Agent",
                    "description": "Provides information",
                    "system_prompt": "You provide helpful information",
                    "available_agents": ["closing_agent"],
                    "next_agent_description": "Route to closing_agent when done"
                },
                "closing_agent": {
                    "name": "Closing Agent",
                    "description": "Ends conversations",
                    "system_prompt": "You end conversations politely",
                    "available_agents": [],
                    "metadata": {
                        "tools": [
                            {
                                "tool_id": "end_call",
                                "Final_Message_Prompt": "Thank you, bye!"
                            }
                        ]
                    }
                }
            }
        }
        
        self.variables = {"customer_name": "Test User"}
        
        # Create mock OllamaClient
        self.mock_ollama = Mock()
        
    def test_get_opening_message_returns_tuple(self):
        """Test that get_opening_message returns a tuple of (message, agent_name)."""
        # Mock the generate method to return a greeting
        self.mock_ollama.generate.return_value = "Hello! How can I help you?"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        message, agent_name = engine.get_opening_message()
        
        assert isinstance(message, str)
        assert isinstance(agent_name, str)
        assert agent_name == "greeting_agent"
        assert len(message) > 0
    
    def test_get_opening_message_uses_initial_agent(self):
        """Test that get_opening_message uses the initial_agent."""
        self.mock_ollama.generate.return_value = "Hello!"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        _, agent_name = engine.get_opening_message()
        
        assert agent_name == "greeting_agent"
        assert engine.current_agent == "greeting_agent"
    
    def test_get_opening_message_adds_to_routing_history(self):
        """Test that get_opening_message adds initial agent to routing history."""
        self.mock_ollama.generate.return_value = "Hello!"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        assert len(engine._route_history) == 1
        assert engine._route_history[0] == "greeting_agent"
    
    def test_respond_returns_tuple(self):
        """Test that respond returns a tuple of (reply, agent_name)."""
        self.mock_ollama.generate.return_value = "I can help with that"
        self.mock_ollama.quick_decision.return_value = "info_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        conversation_history = [
            {"role": "bot", "content": "Hello!"},
            {"role": "user", "content": "I need information"}
        ]
        
        reply, agent_name = engine.respond("I need information", conversation_history)
        
        assert isinstance(reply, str)
        assert isinstance(agent_name, str)
        assert len(reply) > 0
    
    def test_respond_increments_turn_count(self):
        """Test that respond increments the turn count."""
        self.mock_ollama.generate.return_value = "Response"
        self.mock_ollama.quick_decision.return_value = "greeting_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        assert engine._turn_count == 0
        
        engine.respond("Test message", [])
        assert engine._turn_count == 1
        
        engine.respond("Another message", [])
        assert engine._turn_count == 2
    
    def test_respond_updates_routing_history(self):
        """Test that respond updates the routing history."""
        self.mock_ollama.generate.return_value = "Response"
        self.mock_ollama.quick_decision.return_value = "info_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        initial_history_length = len(engine._route_history)
        
        engine.respond("Test message", [])
        
        assert len(engine._route_history) == initial_history_length + 1
    
    def test_respond_raises_runtime_error_after_call_ended(self):
        """Test that respond raises RuntimeError if called after call ended."""
        self.mock_ollama.generate.return_value = "Thank you, bye!"
        self.mock_ollama.quick_decision.return_value = "closing_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        # Force call to end
        engine._call_ended = True
        
        with pytest.raises(RuntimeError, match="Call already ended"):
            engine.respond("Test message", [])
    
    def test_respond_detects_end_call_and_sets_flag(self):
        """Test that respond detects end-call conditions and sets the flag."""
        # Mock to return closing message
        self.mock_ollama.generate.return_value = "Thank you, bye! end_call_tool"
        self.mock_ollama.quick_decision.return_value = "closing_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        # Route to closing agent
        engine.current_agent = "closing_agent"
        
        conversation_history = [
            {"role": "bot", "content": "Hello!"},
            {"role": "user", "content": "Goodbye"}
        ]
        
        reply, agent_name = engine.respond("Goodbye", conversation_history)
        
        assert engine._call_ended is True
        assert "end_call_tool" not in reply  # Should be stripped
    
    def test_respond_sets_ending_agent(self):
        """Test that respond sets the ending_agent when call ends."""
        self.mock_ollama.generate.return_value = "Thank you, bye! end_call_tool"
        self.mock_ollama.quick_decision.return_value = "closing_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        # Route to closing agent
        engine.current_agent = "closing_agent"
        
        conversation_history = [
            {"role": "bot", "content": "Hello!"},
            {"role": "user", "content": "Goodbye"}
        ]
        
        engine.respond("Goodbye", conversation_history)
        
        assert engine._ending_agent == "closing_agent"
    
    def test_is_call_ended_returns_false_initially(self):
        """Test that is_call_ended returns False initially."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        
        assert engine.is_call_ended() is False
    
    def test_is_call_ended_returns_true_after_call_ends(self):
        """Test that is_call_ended returns True after call ends."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine._call_ended = True
        
        assert engine.is_call_ended() is True
    
    def test_routing_conflicts_property_returns_list(self):
        """Test that routing_conflicts property returns the conflicts list."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        
        conflicts = engine.routing_conflicts
        
        assert isinstance(conflicts, list)
        assert len(conflicts) == 0
    
    def test_routing_conflicts_property_returns_actual_conflicts(self):
        """Test that routing_conflicts property returns actual conflicts."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        
        # Add a mock conflict
        test_conflict = {
            "turn": 1,
            "current_agent": "greeting_agent",
            "supervisor_pick": "info_agent",
            "agent_pick": "closing_agent",
            "last_user_msg": "Test message",
            "note": "Test conflict"
        }
        engine._routing_conflicts.append(test_conflict)
        
        conflicts = engine.routing_conflicts
        
        assert len(conflicts) == 1
        assert conflicts[0] == test_conflict
    
    def test_ending_agent_property_returns_none_initially(self):
        """Test that ending_agent property returns None initially."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        
        assert engine.ending_agent is None
    
    def test_ending_agent_property_returns_none_when_call_not_ended(self):
        """Test that ending_agent property returns None when call hasn't ended."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine._ending_agent = "closing_agent"
        engine._call_ended = False
        
        assert engine.ending_agent is None
    
    def test_ending_agent_property_returns_agent_when_call_ended(self):
        """Test that ending_agent property returns agent name when call has ended."""
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine._ending_agent = "closing_agent"
        engine._call_ended = True
        
        assert engine.ending_agent == "closing_agent"
    
    def test_respond_handles_loop_detection(self):
        """Test that respond handles loop detection and forces routing."""
        self.mock_ollama.generate.return_value = "Response"
        self.mock_ollama.quick_decision.return_value = "greeting_agent"
        
        engine = BotEngine(self.bot_config, self.variables, self.mock_ollama)
        engine.get_opening_message()
        
        # Simulate stuck-agent loop by manually setting routing history
        engine._route_history = ["greeting_agent", "greeting_agent", "greeting_agent"]
        engine._turn_count = 3
        
        # Add fallback_agent to config
        engine.bot_config["agents"]["fallback_agent"] = {
            "name": "Fallback Agent",
            "description": "Fallback agent",
            "system_prompt": "You are a fallback agent",
            "available_agents": []
        }
        
        reply, agent_name = engine.respond("Test", [])
        
        # Should force routing to fallback_agent
        assert agent_name == "fallback_agent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
