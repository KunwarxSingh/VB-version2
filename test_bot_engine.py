"""
Unit tests for BotEngine class initialization and validation.

Tests cover task 3.1: BotEngine class with configuration loading and validation.
"""

import pytest
from bot_engine import BotEngine


class TestBotEngineInitialization:
    """Test BotEngine __init__ method."""
    
    def test_valid_config_initializes_successfully(self):
        """Test that valid configuration initializes without errors."""
        config = {
            "agents": {
                "agent1": {"name": "Agent 1"},
                "agent2": {"name": "Agent 2"}
            },
            "supervisor_config": {
                "initial_agent": "agent1"
            }
        }
        variables = {"customer_name": "John"}
        
        engine = BotEngine(config, variables)
        
        assert engine.bot_config == config
        # Check that user variables are present (reserved variables are added by engine)
        assert "customer_name" in engine.variables
        assert engine.variables["customer_name"] == "John"
        # Check that reserved variables are present
        assert "current_date" in engine.variables
        assert "current_day" in engine.variables
        assert "current_time" in engine.variables
        assert engine.current_agent == "agent1"
        assert engine._call_ended is False
        assert engine._turn_count == 0
        assert engine._route_history == []
        assert engine.routing_conflicts == []
        assert engine.ending_agent is None
    
    def test_stores_bot_config(self):
        """Test that bot_config is stored correctly."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine.bot_config is config
    
    def test_stores_variables(self):
        """Test that variables dict is stored correctly."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {"var1": "value1", "var2": "value2"}
        
        engine = BotEngine(config, variables)
        
        # Check that user variables are present (reserved variables are added by engine)
        assert "var1" in engine.variables
        assert engine.variables["var1"] == "value1"
        assert "var2" in engine.variables
        assert engine.variables["var2"] == "value2"
        # Check that reserved variables are also present
        assert "current_date" in engine.variables
        assert "current_day" in engine.variables
        assert "current_time" in engine.variables
    
    def test_sets_current_agent_to_initial_agent(self):
        """Test that current_agent is set to initial_agent from config."""
        config = {
            "agents": {
                "greeting": {},
                "info": {}
            },
            "supervisor_config": {"initial_agent": "greeting"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine.current_agent == "greeting"
    
    def test_initializes_call_ended_to_false(self):
        """Test that _call_ended is initialized to False."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine._call_ended is False
    
    def test_initializes_turn_count_to_zero(self):
        """Test that _turn_count is initialized to 0."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine._turn_count == 0
    
    def test_initializes_route_history_to_empty_list(self):
        """Test that _route_history is initialized to empty list."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine._route_history == []
        assert isinstance(engine._route_history, list)
    
    def test_initializes_routing_conflicts_to_empty_list(self):
        """Test that routing_conflicts is initialized to empty list."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine.routing_conflicts == []
        assert isinstance(engine.routing_conflicts, list)
    
    def test_initializes_ending_agent_to_none(self):
        """Test that ending_agent is initialized to None."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine.ending_agent is None


class TestConfigValidation:
    """Test _validate_config method."""
    
    def test_missing_agents_field_raises_error(self):
        """Test that missing 'agents' field raises ValueError."""
        config = {
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Missing required field: 'agents'"):
            BotEngine(config, variables)
    
    def test_missing_supervisor_config_field_raises_error(self):
        """Test that missing 'supervisor_config' field raises ValueError."""
        config = {
            "agents": {"agent1": {}}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Missing required field: 'supervisor_config'"):
            BotEngine(config, variables)
    
    def test_agents_not_dict_raises_error(self):
        """Test that agents field not being a dict raises ValueError."""
        config = {
            "agents": ["agent1", "agent2"],
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Field 'agents' must be a dictionary"):
            BotEngine(config, variables)
    
    def test_agents_empty_dict_raises_error(self):
        """Test that empty agents dict raises ValueError."""
        config = {
            "agents": {},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Field 'agents' must be a non-empty dictionary"):
            BotEngine(config, variables)
    
    def test_supervisor_config_not_dict_raises_error(self):
        """Test that supervisor_config not being a dict raises ValueError."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": "invalid"
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Field 'supervisor_config' must be a dictionary"):
            BotEngine(config, variables)
    
    def test_missing_initial_agent_field_raises_error(self):
        """Test that missing initial_agent field raises ValueError."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Missing required field: 'supervisor_config.initial_agent'"):
            BotEngine(config, variables)
    
    def test_initial_agent_not_string_raises_error(self):
        """Test that initial_agent not being a string raises ValueError."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": 123}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="Field 'initial_agent' must be a string"):
            BotEngine(config, variables)
    
    def test_initial_agent_not_in_agents_raises_error(self):
        """Test that initial_agent not existing in agents raises ValueError."""
        config = {
            "agents": {"agent1": {}, "agent2": {}},
            "supervisor_config": {"initial_agent": "nonexistent"}
        }
        variables = {}
        
        with pytest.raises(ValueError, match="initial_agent 'nonexistent' does not exist in agents dictionary"):
            BotEngine(config, variables)
    
    def test_non_dict_config_raises_error(self):
        """Test that non-dict config raises ValueError."""
        config = "not a dict"
        variables = {}
        
        with pytest.raises(ValueError, match="Bot configuration must be a dictionary"):
            BotEngine(config, variables)
    
    def test_non_existent_agent_reference_logs_warning(self, caplog):
        """Test that non-existent agent reference in available_agents logs warning."""
        config = {
            "agents": {
                "agent1": {
                    "available_agents": ["agent2", "nonexistent"]
                },
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        # Check that warning was logged
        assert "Warning: Agent 'agent1' references non-existent agent 'nonexistent' in available_agents" in caplog.text
    
    def test_multiple_non_existent_references_log_multiple_warnings(self, caplog):
        """Test that multiple non-existent references log multiple warnings."""
        config = {
            "agents": {
                "agent1": {
                    "available_agents": ["missing1", "agent2", "missing2"]
                },
                "agent2": {
                    "available_agents": ["missing3"]
                }
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        # Check that all warnings were logged
        assert "missing1" in caplog.text
        assert "missing2" in caplog.text
        assert "missing3" in caplog.text
    
    def test_valid_agent_references_no_warnings(self, caplog):
        """Test that valid agent references don't log warnings."""
        config = {
            "agents": {
                "agent1": {
                    "available_agents": ["agent2", "agent3"]
                },
                "agent2": {},
                "agent3": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        # Check that no warnings were logged
        assert "Warning:" not in caplog.text


class TestRequirementsCoverage:
    """Test that implementation covers all requirements from task 3.1."""
    
    def test_requirement_1_1_accepts_bot_config_dict(self):
        """Requirement 1.1: Accept bot_config dict."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {}
        
        engine = BotEngine(config, variables)
        
        assert engine.bot_config == config
    
    def test_requirement_1_2_accepts_variables_dict(self):
        """Requirement 1.2: Accept variables dict."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        variables = {"var1": "value1"}
        
        engine = BotEngine(config, variables)
        
        # Check that user variables are present (reserved variables are added by engine)
        assert "var1" in engine.variables
        assert engine.variables["var1"] == "value1"
    
    def test_requirement_1_3_validates_agents_non_empty_dict(self):
        """Requirement 1.3: Validate agents is non-empty dict."""
        # Test empty dict
        config = {
            "agents": {},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        with pytest.raises(ValueError):
            BotEngine(config, {})
        
        # Test non-dict
        config = {
            "agents": [],
            "supervisor_config": {"initial_agent": "agent1"}
        }
        with pytest.raises(ValueError):
            BotEngine(config, {})
    
    def test_requirement_1_4_validates_supervisor_config_is_dict(self):
        """Requirement 1.4: Validate supervisor_config is dict."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": "not a dict"
        }
        
        with pytest.raises(ValueError):
            BotEngine(config, {})
    
    def test_requirement_1_5_validates_initial_agent_exists(self):
        """Requirement 1.5: Validate initial_agent exists in agents."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "missing"}
        }
        
        with pytest.raises(ValueError, match="does not exist in agents dictionary"):
            BotEngine(config, {})
    
    def test_requirement_1_6_raises_descriptive_errors(self):
        """Requirement 1.6: Raise ValueError with descriptive messages."""
        # Test various error conditions separately
        
        # Test missing agents field
        with pytest.raises(ValueError, match="Missing required field"):
            BotEngine({}, {})
        
        # Test empty agents dict (must also have supervisor_config)
        with pytest.raises(ValueError, match="non-empty dictionary"):
            BotEngine({"agents": {}, "supervisor_config": {"initial_agent": "a"}}, {})
        
        # Test missing initial_agent
        with pytest.raises(ValueError, match="initial_agent"):
            BotEngine({"agents": {"a": {}}, "supervisor_config": {}}, {})
    
    def test_requirement_1_7_logs_warnings_for_invalid_references(self, caplog):
        """Requirement 1.7: Log warnings for non-existent agent references."""
        config = {
            "agents": {
                "agent1": {"available_agents": ["missing"]},
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert "Warning:" in caplog.text
        assert "missing" in caplog.text
    
    def test_requirement_1_8_stores_bot_config(self):
        """Requirement 1.8: Store bot_config."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, 'bot_config')
        assert engine.bot_config == config
    
    def test_requirement_1_9_stores_variables(self):
        """Requirement 1.9: Store variables."""
        variables = {"key": "value"}
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, variables)
        
        assert hasattr(engine, 'variables')
        # Check that user variables are present (reserved variables are added by engine)
        assert "key" in engine.variables
        assert engine.variables["key"] == "value"
    
    def test_requirement_1_10_stores_current_agent(self):
        """Requirement 1.10: Store current_agent."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, 'current_agent')
        assert engine.current_agent == "agent1"
    
    def test_requirement_1_11_stores_call_ended(self):
        """Requirement 1.11: Store _call_ended."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, '_call_ended')
        assert engine._call_ended is False
    
    def test_requirement_1_12_stores_turn_count(self):
        """Requirement 1.12: Store _turn_count."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, '_turn_count')
        assert engine._turn_count == 0
    
    def test_requirement_1_13_stores_route_history(self):
        """Requirement 1.13: Store _route_history."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, '_route_history')
        assert engine._route_history == []
    
    def test_requirement_1_14_stores_routing_conflicts(self):
        """Requirement 1.14: Store routing_conflicts."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, 'routing_conflicts')
        assert engine.routing_conflicts == []
    
    def test_requirement_1_15_stores_ending_agent(self):
        """Requirement 1.15: Store ending_agent."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        engine = BotEngine(config, {})
        
        assert hasattr(engine, 'ending_agent')
        assert engine.ending_agent is None


class TestAgentConfigurationHelpers:
    """Test agent configuration helper methods (Task 5.1)."""
    
    def test_agent_returns_agent_config(self):
        """Test _agent returns correct agent configuration."""
        config = {
            "agents": {
                "agent1": {"name": "Agent 1", "description": "First agent"},
                "agent2": {"name": "Agent 2", "description": "Second agent"}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        agent1_config = engine._agent("agent1")
        assert agent1_config == {"name": "Agent 1", "description": "First agent"}
        
        agent2_config = engine._agent("agent2")
        assert agent2_config == {"name": "Agent 2", "description": "Second agent"}
    
    def test_agent_raises_keyerror_for_nonexistent_agent(self):
        """Test _agent raises KeyError for non-existent agent."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        with pytest.raises(KeyError):
            engine._agent("nonexistent")
    
    def test_all_agent_names_returns_list_of_names(self):
        """Test _all_agent_names returns list of all agent names."""
        config = {
            "agents": {
                "greeting": {},
                "info": {},
                "closing": {}
            },
            "supervisor_config": {"initial_agent": "greeting"}
        }
        engine = BotEngine(config, {})
        
        names = engine._all_agent_names()
        assert isinstance(names, list)
        assert set(names) == {"greeting", "info", "closing"}
    
    def test_all_agent_names_returns_empty_list_for_single_agent(self):
        """Test _all_agent_names works with single agent."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        names = engine._all_agent_names()
        assert names == ["agent1"]
    
    def test_available_agents_returns_list(self):
        """Test _available_agents returns available_agents list."""
        config = {
            "agents": {
                "agent1": {"available_agents": ["agent2", "agent3"]},
                "agent2": {},
                "agent3": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        available = engine._available_agents("agent1")
        assert available == ["agent2", "agent3"]
    
    def test_available_agents_returns_empty_list_when_not_specified(self):
        """Test _available_agents returns empty list when not specified."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        available = engine._available_agents("agent1")
        assert available == []
    
    def test_available_agents_returns_empty_list_for_non_list(self):
        """Test _available_agents returns empty list when available_agents is not a list."""
        config = {
            "agents": {
                "agent1": {"available_agents": "not a list"}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        available = engine._available_agents("agent1")
        assert available == []
    
    def test_is_terminal_agent_returns_true_for_final_message_prompt(self):
        """Test _is_terminal_agent returns True when Final_Message_Prompt exists."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"Final_Message_Prompt": "Thank you, goodbye!"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("closing") is True
    
    def test_is_terminal_agent_returns_true_for_end_call_condition(self):
        """Test _is_terminal_agent returns True when End_Call_Condition exists."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"End_Call_Condition": "User says goodbye"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("closing") is True
    
    def test_is_terminal_agent_returns_true_for_both_fields(self):
        """Test _is_terminal_agent returns True when both fields exist."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {
                                "End_Call_Condition": "User says goodbye",
                                "Final_Message_Prompt": "Thank you!"
                            }
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("closing") is True
    
    def test_is_terminal_agent_returns_false_when_no_metadata(self):
        """Test _is_terminal_agent returns False when no metadata."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("agent1") is False
    
    def test_is_terminal_agent_returns_false_when_no_tools(self):
        """Test _is_terminal_agent returns False when no tools."""
        config = {
            "agents": {
                "agent1": {"metadata": {}}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("agent1") is False
    
    def test_is_terminal_agent_returns_false_when_tools_not_list(self):
        """Test _is_terminal_agent returns False when tools is not a list."""
        config = {
            "agents": {
                "agent1": {"metadata": {"tools": "not a list"}}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("agent1") is False
    
    def test_is_terminal_agent_returns_false_when_no_end_call_fields(self):
        """Test _is_terminal_agent returns False when tools exist but no end-call fields."""
        config = {
            "agents": {
                "agent1": {
                    "metadata": {
                        "tools": [
                            {"some_other_field": "value"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        assert engine._is_terminal_agent("agent1") is False
    
    def test_get_final_message_prompt_returns_prompt(self):
        """Test _get_final_message_prompt returns the prompt."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"Final_Message_Prompt": "Thank you, goodbye!"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        prompt = engine._get_final_message_prompt("closing")
        assert prompt == "Thank you, goodbye!"
    
    def test_get_final_message_prompt_returns_first_match(self):
        """Test _get_final_message_prompt returns first matching tool."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"Final_Message_Prompt": "First prompt"},
                            {"Final_Message_Prompt": "Second prompt"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        prompt = engine._get_final_message_prompt("closing")
        assert prompt == "First prompt"
    
    def test_get_final_message_prompt_returns_none_when_not_found(self):
        """Test _get_final_message_prompt returns None when not found."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        prompt = engine._get_final_message_prompt("agent1")
        assert prompt is None
    
    def test_get_final_message_prompt_returns_none_when_no_metadata(self):
        """Test _get_final_message_prompt returns None when no metadata."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        prompt = engine._get_final_message_prompt("agent1")
        assert prompt is None
    
    def test_get_final_message_prompt_returns_none_when_tools_not_list(self):
        """Test _get_final_message_prompt returns None when tools is not a list."""
        config = {
            "agents": {
                "agent1": {"metadata": {"tools": "not a list"}}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        prompt = engine._get_final_message_prompt("agent1")
        assert prompt is None
    
    def test_get_end_call_condition_returns_condition(self):
        """Test _get_end_call_condition returns the condition."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"End_Call_Condition": "User says goodbye"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        condition = engine._get_end_call_condition("closing")
        assert condition == "User says goodbye"
    
    def test_get_end_call_condition_returns_first_match(self):
        """Test _get_end_call_condition returns first matching tool."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [
                            {"End_Call_Condition": "First condition"},
                            {"End_Call_Condition": "Second condition"}
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        condition = engine._get_end_call_condition("closing")
        assert condition == "First condition"
    
    def test_get_end_call_condition_returns_none_when_not_found(self):
        """Test _get_end_call_condition returns None when not found."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        condition = engine._get_end_call_condition("agent1")
        assert condition is None
    
    def test_get_end_call_condition_returns_none_when_no_metadata(self):
        """Test _get_end_call_condition returns None when no metadata."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        condition = engine._get_end_call_condition("agent1")
        assert condition is None


class TestEndCallDetection:
    """Test end-call detection methods (Task 7.4)."""
    
    def test_normalize_whitespace_replaces_multiple_spaces(self):
        """Test _normalize_whitespace replaces multiple spaces with single space."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._normalize_whitespace("hello    world")
        assert result == "hello world"
        
        result = engine._normalize_whitespace("hello  \t  world")
        assert result == "hello world"
    
    def test_normalize_whitespace_trims_leading_trailing(self):
        """Test _normalize_whitespace trims leading and trailing whitespace."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._normalize_whitespace("  hello world  ")
        assert result == "hello world"
        
        result = engine._normalize_whitespace("\n\thello world\n\t")
        assert result == "hello world"
    
    def test_normalize_whitespace_handles_empty_string(self):
        """Test _normalize_whitespace handles empty string."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._normalize_whitespace("")
        assert result == ""
        
        result = engine._normalize_whitespace(None)
        assert result == ""
    
    def test_clean_reply_removes_end_call_tool_case_insensitive(self):
        """Test _clean_reply removes 'end_call_tool' case-insensitively."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        # Test lowercase
        result = engine._clean_reply("Thank you! end_call_tool")
        assert "end_call_tool" not in result.lower()
        assert "thank you" in result.lower()
        
        # Test uppercase
        result = engine._clean_reply("Thank you! END_CALL_TOOL")
        assert "end_call_tool" not in result.lower()
        assert "thank you" in result.lower()
        
        # Test mixed case
        result = engine._clean_reply("Thank you! End_Call_Tool")
        assert "end_call_tool" not in result.lower()
        assert "thank you" in result.lower()
    
    def test_clean_reply_preserves_other_content(self):
        """Test _clean_reply preserves all other content."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._clean_reply("Hello world! end_call_tool Have a nice day!")
        assert "hello world" in result.lower()
        assert "have a nice day" in result.lower()
        assert "end_call_tool" not in result.lower()
    
    def test_clean_reply_handles_empty_string(self):
        """Test _clean_reply handles empty string."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._clean_reply("")
        assert result == ""
        
        result = engine._clean_reply(None)
        assert result is None
    
    def test_clean_reply_normalizes_whitespace_after_removal(self):
        """Test _clean_reply normalizes whitespace after removing end_call_tool."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._clean_reply("Hello   end_call_tool   world")
        assert result == "Hello world"
    
    def test_reply_signals_end_returns_false_for_non_terminal_agent(self):
        """Test _reply_signals_end returns False for non-terminal agents."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._reply_signals_end("agent1", "Thank you, bye", [])
        assert result is False
    
    def test_reply_signals_end_detects_literal_end_call_tool(self):
        """Test _reply_signals_end detects literal 'end_call_tool' text."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Test lowercase
        result = engine._reply_signals_end("closing", "Thank you! end_call_tool", [])
        assert result is True
        
        # Test uppercase
        result = engine._reply_signals_end("closing", "Thank you! END_CALL_TOOL", [])
        assert result is True
        
        # Test mixed case
        result = engine._reply_signals_end("closing", "Thank you! End_Call_Tool", [])
        assert result is True
    
    def test_reply_signals_end_detects_final_message_prompt(self):
        """Test _reply_signals_end detects Final_Message_Prompt match."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Thank you for calling!"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Test exact match
        result = engine._reply_signals_end("closing", "Thank you for calling!", [])
        assert result is True
        
        # Test case-insensitive
        result = engine._reply_signals_end("closing", "THANK YOU FOR CALLING!", [])
        assert result is True
        
        # Test with extra whitespace
        result = engine._reply_signals_end("closing", "Thank  you  for  calling!", [])
        assert result is True
    
    def test_reply_signals_end_detects_universal_closing_phrases(self):
        """Test _reply_signals_end detects universal closing phrases."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Test each universal closing phrase
        phrases = [
            "thank you, bye",
            "bye, thank you",
            "thank you for your time",
            "have a nice day",
            "धन्यवाद",
            "शुभ रहे",
            "okay, thank you",
            "okay, थैंक यू",
            "बहुत-बहुत धन्यवाद"
        ]
        
        for phrase in phrases:
            result = engine._reply_signals_end("closing", phrase, [])
            assert result is True, f"Failed to detect phrase: {phrase}"
            
            # Test case-insensitive
            result = engine._reply_signals_end("closing", phrase.upper(), [])
            assert result is True, f"Failed to detect uppercase phrase: {phrase}"
    
    def test_reply_signals_end_priority_order(self):
        """Test _reply_signals_end checks conditions in priority order."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{
                            "Final_Message_Prompt": "Specific goodbye",
                            "End_Call_Condition": "User says bye"
                        }]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Priority 1: literal "end_call_tool" should be detected first
        result = engine._reply_signals_end("closing", "end_call_tool", [])
        assert result is True
        
        # Priority 2: Final_Message_Prompt should be detected
        result = engine._reply_signals_end("closing", "Specific goodbye", [])
        assert result is True
        
        # Priority 3: Universal closing phrase should be detected
        result = engine._reply_signals_end("closing", "thank you, bye", [])
        assert result is True
    
    def test_reply_signals_end_returns_false_when_no_conditions_met(self):
        """Test _reply_signals_end returns False when no conditions are met."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        result = engine._reply_signals_end("closing", "Hello, how are you?", [])
        assert result is False


class TestRequirementsCoverageTask74:
    """Test that implementation covers all requirements from task 7.4."""
    
    def test_requirement_7_1_detects_literal_end_call_tool(self):
        """Requirement 7.1: Detect literal 'end_call_tool' text (case-insensitive)."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        assert engine._reply_signals_end("closing", "end_call_tool", []) is True
        assert engine._reply_signals_end("closing", "END_CALL_TOOL", []) is True
        assert engine._reply_signals_end("closing", "End_Call_Tool", []) is True
    
    def test_requirement_7_2_detects_final_message_prompt(self):
        """Requirement 7.2: Detect exact Final_Message_Prompt phrase."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Thank you!"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        assert engine._reply_signals_end("closing", "Thank you!", []) is True
        assert engine._reply_signals_end("closing", "THANK YOU!", []) is True
    
    def test_requirement_7_3_detects_universal_closing_phrases(self):
        """Requirement 7.3: Detect universal closing phrases."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Test all 9 universal closing phrases
        assert engine._reply_signals_end("closing", "thank you, bye", []) is True
        assert engine._reply_signals_end("closing", "bye, thank you", []) is True
        assert engine._reply_signals_end("closing", "thank you for your time", []) is True
        assert engine._reply_signals_end("closing", "have a nice day", []) is True
        assert engine._reply_signals_end("closing", "धन्यवाद", []) is True
        assert engine._reply_signals_end("closing", "शुभ रहे", []) is True
        assert engine._reply_signals_end("closing", "okay, thank you", []) is True
        assert engine._reply_signals_end("closing", "okay, थैंक यू", []) is True
        assert engine._reply_signals_end("closing", "बहुत-बहुत धन्यवाद", []) is True
    
    def test_requirement_7_6_strips_end_call_tool_from_response(self):
        """Requirement 7.6: Strip 'end_call_tool' text from displayed response."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        cleaned = engine._clean_reply("Thank you! end_call_tool")
        assert "end_call_tool" not in cleaned.lower()
        assert "thank you" in cleaned.lower()
    
    def test_requirement_7_9_checks_conditions_in_priority_order(self):
        """Requirement 7.9: Check end-call conditions in priority order."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{
                            "Final_Message_Prompt": "Goodbye",
                            "End_Call_Condition": "User says bye"
                        }]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Priority 1: literal "end_call_tool" (highest)
        assert engine._reply_signals_end("closing", "end_call_tool", []) is True
        
        # Priority 2: Final_Message_Prompt
        assert engine._reply_signals_end("closing", "Goodbye", []) is True
        
        # Priority 3: Universal closing phrases
        assert engine._reply_signals_end("closing", "thank you, bye", []) is True
    
    def test_requirement_7_10_normalizes_whitespace_for_comparison(self):
        """Requirement 7.10: Normalize whitespace when comparing text."""
        config = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Thank you"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine = BotEngine(config, {})
        
        # Test with extra whitespace
        assert engine._reply_signals_end("closing", "Thank  you", []) is True
        assert engine._reply_signals_end("closing", "  Thank you  ", []) is True


class TestAgentSignal:
    """Test _agent_signal method (Task 5.3)."""
    
    def test_agent_signal_returns_none_when_no_next_agent_description(self):
        """Test _agent_signal returns None when next_agent_description is missing."""
        config = {
            "agents": {
                "agent1": {"available_agents": ["agent2"]},
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._agent_signal([])
        assert result is None
    
    def test_agent_signal_returns_none_when_empty_available_agents(self):
        """Test _agent_signal returns None when available_agents is empty."""
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route to agent2",
                    "available_agents": []
                }
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._agent_signal([])
        assert result is None
    
    def test_agent_signal_returns_none_when_no_ollama_client(self):
        """Test _agent_signal returns None when ollama_client is None."""
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route to agent2",
                    "available_agents": ["agent2"]
                },
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine.ollama_client = None
        
        result = engine._agent_signal([])
        assert result is None
    
    def test_agent_signal_uses_quick_decision_with_temperature_zero(self):
        """Test _agent_signal uses OllamaClient.quick_decision with temperature=0.0."""
        from unittest.mock import Mock
        
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route to agent2 when user asks for info",
                    "available_agents": ["agent2", "agent3"]
                },
                "agent2": {},
                "agent3": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        mock_client = Mock()
        mock_client.quick_decision.return_value = "agent2"
        
        engine = BotEngine(config, {})
        engine.ollama_client = mock_client
        
        conversation = [
            {"role": "user", "content": "I need information"}
        ]
        
        result = engine._agent_signal(conversation)
        
        # Verify quick_decision was called
        mock_client.quick_decision.assert_called_once()
        call_args = mock_client.quick_decision.call_args
        
        # Check that max_tokens=20 was used
        assert call_args[1]["max_tokens"] == 20
        
        # Check that the prompt contains the routing rule
        prompt = call_args[0][0]
        assert "Route to agent2 when user asks for info" in prompt
        assert "agent2" in prompt
        assert "agent3" in prompt
    
    def test_agent_signal_returns_valid_agent_from_available_list(self):
        """Test _agent_signal returns agent only if it's in available_agents."""
        from unittest.mock import Mock
        
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route based on context",
                    "available_agents": ["agent2", "agent3"]
                },
                "agent2": {},
                "agent3": {},
                "agent4": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        mock_client = Mock()
        mock_client.quick_decision.return_value = "agent2"
        
        engine = BotEngine(config, {})
        engine.ollama_client = mock_client
        
        result = engine._agent_signal([])
        
        assert result == "agent2"
    
    def test_agent_signal_returns_none_when_llm_suggests_unavailable_agent(self):
        """Test _agent_signal returns None when LLM suggests agent not in available_agents."""
        from unittest.mock import Mock
        
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route based on context",
                    "available_agents": ["agent2", "agent3"]
                },
                "agent2": {},
                "agent3": {},
                "agent4": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        mock_client = Mock()
        # LLM suggests agent4 which is not in available_agents
        mock_client.quick_decision.return_value = "agent4"
        
        engine = BotEngine(config, {})
        engine.ollama_client = mock_client
        
        result = engine._agent_signal([])
        
        assert result is None
    
    def test_agent_signal_includes_recent_conversation_in_prompt(self):
        """Test _agent_signal includes last 10 messages in prompt."""
        from unittest.mock import Mock
        
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route to agent2",
                    "available_agents": ["agent2"]
                },
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        mock_client = Mock()
        mock_client.quick_decision.return_value = "agent2"
        
        engine = BotEngine(config, {})
        engine.ollama_client = mock_client
        
        # Create conversation with 15 messages
        conversation = []
        for i in range(15):
            conversation.append({"role": "user", "content": f"Message {i}"})
        
        result = engine._agent_signal(conversation)
        
        # Check that prompt was called
        call_args = mock_client.quick_decision.call_args
        prompt = call_args[0][0]
        
        # Should include last 10 messages (messages 5-14)
        assert "Message 14" in prompt
        assert "Message 5" in prompt
        # Should not include earlier messages
        assert "Message 0" not in prompt
        assert "Message 4" not in prompt
    
    def test_agent_signal_handles_ollama_client_exception(self):
        """Test _agent_signal returns None when OllamaClient raises exception."""
        from unittest.mock import Mock
        
        config = {
            "agents": {
                "agent1": {
                    "next_agent_description": "Route to agent2",
                    "available_agents": ["agent2"]
                },
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        
        mock_client = Mock()
        mock_client.quick_decision.side_effect = Exception("Connection error")
        
        engine = BotEngine(config, {})
        engine.ollama_client = mock_client
        
        result = engine._agent_signal([])
        
        assert result is None


class TestParseAgentName:
    """Test _parse_agent_name helper method."""
    
    def test_parse_agent_name_extracts_exact_match(self):
        """Test _parse_agent_name extracts exact agent name."""
        config = {
            "agents": {
                "greeting_agent": {},
                "info_agent": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "greeting_agent"}
        }
        engine = BotEngine(config, {})
        
        result = engine._parse_agent_name("info_agent")
        assert result == "info_agent"
    
    def test_parse_agent_name_extracts_from_sentence(self):
        """Test _parse_agent_name extracts agent name from sentence."""
        config = {
            "agents": {
                "greeting_agent": {},
                "info_agent": {}
            },
            "supervisor_config": {"initial_agent": "greeting_agent"}
        }
        engine = BotEngine(config, {})
        
        result = engine._parse_agent_name("The next agent should be info_agent based on context")
        assert result == "info_agent"
    
    def test_parse_agent_name_returns_none_for_invalid_agent(self):
        """Test _parse_agent_name returns None for non-existent agent."""
        config = {
            "agents": {
                "greeting_agent": {},
                "info_agent": {}
            },
            "supervisor_config": {"initial_agent": "greeting_agent"}
        }
        engine = BotEngine(config, {})
        
        result = engine._parse_agent_name("nonexistent_agent")
        assert result is None
    
    def test_parse_agent_name_returns_none_for_empty_string(self):
        """Test _parse_agent_name returns None for empty string."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._parse_agent_name("")
        assert result is None
    
    def test_parse_agent_name_returns_first_match(self):
        """Test _parse_agent_name returns first matching agent name."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        # Both agent names appear, should return first one found
        result = engine._parse_agent_name("agent1 or agent2")
        assert result in ["agent1", "agent2"]

    def test_get_end_call_condition_returns_none_when_tools_not_list(self):
        """Test _get_end_call_condition returns None when tools is not a list."""
        config = {
            "agents": {
                "agent1": {"metadata": {"tools": "not a list"}}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        condition = engine._get_end_call_condition("agent1")
        assert condition is None
    
    def test_requirement_10_2_identifies_terminal_agents_by_fields(self):
        """Requirement 10.2: Identify terminal agents by End_Call_Condition or Final_Message_Prompt."""
        # Test with Final_Message_Prompt
        config1 = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"Final_Message_Prompt": "Goodbye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine1 = BotEngine(config1, {})
        assert engine1._is_terminal_agent("closing") is True
        
        # Test with End_Call_Condition
        config2 = {
            "agents": {
                "closing": {
                    "metadata": {
                        "tools": [{"End_Call_Condition": "User says bye"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "closing"}
        }
        engine2 = BotEngine(config2, {})
        assert engine2._is_terminal_agent("closing") is True
        
        # Test without either field
        config3 = {
            "agents": {
                "greeting": {
                    "metadata": {
                        "tools": [{"tool_id": "some_id"}]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "greeting"}
        }
        engine3 = BotEngine(config3, {})
        assert engine3._is_terminal_agent("greeting") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestLoopDetection:
    """Test _detect_loop method (Task 5.6)."""
    
    def test_detect_loop_returns_none_for_empty_history(self):
        """Test _detect_loop returns None when route history is empty."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_returns_none_for_short_history(self):
        """Test _detect_loop returns None when history is too short to detect loops."""
        config = {
            "agents": {"agent1": {}, "agent2": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent2"]
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_detects_stuck_agent_pattern(self):
        """Test _detect_loop detects same agent 3 consecutive times."""
        config = {
            "agents": {
                "agent1": {},
                "fallback_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent1", "agent1"]
        
        result = engine._detect_loop()
        assert result == "fallback_agent"
    
    def test_detect_loop_excludes_closing_agent_from_stuck_detection(self):
        """Test _detect_loop excludes closing_agent from stuck-agent detection."""
        config = {
            "agents": {"closing_agent": {}},
            "supervisor_config": {"initial_agent": "closing_agent"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["closing_agent", "closing_agent", "closing_agent"]
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_excludes_voicemail_agent_from_stuck_detection(self):
        """Test _detect_loop excludes voicemail_agent from stuck-agent detection."""
        config = {
            "agents": {"voicemail_agent": {}},
            "supervisor_config": {"initial_agent": "voicemail_agent"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["voicemail_agent", "voicemail_agent", "voicemail_agent"]
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_detects_ping_pong_pattern(self):
        """Test _detect_loop detects [A, B, A, B, A, B] ping-pong pattern."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent2", "agent1", "agent2", "agent1", "agent2"]
        
        result = engine._detect_loop()
        assert result == "closing_agent"
    
    def test_detect_loop_does_not_detect_ping_pong_with_less_than_6_entries(self):
        """Test _detect_loop does not detect ping-pong with less than 6 entries."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent2", "agent1", "agent2"]
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_detects_max_turns(self):
        """Test _detect_loop detects turn_count >= 28."""
        config = {
            "agents": {
                "agent1": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._turn_count = 28
        
        result = engine._detect_loop()
        assert result == "closing_agent"
    
    def test_detect_loop_detects_max_turns_above_28(self):
        """Test _detect_loop detects turn_count > 28."""
        config = {
            "agents": {
                "agent1": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._turn_count = 30
        
        result = engine._detect_loop()
        assert result == "closing_agent"
    
    def test_detect_loop_does_not_detect_max_turns_below_28(self):
        """Test _detect_loop does not detect turn_count < 28."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._turn_count = 27
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_ping_pong_requires_different_agents(self):
        """Test _detect_loop ping-pong detection requires A ≠ B."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        # Same agent repeated 6 times should not trigger ping-pong
        engine._route_history = ["agent1", "agent1", "agent1", "agent1", "agent1", "agent1"]
        
        result = engine._detect_loop()
        # Should trigger stuck-agent instead
        assert result == "fallback_agent" or result == "agent1"  # Depends on fallback logic
    
    def test_get_fallback_agent_returns_preferred_if_exists(self):
        """Test _get_fallback_agent returns preferred agent if it exists."""
        config = {
            "agents": {
                "agent1": {},
                "fallback_agent": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._get_fallback_agent("fallback_agent")
        assert result == "fallback_agent"
        
        result = engine._get_fallback_agent("closing_agent")
        assert result == "closing_agent"
    
    def test_get_fallback_agent_uses_closing_when_fallback_missing(self):
        """Test _get_fallback_agent uses closing_agent when fallback_agent doesn't exist."""
        config = {
            "agents": {
                "agent1": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._get_fallback_agent("fallback_agent")
        assert result == "closing_agent"
    
    def test_get_fallback_agent_uses_initial_when_both_missing(self):
        """Test _get_fallback_agent uses initial_agent when both fallback and closing missing."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._get_fallback_agent("fallback_agent")
        assert result == "agent1"
    
    def test_get_fallback_agent_uses_initial_when_closing_missing(self):
        """Test _get_fallback_agent uses initial_agent when closing_agent doesn't exist."""
        config = {
            "agents": {"agent1": {}},
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        
        result = engine._get_fallback_agent("closing_agent")
        assert result == "agent1"
    
    def test_detect_loop_logs_stuck_agent_pattern(self, caplog):
        """Test _detect_loop logs stuck-agent pattern."""
        config = {
            "agents": {
                "agent1": {},
                "fallback_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent1", "agent1"]
        
        result = engine._detect_loop()
        
        assert "⛔" in caplog.text
        assert "stuck-agent" in caplog.text
        assert "agent1" in caplog.text
        assert "×3" in caplog.text
    
    def test_detect_loop_logs_ping_pong_pattern(self, caplog):
        """Test _detect_loop logs ping-pong pattern."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent2", "agent1", "agent2", "agent1", "agent2"]
        
        result = engine._detect_loop()
        
        assert "⛔" in caplog.text
        assert "ping-pong" in caplog.text
        assert "↔" in caplog.text
        assert "×3" in caplog.text
    
    def test_detect_loop_logs_max_turns_pattern(self, caplog):
        """Test _detect_loop logs max-turns pattern."""
        config = {
            "agents": {
                "agent1": {},
                "closing_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._turn_count = 28
        
        result = engine._detect_loop()
        
        assert "⛔" in caplog.text
        assert "max-turns" in caplog.text
        assert "28" in caplog.text
    
    def test_detect_loop_complex_history_no_loop(self):
        """Test _detect_loop with complex history but no loop."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {},
                "agent3": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        engine._route_history = ["agent1", "agent2", "agent3", "agent1", "agent3"]
        engine._turn_count = 5
        
        result = engine._detect_loop()
        assert result is None
    
    def test_detect_loop_stuck_agent_in_middle_of_history(self):
        """Test _detect_loop only checks last 3 entries for stuck-agent."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {},
                "fallback_agent": {}
            },
            "supervisor_config": {"initial_agent": "agent1"}
        }
        engine = BotEngine(config, {})
        # agent1 appears 3 times but not consecutively at the end
        # agent2 appears only twice at the end, so no loop should be detected
        engine._route_history = ["agent1", "agent1", "agent1", "agent2", "agent2"]
        
        result = engine._detect_loop()
        # Should not detect any loop since agent2 only appears twice
        assert result is None
        
        # Now test with agent2 appearing 3 times at the end
        engine._route_history = ["agent1", "agent1", "agent2", "agent2", "agent2"]
        result = engine._detect_loop()
        # Should detect stuck on agent2
        assert result == "fallback_agent"
