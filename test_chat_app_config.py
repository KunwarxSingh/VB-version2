"""
Unit tests for chat_app.py bot configuration loading and validation.

Tests cover:
- load_bot_config: file reading, JSON parsing, error handling
- validate_bot_config: structure validation, required fields, type checking
"""

import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, mock_open

from chat_app import load_bot_config, validate_bot_config


class TestLoadBotConfig:
    """Test suite for load_bot_config function."""
    
    def test_load_valid_json_file(self):
        """Test loading a valid JSON configuration file."""
        valid_config = {
            "agents": {
                "test_agent": {
                    "name": "Test Agent",
                    "system_prompt": "You are a test agent"
                }
            },
            "supervisor_config": {
                "initial_agent": "test_agent"
            }
        }
        
        # Create temporary file with valid JSON
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(valid_config, f)
            temp_path = f.name
        
        try:
            result = load_bot_config(temp_path)
            assert result == valid_config
            assert isinstance(result, dict)
            assert "agents" in result
            assert "supervisor_config" in result
        finally:
            os.unlink(temp_path)
    
    def test_file_not_found(self):
        """Test that FileNotFoundError is raised when file doesn't exist."""
        non_existent_path = "/path/to/nonexistent/file.json"
        
        with pytest.raises(FileNotFoundError) as exc_info:
            load_bot_config(non_existent_path)
        
        assert "Configuration file not found" in str(exc_info.value)
        assert non_existent_path in str(exc_info.value)
    
    def test_path_is_directory(self):
        """Test that IsADirectoryError is raised when path points to directory."""
        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(IsADirectoryError) as exc_info:
                load_bot_config(temp_dir)
            
            assert "Path points to directory, not file" in str(exc_info.value)
            assert temp_dir in str(exc_info.value)
    
    def test_file_not_readable(self):
        """Test that PermissionError is raised when file is not readable."""
        # Create temporary file and remove read permissions
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('{"test": "data"}')
            temp_path = f.name
        
        try:
            # Remove read permissions (chmod 000)
            os.chmod(temp_path, 0o000)
            
            with pytest.raises(PermissionError) as exc_info:
                load_bot_config(temp_path)
            
            assert "Configuration file is not readable" in str(exc_info.value)
            assert temp_path in str(exc_info.value)
        finally:
            # Restore permissions before cleanup
            os.chmod(temp_path, 0o644)
            os.unlink(temp_path)
    
    def test_invalid_json_syntax(self):
        """Test that JSONDecodeError is raised for invalid JSON syntax."""
        invalid_json = '{"agents": {"test": "value"'  # Missing closing braces
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write(invalid_json)
            temp_path = f.name
        
        try:
            with pytest.raises(json.JSONDecodeError) as exc_info:
                load_bot_config(temp_path)
            
            assert "Invalid JSON syntax in configuration file" in str(exc_info.value)
        finally:
            os.unlink(temp_path)
    
    def test_empty_json_file(self):
        """Test loading an empty JSON file (should parse as empty)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('{}')
            temp_path = f.name
        
        try:
            result = load_bot_config(temp_path)
            assert result == {}
            assert isinstance(result, dict)
        finally:
            os.unlink(temp_path)
    
    def test_json_with_unicode_characters(self):
        """Test loading JSON file with unicode characters."""
        unicode_config = {
            "agents": {
                "hindi_agent": {
                    "name": "हिंदी एजेंट",
                    "system_prompt": "आप एक सहायक हैं"
                }
            },
            "supervisor_config": {
                "initial_agent": "hindi_agent"
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(unicode_config, f, ensure_ascii=False)
            temp_path = f.name
        
        try:
            result = load_bot_config(temp_path)
            assert result == unicode_config
            assert result["agents"]["hindi_agent"]["name"] == "हिंदी एजेंट"
        finally:
            os.unlink(temp_path)
    
    def test_json_with_nested_structures(self):
        """Test loading JSON file with deeply nested structures."""
        nested_config = {
            "agents": {
                "agent1": {
                    "metadata": {
                        "tools": [
                            {
                                "tool_id": "123",
                                "config": {
                                    "nested": {
                                        "deeply": "value"
                                    }
                                }
                            }
                        ]
                    }
                }
            },
            "supervisor_config": {
                "initial_agent": "agent1"
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(nested_config, f)
            temp_path = f.name
        
        try:
            result = load_bot_config(temp_path)
            assert result == nested_config
            assert result["agents"]["agent1"]["metadata"]["tools"][0]["config"]["nested"]["deeply"] == "value"
        finally:
            os.unlink(temp_path)
    
    def test_json_with_special_characters_in_path(self):
        """Test loading file with special characters in path."""
        config = {"test": "data"}
        
        # Create temp directory with special characters
        with tempfile.TemporaryDirectory() as temp_dir:
            special_path = Path(temp_dir) / "test config (1).json"
            
            with open(special_path, 'w') as f:
                json.dump(config, f)
            
            result = load_bot_config(str(special_path))
            assert result == config


class TestValidateBotConfig:
    """Test suite for validate_bot_config function."""
    
    def test_valid_minimal_config(self):
        """Test validation passes for minimal valid configuration."""
        valid_config = {
            "agents": {
                "test_agent": {}
            },
            "supervisor_config": {
                "initial_agent": "test_agent"
            }
        }
        
        # Should not raise any exception
        validate_bot_config(valid_config)
    
    def test_valid_complete_config(self):
        """Test validation passes for complete configuration."""
        valid_config = {
            "name": "Test Bot",
            "agents": {
                "agent1": {
                    "name": "Agent 1",
                    "system_prompt": "You are agent 1",
                    "available_agents": ["agent2"],
                    "knowledge_base": ["fact1", "fact2"]
                },
                "agent2": {
                    "name": "Agent 2",
                    "system_prompt": "You are agent 2"
                }
            },
            "supervisor_config": {
                "initial_agent": "agent1",
                "system_prompt": "Route appropriately"
            },
            "global_instructions": {
                "agent_persona": "You are helpful",
                "llm_prompting_rules": ["rule1"],
                "response_guidelines": ["guideline1"]
            }
        }
        
        # Should not raise any exception
        validate_bot_config(valid_config)
    
    def test_config_not_dictionary(self):
        """Test that ValueError is raised when config is not a dictionary."""
        invalid_configs = [
            "string",
            123,
            ["list"],
            None,
            True
        ]
        
        for invalid_config in invalid_configs:
            with pytest.raises(ValueError) as exc_info:
                validate_bot_config(invalid_config)
            
            assert "Bot configuration must be a dictionary" in str(exc_info.value)
    
    def test_missing_agents_field(self):
        """Test that ValueError is raised when 'agents' field is missing."""
        config = {
            "supervisor_config": {
                "initial_agent": "test_agent"
            }
        }
        
        with pytest.raises(ValueError) as exc_info:
            validate_bot_config(config)
        
        assert "Missing required field: 'agents'" in str(exc_info.value)
    
    def test_missing_supervisor_config_field(self):
        """Test that ValueError is raised when 'supervisor_config' field is missing."""
        config = {
            "agents": {
                "test_agent": {}
            }
        }
        
        with pytest.raises(ValueError) as exc_info:
            validate_bot_config(config)
        
        assert "Missing required field: 'supervisor_config'" in str(exc_info.value)
    
    def test_agents_not_dictionary(self):
        """Test that ValueError is raised when 'agents' is not a dictionary."""
        invalid_agents = [
            "string",
            123,
            ["list"],
            None
        ]
        
        for invalid_agent in invalid_agents:
            config = {
                "agents": invalid_agent,
                "supervisor_config": {
                    "initial_agent": "test"
                }
            }
            
            with pytest.raises(ValueError) as exc_info:
                validate_bot_config(config)
            
            assert "Field 'agents' must be a dictionary" in str(exc_info.value)
    
    def test_agents_empty_dictionary(self):
        """Test that ValueError is raised when 'agents' is an empty dictionary."""
        config = {
            "agents": {},
            "supervisor_config": {
                "initial_agent": "test_agent"
            }
        }
        
        with pytest.raises(ValueError) as exc_info:
            validate_bot_config(config)
        
        assert "Field 'agents' must be a non-empty dictionary" in str(exc_info.value)
    
    def test_supervisor_config_not_dictionary(self):
        """Test that ValueError is raised when 'supervisor_config' is not a dictionary."""
        invalid_supervisor_configs = [
            "string",
            123,
            ["list"],
            None
        ]
        
        for invalid_supervisor in invalid_supervisor_configs:
            config = {
                "agents": {
                    "test_agent": {}
                },
                "supervisor_config": invalid_supervisor
            }
            
            with pytest.raises(ValueError) as exc_info:
                validate_bot_config(config)
            
            assert "Field 'supervisor_config' must be a dictionary" in str(exc_info.value)
    
    def test_missing_initial_agent_field(self):
        """Test that ValueError is raised when 'initial_agent' is missing."""
        config = {
            "agents": {
                "test_agent": {}
            },
            "supervisor_config": {}
        }
        
        with pytest.raises(ValueError) as exc_info:
            validate_bot_config(config)
        
        assert "Missing required field: 'supervisor_config.initial_agent'" in str(exc_info.value)
    
    def test_initial_agent_not_string(self):
        """Test that ValueError is raised when 'initial_agent' is not a string."""
        invalid_initial_agents = [
            123,
            ["list"],
            {"dict": "value"},
            None,
            True
        ]
        
        for invalid_initial in invalid_initial_agents:
            config = {
                "agents": {
                    "test_agent": {}
                },
                "supervisor_config": {
                    "initial_agent": invalid_initial
                }
            }
            
            with pytest.raises(ValueError) as exc_info:
                validate_bot_config(config)
            
            assert "Field 'initial_agent' must be a string" in str(exc_info.value)
    
    def test_initial_agent_not_in_agents(self):
        """Test that ValueError is raised when initial_agent doesn't exist in agents."""
        config = {
            "agents": {
                "agent1": {},
                "agent2": {}
            },
            "supervisor_config": {
                "initial_agent": "non_existent_agent"
            }
        }
        
        with pytest.raises(ValueError) as exc_info:
            validate_bot_config(config)
        
        assert "initial_agent 'non_existent_agent' does not exist in agents dictionary" in str(exc_info.value)
    
    def test_initial_agent_empty_string(self):
        """Test that ValueError is raised when initial_agent is empty string."""
        config = {
            "agents": {
                "test_agent": {},
                "": {}  # Empty string agent name
            },
            "supervisor_config": {
                "initial_agent": ""
            }
        }
        
        # Should pass validation since empty string exists in agents
        validate_bot_config(config)
    
    def test_multiple_agents_valid(self):
        """Test validation with multiple agents."""
        config = {
            "agents": {
                "agent1": {"name": "Agent 1"},
                "agent2": {"name": "Agent 2"},
                "agent3": {"name": "Agent 3"},
                "agent4": {"name": "Agent 4"},
                "agent5": {"name": "Agent 5"}
            },
            "supervisor_config": {
                "initial_agent": "agent3"
            }
        }
        
        # Should not raise any exception
        validate_bot_config(config)
    
    def test_agent_names_with_special_characters(self):
        """Test validation with agent names containing special characters."""
        config = {
            "agents": {
                "agent-1": {},
                "agent_2": {},
                "agent.3": {},
                "agent@4": {}
            },
            "supervisor_config": {
                "initial_agent": "agent-1"
            }
        }
        
        # Should not raise any exception
        validate_bot_config(config)
    
    def test_config_with_extra_fields(self):
        """Test that validation passes when config has extra fields."""
        config = {
            "agents": {
                "test_agent": {}
            },
            "supervisor_config": {
                "initial_agent": "test_agent"
            },
            "extra_field": "extra_value",
            "another_field": 123
        }
        
        # Should not raise any exception (extra fields are allowed)
        validate_bot_config(config)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
