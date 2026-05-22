"""
Unit tests for template variable substitution in BotEngine.

Tests the _fill method and template substitution during initialization.
"""

import pytest
from datetime import datetime
from bot_engine import BotEngine


class TestTemplateFill:
    """Test the _fill method for template variable substitution."""
    
    def test_simple_substitution(self):
        """Test basic variable substitution."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh Kumar"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Hello ${customer_name}!")
        assert result == "Hello Rajesh Kumar!"
    
    def test_multiple_substitutions(self):
        """Test multiple variables in one string."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {
            "customer_name": "Rajesh Kumar",
            "advisor_name": "Amit Sharma"
        }
        engine = BotEngine(config, variables)
        
        result = engine._fill("${customer_name} is speaking with ${advisor_name}")
        assert result == "Rajesh Kumar is speaking with Amit Sharma"
    
    def test_undefined_variable_unchanged(self):
        """Test that undefined variables remain as placeholders."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Hello ${customer_name}, your ID is ${user_id}")
        assert result == "Hello Rajesh, your ID is ${user_id}"
    
    def test_variable_name_with_underscores(self):
        """Test variable names containing underscores."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh", "user_id": "12345"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("User ${user_id} is ${customer_name}")
        assert result == "User 12345 is Rajesh"
    
    def test_variable_name_with_digits(self):
        """Test variable names containing digits."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"var1": "value1", "test2var": "value2"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("${var1} and ${test2var}")
        assert result == "value1 and value2"
    
    def test_no_placeholders(self):
        """Test text without any placeholders."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Hello world!")
        assert result == "Hello world!"
    
    def test_empty_string(self):
        """Test empty string input."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("")
        assert result == ""
    
    def test_no_recursive_substitution(self):
        """Test that substitution is not recursive."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"var1": "${var2}", "var2": "value"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("${var1}")
        assert result == "${var2}"  # Should not recursively substitute var2
    
    def test_nested_placeholder_syntax_not_supported(self):
        """Test that nested placeholder syntax is treated as literal text."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"var": "value", "other": "test"}
        engine = BotEngine(config, variables)
        
        # Nested syntax should not be processed
        result = engine._fill("${var_${other}}")
        assert result == "${var_${other}}"
    
    def test_invalid_variable_names_not_matched(self):
        """Test that truly invalid variable names (digits start, special chars) are not matched."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"ValidName": "value"}
        engine = BotEngine(config, variables)

        # Uppercase-starting names ARE valid (bot.json relies on e.g. ${CARDNO})
        result = engine._fill("${ValidName}")
        assert result == "value"

        # Starting with digit should not match
        result = engine._fill("${1var}")
        assert result == "${1var}"

        # Special characters should not match
        result = engine._fill("${var-name}")
        assert result == "${var-name}"


class TestReservedVariables:
    """Test reserved variable generation."""
    
    def test_current_date_format(self):
        """Test that current_date is in ISO 8601 format."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Today is ${current_date}")
        
        # Extract the date part
        date_str = result.replace("Today is ", "")
        
        # Verify ISO 8601 format (YYYY-MM-DD)
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
            assert True
        except ValueError:
            pytest.fail(f"Date '{date_str}' is not in ISO 8601 format")
    
    def test_current_day_format(self):
        """Test that current_day is a full weekday name."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Today is ${current_day}")
        
        # Extract the day part
        day_str = result.replace("Today is ", "")
        
        # Verify it's a valid weekday name
        valid_days = ["Monday", "Tuesday", "Wednesday", "Thursday", 
                      "Friday", "Saturday", "Sunday"]
        assert day_str in valid_days
    
    def test_current_time_format(self):
        """Test that current_time is in 24-hour HH:MM format."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {}
        engine = BotEngine(config, variables)
        
        result = engine._fill("The time is ${current_time}")
        
        # Extract the time part
        time_str = result.replace("The time is ", "")
        
        # Verify 24-hour format (HH:MM)
        try:
            datetime.strptime(time_str, "%H:%M")
            assert True
        except ValueError:
            pytest.fail(f"Time '{time_str}' is not in 24-hour HH:MM format")
    
    def test_user_variables_override_reserved(self):
        """Test that user-provided variables take precedence over reserved ones."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"current_date": "2024-01-01"}
        engine = BotEngine(config, variables)
        
        result = engine._fill("Date: ${current_date}")
        assert result == "Date: 2024-01-01"


class TestInitializationSubstitution:
    """Test template substitution during initialization."""
    
    def test_system_prompt_substitution(self):
        """Test that system_prompt is substituted during initialization."""
        config = {
            "agents": {
                "test": {
                    "system_prompt": "Hello ${customer_name}, I am ${advisor_name}"
                }
            },
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh", "advisor_name": "Amit"}
        engine = BotEngine(config, variables)
        
        # Check that the system_prompt was substituted
        assert engine.bot_config["agents"]["test"]["system_prompt"] == \
               "Hello Rajesh, I am Amit"
    
    def test_knowledge_base_string_substitution(self):
        """Test that knowledge_base string is substituted."""
        config = {
            "agents": {
                "test": {
                    "knowledge_base": "Customer ${customer_name} information"
                }
            },
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        assert engine.bot_config["agents"]["test"]["knowledge_base"] == \
               "Customer Rajesh information"
    
    def test_knowledge_base_list_substitution(self):
        """Test that knowledge_base list items are substituted."""
        config = {
            "agents": {
                "test": {
                    "knowledge_base": [
                        "Customer: ${customer_name}",
                        "Advisor: ${advisor_name}",
                        "Date: ${current_date}"
                    ]
                }
            },
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh", "advisor_name": "Amit"}
        engine = BotEngine(config, variables)
        
        kb = engine.bot_config["agents"]["test"]["knowledge_base"]
        assert kb[0] == "Customer: Rajesh"
        assert kb[1] == "Advisor: Amit"
        assert "Date: " in kb[2]  # current_date will be today's date
    
    def test_final_message_prompt_substitution(self):
        """Test that Final_Message_Prompt is substituted."""
        config = {
            "agents": {
                "test": {
                    "metadata": {
                        "tools": [
                            {
                                "tool_id": "end_call",
                                "Final_Message_Prompt": "Thank you ${customer_name}!"
                            }
                        ]
                    }
                }
            },
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        prompt = engine.bot_config["agents"]["test"]["metadata"]["tools"][0]["Final_Message_Prompt"]
        assert prompt == "Thank you Rajesh!"
    
    def test_supervisor_system_prompt_substitution(self):
        """Test that supervisor_config.system_prompt is substituted."""
        config = {
            "agents": {"test": {}},
            "supervisor_config": {
                "initial_agent": "test",
                "system_prompt": "Route for ${customer_name}"
            }
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        assert engine.bot_config["supervisor_config"]["system_prompt"] == \
               "Route for Rajesh"
    
    def test_substitution_performed_once(self):
        """Test that substitution is performed only once during initialization."""
        config = {
            "agents": {
                "test": {
                    "system_prompt": "Hello ${customer_name}"
                }
            },
            "supervisor_config": {"initial_agent": "test"}
        }
        variables = {"customer_name": "Rajesh"}
        engine = BotEngine(config, variables)
        
        # Get the substituted value
        first_value = engine.bot_config["agents"]["test"]["system_prompt"]
        assert first_value == "Hello Rajesh"
        
        # Change the variables (should not affect already-substituted config)
        engine.variables["customer_name"] = "Kumar"
        
        # The config should still have the original substitution
        assert engine.bot_config["agents"]["test"]["system_prompt"] == "Hello Rajesh"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
