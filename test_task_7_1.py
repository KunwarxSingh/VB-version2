"""
Test for Task 7.1: Implement system prompt construction

This test verifies that _build_system_prompt correctly:
- Concatenates sections in order
- Includes global_instructions.agent_persona, llm_prompting_rules, response_guidelines
- Includes agent.system_prompt and agent.knowledge_base
- Formats knowledge_base lists as bulleted lists with "- " prefix
- Appends Final_Message_Prompt for terminal agents with "IMPORTANT" prefix
- Inserts two newlines between sections
- Skips missing sections

Requirements: 6.1, 6.2, 6.7, 6.8, 6.9
"""

import pytest
from bot_engine import BotEngine


def test_section_order():
    """Test that sections are concatenated in the correct order."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "agent_persona": "SECTION_1_PERSONA",
            "llm_prompting_rules": ["SECTION_2_RULE"],
            "response_guidelines": ["SECTION_3_GUIDELINE"]
        },
        "agents": {
            "test_agent": {
                "system_prompt": "SECTION_4_SYSTEM_PROMPT",
                "knowledge_base": ["SECTION_5_KB"],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check order by finding indices
    idx_persona = prompt.find("SECTION_1_PERSONA")
    idx_rule = prompt.find("SECTION_2_RULE")
    idx_guideline = prompt.find("SECTION_3_GUIDELINE")
    idx_system = prompt.find("SECTION_4_SYSTEM_PROMPT")
    idx_kb = prompt.find("SECTION_5_KB")
    
    assert idx_persona < idx_rule < idx_guideline < idx_system < idx_kb


def test_two_newlines_between_sections():
    """Test that sections are separated by exactly two newlines."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "agent_persona": "Persona text",
            "llm_prompting_rules": ["Rule 1"],
            "response_guidelines": ["Guideline 1"]
        },
        "agents": {
            "test_agent": {
                "system_prompt": "System prompt text",
                "knowledge_base": ["KB item 1"],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Split by double newline and verify we have the expected sections
    sections = prompt.split("\n\n")
    assert len(sections) == 5  # persona, rules, guidelines, system_prompt, kb


def test_knowledge_base_list_formatting():
    """Test that knowledge_base lists are formatted with '- ' prefix."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "agents": {
            "test_agent": {
                "knowledge_base": [
                    "First fact",
                    "Second fact",
                    "Third fact"
                ],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check that each item has the bullet prefix
    assert "- First fact" in prompt
    assert "- Second fact" in prompt
    assert "- Third fact" in prompt


def test_llm_prompting_rules_list_formatting():
    """Test that llm_prompting_rules lists are formatted with '- ' prefix."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "llm_prompting_rules": [
                "Rule one",
                "Rule two"
            ]
        },
        "agents": {
            "test_agent": {
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    assert "- Rule one" in prompt
    assert "- Rule two" in prompt


def test_response_guidelines_list_formatting():
    """Test that response_guidelines lists are formatted with '- ' prefix."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "response_guidelines": [
                "Guideline A",
                "Guideline B"
            ]
        },
        "agents": {
            "test_agent": {
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    assert "- Guideline A" in prompt
    assert "- Guideline B" in prompt


def test_terminal_agent_final_message_prompt():
    """Test that Final_Message_Prompt is appended with IMPORTANT prefix for terminal agents."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "closing_agent"
        },
        "agents": {
            "closing_agent": {
                "system_prompt": "End the conversation politely.",
                "available_agents": [],
                "metadata": {
                    "tools": [
                        {
                            "tool_id": "end_call",
                            "Final_Message_Prompt": "Goodbye and thank you!"
                        }
                    ]
                }
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("closing_agent")
    
    # Check for IMPORTANT prefix
    assert "IMPORTANT — When you have completed your task and are ready to end the call" in prompt
    assert "your FINAL response must be EXACTLY:" in prompt
    assert "Goodbye and thank you!" in prompt
    
    # Verify it's the last section
    assert prompt.endswith("Goodbye and thank you!")


def test_skip_missing_sections():
    """Test that missing sections are skipped."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "agents": {
            "test_agent": {
                "system_prompt": "Only system prompt present",
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Should only contain the system prompt
    assert prompt == "Only system prompt present"


def test_skip_empty_sections():
    """Test that empty sections are skipped."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "agent_persona": "",
            "llm_prompting_rules": [],
            "response_guidelines": None
        },
        "agents": {
            "test_agent": {
                "system_prompt": "System prompt",
                "knowledge_base": [],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Should only contain the system prompt (empty sections skipped)
    assert prompt == "System prompt"


def test_complete_prompt_structure():
    """Test complete prompt with all sections present."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "closing_agent"
        },
        "global_instructions": {
            "agent_persona": "You are a professional assistant.",
            "llm_prompting_rules": [
                "Be concise",
                "Be polite"
            ],
            "response_guidelines": [
                "Use simple language",
                "Be empathetic"
            ]
        },
        "agents": {
            "closing_agent": {
                "system_prompt": "You end conversations professionally.",
                "knowledge_base": [
                    "Always thank the customer",
                    "Confirm next steps if any"
                ],
                "available_agents": [],
                "metadata": {
                    "tools": [
                        {
                            "tool_id": "end_call",
                            "Final_Message_Prompt": "Thank you for your time. Goodbye!"
                        }
                    ]
                }
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("closing_agent")
    
    # Verify all sections are present
    assert "You are a professional assistant." in prompt
    assert "- Be concise" in prompt
    assert "- Be polite" in prompt
    assert "- Use simple language" in prompt
    assert "- Be empathetic" in prompt
    assert "You end conversations professionally." in prompt
    assert "- Always thank the customer" in prompt
    assert "- Confirm next steps if any" in prompt
    assert "IMPORTANT — When you have completed your task" in prompt
    assert "Thank you for your time. Goodbye!" in prompt
    
    # Verify sections are separated by double newlines
    sections = prompt.split("\n\n")
    assert len(sections) == 6  # persona, rules, guidelines, system_prompt, kb, final_message


def test_non_terminal_agent_no_final_message():
    """Test that non-terminal agents don't get Final_Message_Prompt appended."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "greeting_agent"
        },
        "agents": {
            "greeting_agent": {
                "system_prompt": "Greet the user warmly.",
                "available_agents": ["info_agent"],
                "metadata": {
                    "tools": []
                }
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("greeting_agent")
    
    # Should not contain IMPORTANT section
    assert "IMPORTANT" not in prompt
    assert "FINAL response must be EXACTLY" not in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
