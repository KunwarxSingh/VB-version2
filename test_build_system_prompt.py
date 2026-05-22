"""
Test for _build_system_prompt method.
"""

import pytest
from bot_engine import BotEngine


def test_build_system_prompt_all_sections():
    """Test system prompt construction with all sections present."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "agent_persona": "You are a helpful assistant.",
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
            "test_agent": {
                "name": "Test Agent",
                "system_prompt": "You help users with testing.",
                "knowledge_base": [
                    "Fact 1: Testing is important",
                    "Fact 2: Always verify your work"
                ],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check that all sections are present
    assert "You are a helpful assistant." in prompt
    assert "- Be concise" in prompt
    assert "- Be polite" in prompt
    assert "- Use simple language" in prompt
    assert "- Be empathetic" in prompt
    assert "You help users with testing." in prompt
    assert "- Fact 1: Testing is important" in prompt
    assert "- Fact 2: Always verify your work" in prompt
    
    # Check that sections are separated by two newlines
    sections = prompt.split("\n\n")
    assert len(sections) >= 5  # At least 5 sections


def test_build_system_prompt_missing_sections():
    """Test system prompt construction with missing sections."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "agents": {
            "test_agent": {
                "name": "Test Agent",
                "system_prompt": "You help users with testing.",
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check that only the system_prompt is present
    assert "You help users with testing." in prompt
    assert prompt == "You help users with testing."


def test_build_system_prompt_terminal_agent():
    """Test system prompt construction for terminal agent with Final_Message_Prompt."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "closing_agent"
        },
        "agents": {
            "closing_agent": {
                "name": "Closing Agent",
                "system_prompt": "You end conversations politely.",
                "available_agents": [],
                "metadata": {
                    "tools": [
                        {
                            "tool_id": "end_call",
                            "Final_Message_Prompt": "Thank you for calling. Goodbye!"
                        }
                    ]
                }
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("closing_agent")
    
    # Check that the Final_Message_Prompt is appended with IMPORTANT prefix
    assert "IMPORTANT — When you have completed your task and are ready to end the call" in prompt
    assert "Thank you for calling. Goodbye!" in prompt


def test_build_system_prompt_knowledge_base_as_string():
    """Test system prompt construction with knowledge_base as string."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "agents": {
            "test_agent": {
                "name": "Test Agent",
                "system_prompt": "You help users.",
                "knowledge_base": "This is a single knowledge base entry.",
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check that knowledge_base string is included without bullet formatting
    assert "This is a single knowledge base entry." in prompt


def test_build_system_prompt_empty_lists():
    """Test system prompt construction with empty lists."""
    bot_config = {
        "supervisor_config": {
            "initial_agent": "test_agent"
        },
        "global_instructions": {
            "agent_persona": "You are a helpful assistant.",
            "llm_prompting_rules": [],
            "response_guidelines": []
        },
        "agents": {
            "test_agent": {
                "name": "Test Agent",
                "system_prompt": "You help users.",
                "knowledge_base": [],
                "available_agents": []
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    prompt = engine._build_system_prompt("test_agent")
    
    # Check that only non-empty sections are present
    assert "You are a helpful assistant." in prompt
    assert "You help users." in prompt
    # Empty lists should not add sections
    sections = prompt.split("\n\n")
    assert len(sections) == 2  # Only persona and system_prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
