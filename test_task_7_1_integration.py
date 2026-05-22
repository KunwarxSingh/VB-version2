"""
Integration test for Task 7.1: System Prompt Construction

This test demonstrates the complete functionality of _build_system_prompt
with a realistic bot configuration.
"""

from bot_engine import BotEngine


def test_complete_system_prompt_integration():
    """Test system prompt construction with a complete, realistic bot configuration."""
    
    bot_config = {
        "supervisor_config": {
            "initial_agent": "greeting_agent",
            "system_prompt": "Route to appropriate agent"
        },
        "global_instructions": {
            "agent_persona": "You are a helpful customer service assistant.",
            "llm_prompting_rules": [
                "Always be polite and professional",
                "Keep responses concise",
                "Use simple language"
            ],
            "response_guidelines": [
                "Address the customer by name when possible",
                "Confirm understanding before proceeding",
                "Offer alternatives when appropriate"
            ]
        },
        "agents": {
            "greeting_agent": {
                "name": "Greeting Agent",
                "description": "Greets customers and identifies their needs",
                "system_prompt": "Welcome the customer warmly and ask how you can help them today.",
                "knowledge_base": [
                    "Business hours: 9 AM to 6 PM",
                    "Support available in English and Hindi",
                    "Multiple service options available"
                ],
                "available_agents": ["info_agent", "closing_agent"],
                "next_agent_description": "Route to info_agent for questions"
            },
            "closing_agent": {
                "name": "Closing Agent",
                "description": "Ends the conversation politely",
                "system_prompt": "Thank the customer and end the conversation.",
                "available_agents": [],
                "metadata": {
                    "tools": [
                        {
                            "tool_id": "end_call",
                            "Final_Message_Prompt": "Thank you for contacting us. Have a great day!",
                            "End_Call_Condition": "When the customer says goodbye"
                        }
                    ]
                }
            }
        }
    }
    
    engine = BotEngine(bot_config, {})
    
    # Test non-terminal agent (greeting_agent)
    greeting_prompt = engine._build_system_prompt("greeting_agent")
    
    # Verify all sections are present in correct order
    assert "You are a helpful customer service assistant." in greeting_prompt
    assert "Always be polite and professional" in greeting_prompt
    assert "Address the customer by name when possible" in greeting_prompt
    assert "Welcome the customer warmly" in greeting_prompt
    assert "Business hours: 9 AM to 6 PM" in greeting_prompt
    
    # Verify list formatting
    assert "- Always be polite and professional" in greeting_prompt
    assert "- Keep responses concise" in greeting_prompt
    assert "- Use simple language" in greeting_prompt
    assert "- Address the customer by name when possible" in greeting_prompt
    assert "- Business hours: 9 AM to 6 PM" in greeting_prompt
    
    # Verify no IMPORTANT section for non-terminal agent
    assert "IMPORTANT" not in greeting_prompt
    
    # Test terminal agent (closing_agent)
    closing_prompt = engine._build_system_prompt("closing_agent")
    
    # Verify IMPORTANT section is present
    assert "IMPORTANT" in closing_prompt
    assert "Thank you for contacting us. Have a great day!" in closing_prompt
    assert "your FINAL response must be EXACTLY:" in closing_prompt
    
    # Verify sections are separated by two newlines
    sections = greeting_prompt.split("\n\n")
    assert len(sections) >= 5  # At least 5 sections for greeting_agent
    
    print("✅ Integration test passed!")
    print("\n--- Greeting Agent Prompt ---")
    print(greeting_prompt)
    print("\n--- Closing Agent Prompt ---")
    print(closing_prompt)


if __name__ == "__main__":
    test_complete_system_prompt_integration()
