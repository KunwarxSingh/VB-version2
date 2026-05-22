"""
Unit tests for display functions in chat_app.py module.

Tests cover:
- display_message: Show "[agent_name] message"
- display_routing_transition: Show "🔀 agent_a → agent_b"
- display_routing_conflict: Show "⚡ ROUTING CONFLICT (turn N): supervisor→X vs agent→Y"
- display_loop_detection: Show "⛔ Loop: {type} — forcing {agent}"
"""

import pytest
from unittest.mock import patch
from io import StringIO

from chat_app import (
    display_message,
    display_routing_transition,
    display_routing_conflict,
    display_loop_detection
)


class TestDisplayMessage:
    """Test suite for display_message function."""
    
    def test_display_message_basic(self):
        """Test that message is displayed with agent name in brackets."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("greeting_agent", "Hello! How can I help you?")
            output = mock_stdout.getvalue()
            assert output == "[greeting_agent] Hello! How can I help you?\n"
    
    def test_display_message_with_unicode(self):
        """Test that unicode characters in message are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("hindi_agent", "नमस्ते! आपकी क्या मदद कर सकता हूं?")
            output = mock_stdout.getvalue()
            assert output == "[hindi_agent] नमस्ते! आपकी क्या मदद कर सकता हूं?\n"
    
    def test_display_message_with_emoji(self):
        """Test that emoji in message are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("friendly_agent", "Great! 🎉 Let me help you!")
            output = mock_stdout.getvalue()
            assert output == "[friendly_agent] Great! 🎉 Let me help you!\n"
    
    def test_display_message_empty_message(self):
        """Test that empty message is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("test_agent", "")
            output = mock_stdout.getvalue()
            assert output == "[test_agent] \n"
    
    def test_display_message_multiline(self):
        """Test that multiline message is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("info_agent", "Line 1\nLine 2\nLine 3")
            output = mock_stdout.getvalue()
            assert output == "[info_agent] Line 1\nLine 2\nLine 3\n"
    
    def test_display_message_special_characters(self):
        """Test that special characters in message are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("test_agent", "Price: $100, Discount: 20%")
            output = mock_stdout.getvalue()
            assert output == "[test_agent] Price: $100, Discount: 20%\n"


class TestDisplayRoutingTransition:
    """Test suite for display_routing_transition function."""
    
    def test_display_routing_transition_basic(self):
        """Test that routing transition is displayed with emoji and arrow."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("greeting_agent", "info_agent")
            output = mock_stdout.getvalue()
            assert output == "🔀 greeting_agent → info_agent\n"
    
    def test_display_routing_transition_same_agent(self):
        """Test that transition to same agent is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("test_agent", "test_agent")
            output = mock_stdout.getvalue()
            assert output == "🔀 test_agent → test_agent\n"
    
    def test_display_routing_transition_long_names(self):
        """Test that long agent names are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition(
                "very_long_agent_name_for_testing",
                "another_very_long_agent_name"
            )
            output = mock_stdout.getvalue()
            assert output == "🔀 very_long_agent_name_for_testing → another_very_long_agent_name\n"
    
    def test_display_routing_transition_special_chars(self):
        """Test that agent names with special characters are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("agent_1", "agent_2")
            output = mock_stdout.getvalue()
            assert output == "🔀 agent_1 → agent_2\n"
    
    def test_display_routing_transition_emoji_present(self):
        """Test that the routing emoji (🔀) is present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("agent_a", "agent_b")
            output = mock_stdout.getvalue()
            assert "🔀" in output
    
    def test_display_routing_transition_arrow_present(self):
        """Test that the arrow (→) is present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("agent_a", "agent_b")
            output = mock_stdout.getvalue()
            assert "→" in output


class TestDisplayRoutingConflict:
    """Test suite for display_routing_conflict function."""
    
    def test_display_routing_conflict_basic(self):
        """Test that routing conflict is displayed with correct format."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(5, "info_agent", "callback_agent")
            output = mock_stdout.getvalue()
            assert output == "⚡ ROUTING CONFLICT (turn 5): supervisor→info_agent vs agent→callback_agent\n"
    
    def test_display_routing_conflict_turn_1(self):
        """Test that conflict on turn 1 is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(1, "agent_a", "agent_b")
            output = mock_stdout.getvalue()
            assert output == "⚡ ROUTING CONFLICT (turn 1): supervisor→agent_a vs agent→agent_b\n"
    
    def test_display_routing_conflict_high_turn_number(self):
        """Test that conflict with high turn number is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(999, "agent_x", "agent_y")
            output = mock_stdout.getvalue()
            assert output == "⚡ ROUTING CONFLICT (turn 999): supervisor→agent_x vs agent→agent_y\n"
    
    def test_display_routing_conflict_emoji_present(self):
        """Test that the conflict emoji (⚡) is present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(3, "agent_a", "agent_b")
            output = mock_stdout.getvalue()
            assert "⚡" in output
    
    def test_display_routing_conflict_format_keywords(self):
        """Test that all required keywords are present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(7, "supervisor_choice", "agent_choice")
            output = mock_stdout.getvalue()
            assert "ROUTING CONFLICT" in output
            assert "turn 7" in output
            assert "supervisor→supervisor_choice" in output
            assert "agent→agent_choice" in output
            assert "vs" in output
    
    def test_display_routing_conflict_long_agent_names(self):
        """Test that long agent names in conflict are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_conflict(
                10,
                "very_long_supervisor_agent_name",
                "very_long_agent_suggestion_name"
            )
            output = mock_stdout.getvalue()
            assert "very_long_supervisor_agent_name" in output
            assert "very_long_agent_suggestion_name" in output


class TestDisplayLoopDetection:
    """Test suite for display_loop_detection function."""
    
    def test_display_loop_detection_stuck_agent(self):
        """Test that stuck-agent loop is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("stuck-agent (greeting_agent ×3)", "fallback_agent")
            output = mock_stdout.getvalue()
            assert output == "⛔ Loop: stuck-agent (greeting_agent ×3) — forcing fallback_agent\n"
    
    def test_display_loop_detection_ping_pong(self):
        """Test that ping-pong loop is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("ping-pong (agent_a↔agent_b ×3)", "closing_agent")
            output = mock_stdout.getvalue()
            assert output == "⛔ Loop: ping-pong (agent_a↔agent_b ×3) — forcing closing_agent\n"
    
    def test_display_loop_detection_max_turns(self):
        """Test that max-turns loop is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("max-turns (28)", "closing_agent")
            output = mock_stdout.getvalue()
            assert output == "⛔ Loop: max-turns (28) — forcing closing_agent\n"
    
    def test_display_loop_detection_emoji_present(self):
        """Test that the loop emoji (⛔) is present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("stuck-agent (test ×3)", "fallback")
            output = mock_stdout.getvalue()
            assert "⛔" in output
    
    def test_display_loop_detection_format_keywords(self):
        """Test that all required keywords are present in output."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("stuck-agent (agent ×3)", "target")
            output = mock_stdout.getvalue()
            assert "Loop:" in output
            assert "forcing" in output
            assert "—" in output
    
    def test_display_loop_detection_custom_loop_type(self):
        """Test that custom loop type is displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection("custom-loop-type", "some_agent")
            output = mock_stdout.getvalue()
            assert output == "⛔ Loop: custom-loop-type — forcing some_agent\n"
    
    def test_display_loop_detection_long_names(self):
        """Test that long agent names in loop detection are displayed correctly."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_loop_detection(
                "stuck-agent (very_long_agent_name_here ×3)",
                "very_long_fallback_agent_name"
            )
            output = mock_stdout.getvalue()
            assert "very_long_agent_name_here" in output
            assert "very_long_fallback_agent_name" in output


class TestDisplayFunctionsIntegration:
    """Integration tests for display functions working together."""
    
    def test_all_display_functions_use_correct_emojis(self):
        """Test that each display function uses its designated emoji."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("agent", "message")
            display_routing_transition("a", "b")
            display_routing_conflict(1, "x", "y")
            display_loop_detection("type", "target")
            
            output = mock_stdout.getvalue()
            
            # Check that each emoji appears exactly once
            assert output.count("🔀") == 1
            assert output.count("⚡") == 1
            assert output.count("⛔") == 1
    
    def test_display_functions_output_separate_lines(self):
        """Test that each display function outputs on a separate line."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_message("agent1", "message1")
            display_routing_transition("agent1", "agent2")
            display_message("agent2", "message2")
            
            output = mock_stdout.getvalue()
            lines = output.split('\n')
            
            # Should have 3 lines plus empty string after final newline
            assert len(lines) == 4
            assert lines[0] == "[agent1] message1"
            assert lines[1] == "🔀 agent1 → agent2"
            assert lines[2] == "[agent2] message2"
            assert lines[3] == ""
    
    def test_display_functions_preserve_order(self):
        """Test that display functions output in the order they are called."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            display_routing_transition("a", "b")
            display_routing_conflict(1, "x", "y")
            display_loop_detection("type", "target")
            display_message("agent", "message")
            
            output = mock_stdout.getvalue()
            lines = output.split('\n')
            
            assert "🔀" in lines[0]
            assert "⚡" in lines[1]
            assert "⛔" in lines[2]
            assert "[agent]" in lines[3]
