"""
Unit tests for get_user_input function.

Tests the user input handling including:
- Empty input handling
- Input truncation
- EOF handling
"""

import pytest
from io import StringIO
import sys
from chat_app import get_user_input


def test_get_user_input_normal():
    """Test get_user_input with normal input."""
    # Mock stdin with normal input
    sys.stdin = StringIO("Hello, this is a test message\n")
    
    result = get_user_input()
    
    assert result == "Hello, this is a test message"


def test_get_user_input_ignores_empty():
    """Test get_user_input ignores empty input and waits for non-empty."""
    # Mock stdin with empty lines followed by valid input
    sys.stdin = StringIO("\n  \n\t\nValid input\n")
    
    result = get_user_input()
    
    assert result == "Valid input"


def test_get_user_input_truncates_long_input(capsys):
    """Test get_user_input truncates input exceeding 1000 characters."""
    # Create input with 1500 characters
    long_input = "a" * 1500
    sys.stdin = StringIO(long_input + "\n")
    
    result = get_user_input()
    
    # Check truncation
    assert len(result) == 1000
    assert result == "a" * 1000
    
    # Check warning message
    captured = capsys.readouterr()
    assert "Warning: Input truncated to 1000 characters" in captured.err


def test_get_user_input_exactly_1000_chars():
    """Test get_user_input with exactly 1000 characters (no truncation)."""
    # Create input with exactly 1000 characters
    input_1000 = "b" * 1000
    sys.stdin = StringIO(input_1000 + "\n")
    
    result = get_user_input()
    
    assert len(result) == 1000
    assert result == "b" * 1000


def test_get_user_input_eof():
    """Test get_user_input raises EOFError on Ctrl+D."""
    # Mock stdin with EOF (empty string)
    sys.stdin = StringIO("")
    
    with pytest.raises(EOFError) as exc_info:
        get_user_input()
    
    assert "EOF detected (Ctrl+D)" in str(exc_info.value)


def test_get_user_input_with_whitespace():
    """Test get_user_input with input containing whitespace."""
    sys.stdin = StringIO("  Hello with spaces  \n")
    
    result = get_user_input()
    
    # Should preserve the original input (not strip it)
    assert result == "  Hello with spaces  "


def test_get_user_input_multiple_empty_then_valid():
    """Test get_user_input skips multiple empty inputs."""
    # Multiple empty lines followed by valid input
    sys.stdin = StringIO("\n\n\n\n\nFinally valid\n")
    
    result = get_user_input()
    
    assert result == "Finally valid"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
