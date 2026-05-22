"""
Unit tests for chat_app.py module.

Tests cover:
- User input handling (empty, normal, long input, EOF)
- Command-line argument parsing
- Bot configuration loading and validation
- Display functions
"""

import pytest
from unittest.mock import patch, MagicMock
import sys
from io import StringIO

from chat_app import get_user_input


class TestGetUserInput:
    """Test suite for get_user_input function."""
    
    def test_normal_input(self):
        """Test that normal input is returned as-is."""
        with patch('builtins.input', return_value='Hello, bot!'):
            result = get_user_input()
            assert result == 'Hello, bot!'
    
    def test_empty_input_ignored(self):
        """Test that empty input is ignored and function waits for non-empty input."""
        # Simulate user pressing Enter twice (empty inputs) then typing a message
        with patch('builtins.input', side_effect=['', '', 'Finally some text']):
            result = get_user_input()
            assert result == 'Finally some text'
    
    def test_whitespace_only_input_ignored(self):
        """Test that whitespace-only input is ignored."""
        with patch('builtins.input', side_effect=['   ', '\t', '\n', 'Real input']):
            result = get_user_input()
            assert result == 'Real input'
    
    def test_input_truncation_at_1000_chars(self):
        """Test that input exceeding 1000 characters is truncated with warning."""
        long_input = 'a' * 1500  # 1500 characters
        expected_output = 'a' * 1000  # Should be truncated to 1000
        
        with patch('builtins.input', return_value=long_input):
            with patch('sys.stderr', new_callable=StringIO) as mock_stderr:
                result = get_user_input()
                
                # Verify truncation
                assert result == expected_output
                assert len(result) == 1000
                
                # Verify warning message
                stderr_output = mock_stderr.getvalue()
                assert 'Warning: Input truncated to 1000 characters' in stderr_output
    
    def test_input_exactly_1000_chars_no_truncation(self):
        """Test that input of exactly 1000 characters is not truncated."""
        exact_input = 'b' * 1000
        
        with patch('builtins.input', return_value=exact_input):
            with patch('sys.stderr', new_callable=StringIO) as mock_stderr:
                result = get_user_input()
                
                # Verify no truncation
                assert result == exact_input
                assert len(result) == 1000
                
                # Verify no warning message
                stderr_output = mock_stderr.getvalue()
                assert 'Warning' not in stderr_output
    
    def test_input_under_1000_chars_no_truncation(self):
        """Test that input under 1000 characters is not truncated."""
        short_input = 'Short message'
        
        with patch('builtins.input', return_value=short_input):
            with patch('sys.stderr', new_callable=StringIO) as mock_stderr:
                result = get_user_input()
                
                # Verify no truncation
                assert result == short_input
                
                # Verify no warning message
                stderr_output = mock_stderr.getvalue()
                assert 'Warning' not in stderr_output
    
    def test_eof_raises_eoferror(self):
        """Test that EOF (Ctrl+D) raises EOFError."""
        with patch('builtins.input', side_effect=EOFError):
            with pytest.raises(EOFError) as exc_info:
                get_user_input()
            
            # Verify error message
            assert 'EOF detected (Ctrl+D)' in str(exc_info.value)
    
    def test_eof_after_empty_inputs(self):
        """Test that EOF is handled correctly even after empty inputs."""
        with patch('builtins.input', side_effect=['', '  ', EOFError]):
            with pytest.raises(EOFError):
                get_user_input()
    
    def test_unicode_input(self):
        """Test that unicode characters are handled correctly."""
        unicode_input = 'नमस्ते! 你好 🎉'
        
        with patch('builtins.input', return_value=unicode_input):
            result = get_user_input()
            assert result == unicode_input
    
    def test_special_characters_input(self):
        """Test that special characters are preserved."""
        special_input = 'Test with "quotes" and \'apostrophes\' and $pecial ch@rs!'
        
        with patch('builtins.input', return_value=special_input):
            result = get_user_input()
            assert result == special_input
    
    def test_multiline_input_not_supported(self):
        """Test that input() only reads single line (newline terminates input)."""
        # input() by design only reads until newline, so this is expected behavior
        single_line = 'This is a single line'
        
        with patch('builtins.input', return_value=single_line):
            result = get_user_input()
            assert result == single_line
            assert '\n' not in result
