"""
Unit tests for chat_app.py command-line argument parsing.

Tests verify that parse_arguments correctly handles:
- Required --model argument
- Optional arguments with defaults (--bot-config, --customer, --advisor)
- Unrecognized arguments (should exit with error)
"""

import pytest
import sys
from unittest.mock import patch
from chat_app import parse_arguments


class TestParseArguments:
    """Test suite for parse_arguments function."""
    
    def test_required_model_argument(self):
        """Test that --model argument is required."""
        with patch('sys.argv', ['chat_app.py']):
            with pytest.raises(SystemExit) as exc_info:
                parse_arguments()
            # argparse exits with code 2 for missing required arguments
            assert exc_info.value.code == 2
    
    def test_model_only(self):
        """Test parsing with only required --model argument."""
        with patch('sys.argv', ['chat_app.py', '--model', 'llama3.2']):
            args = parse_arguments()
            assert args.model == 'llama3.2'
            assert args.bot_config == 'bot.json'  # default
            assert args.customer == 'Rajesh Kumar'  # default
            assert args.advisor == 'Amit Sharma'  # default
    
    def test_all_arguments(self):
        """Test parsing with all arguments provided."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'mistral',
            '--bot-config', 'custom_bot.json',
            '--customer', 'John Doe',
            '--advisor', 'Jane Smith'
        ]):
            args = parse_arguments()
            assert args.model == 'mistral'
            assert args.bot_config == 'custom_bot.json'
            assert args.customer == 'John Doe'
            assert args.advisor == 'Jane Smith'
    
    def test_custom_bot_config(self):
        """Test parsing with custom bot-config path."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'llama3.2',
            '--bot-config', '/path/to/bot.json'
        ]):
            args = parse_arguments()
            assert args.model == 'llama3.2'
            assert args.bot_config == '/path/to/bot.json'
            assert args.customer == 'Rajesh Kumar'  # default
            assert args.advisor == 'Amit Sharma'  # default
    
    def test_custom_customer_and_advisor(self):
        """Test parsing with custom customer and advisor names."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'qwen',
            '--customer', 'Alice',
            '--advisor', 'Bob'
        ]):
            args = parse_arguments()
            assert args.model == 'qwen'
            assert args.bot_config == 'bot.json'  # default
            assert args.customer == 'Alice'
            assert args.advisor == 'Bob'
    
    def test_unrecognized_argument(self):
        """Test that unrecognized arguments cause exit with error."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'llama3.2',
            '--unknown-arg', 'value'
        ]):
            with pytest.raises(SystemExit) as exc_info:
                parse_arguments()
            # argparse exits with code 2 for unrecognized arguments
            assert exc_info.value.code == 2
    
    def test_model_with_spaces(self):
        """Test parsing model name with spaces (edge case)."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'llama 3.2'
        ]):
            args = parse_arguments()
            assert args.model == 'llama 3.2'
    
    def test_customer_with_special_characters(self):
        """Test parsing customer name with special characters."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', 'llama3.2',
            '--customer', 'José García-López'
        ]):
            args = parse_arguments()
            assert args.customer == 'José García-López'
    
    def test_empty_string_arguments(self):
        """Test parsing with empty string values."""
        with patch('sys.argv', [
            'chat_app.py',
            '--model', '',
            '--customer', '',
            '--advisor', ''
        ]):
            args = parse_arguments()
            assert args.model == ''
            assert args.customer == ''
            assert args.advisor == ''
    
    def test_argument_order_independence(self):
        """Test that argument order doesn't matter."""
        with patch('sys.argv', [
            'chat_app.py',
            '--customer', 'Alice',
            '--bot-config', 'test.json',
            '--advisor', 'Bob',
            '--model', 'llama3.2'
        ]):
            args = parse_arguments()
            assert args.model == 'llama3.2'
            assert args.bot_config == 'test.json'
            assert args.customer == 'Alice'
            assert args.advisor == 'Bob'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
