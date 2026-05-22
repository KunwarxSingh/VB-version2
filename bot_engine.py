"""
Bot Engine for JSON-configured multi-agent conversational bots.

This module provides the core logic for managing multi-agent conversations,
including configuration loading, routing, response generation, and end-call detection.
"""

import re
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from ollama_client import OllamaClient

# Configure logging
logger = logging.getLogger(__name__)


class BotEngine:
    """
    Core engine for managing multi-agent conversational bots.
    
    This class handles bot configuration, template variable substitution,
    routing decisions, loop detection, and conversation management.
    """
    
    def __init__(self, bot_config: dict, variables: dict, ollama_client: OllamaClient = None):
        """
        Initialize bot engine with configuration and template variables.
        
        Args:
            bot_config: Parsed bot.json dictionary
            variables: Template variable substitutions (e.g., {"customer_name": "Rajesh"})
            ollama_client: OllamaClient instance for LLM inference (optional for testing)
        
        Raises:
            ValueError: If bot_config is invalid or missing required fields
        """
        self._validate_config(bot_config)
        
        # Store original config
        self.bot_config = bot_config
        
        # Store OllamaClient instance
        self.ollama_client = ollama_client
        
        # Add reserved variables to the variables dictionary
        self.variables = self._generate_reserved_variables(variables)
        
        # Perform template substitution once during initialization
        self._substitute_templates()
        
        # Initialize conversation state
        self.current_agent = bot_config["supervisor_config"]["initial_agent"]
        self._call_ended = False
        self._turn_count = 0
        self._route_history = []
        self._ending_agent = None
        self._end_reason = None
        self._loop_detections = []
        self._routing_conflicts = []
        
    def _validate_config(self, config: dict) -> None:
        """
        Validate bot configuration structure and required fields.
        
        Args:
            config: Bot configuration dictionary
        
        Raises:
            ValueError: If configuration is invalid
        """
        # Check if config is a dictionary
        if not isinstance(config, dict):
            raise ValueError("Bot configuration must be a dictionary")
        
        # Check for required top-level fields
        if "agents" not in config:
            raise ValueError("Missing required field: 'agents'")
        
        if "supervisor_config" not in config:
            raise ValueError("Missing required field: 'supervisor_config'")
        
        # Validate agents field
        if not isinstance(config["agents"], dict):
            raise ValueError("Field 'agents' must be a dictionary")
        
        if len(config["agents"]) == 0:
            raise ValueError("Field 'agents' must be a non-empty dictionary")
        
        # Validate supervisor_config field
        if not isinstance(config["supervisor_config"], dict):
            raise ValueError("Field 'supervisor_config' must be a dictionary")
        
        if "initial_agent" not in config["supervisor_config"]:
            raise ValueError("Missing required field: 'supervisor_config.initial_agent'")
        
        initial_agent = config["supervisor_config"]["initial_agent"]
        
        if not isinstance(initial_agent, str):
            raise ValueError("Field 'initial_agent' must be a string")
        
        if initial_agent not in config["agents"]:
            raise ValueError(
                f"initial_agent '{initial_agent}' does not exist in agents dictionary"
            )
        
        # Validate agent references in available_agents
        for agent_name, agent_config in config["agents"].items():
            if "available_agents" in agent_config:
                available = agent_config["available_agents"]
                if isinstance(available, list):
                    for ref_agent in available:
                        if ref_agent not in config["agents"]:
                            logger.warning(
                                f"Warning: Agent '{agent_name}' references "
                                f"non-existent agent '{ref_agent}' in available_agents"
                            )
    
    def _generate_reserved_variables(self, variables: dict) -> dict:
        """
        Generate reserved variables and merge with user-provided variables.
        
        Args:
            variables: User-provided template variables
        
        Returns:
            Dictionary containing both user and reserved variables
        """
        now = datetime.now()
        
        reserved = {
            "current_date": now.strftime("%Y-%m-%d"),
            "current_day": now.strftime("%A"),
            "current_time": now.strftime("%H:%M"),
            # Aliases used by bot.json templates
            "reserved_current_date": now.strftime("%Y-%m-%d"),
            "reserved_current_time": now.strftime("%H:%M"),
        }
        
        # Merge user variables with reserved variables
        # User variables take precedence if there's a conflict
        result = reserved.copy()
        result.update(variables)
        
        return result
    
    def _fill(self, text: str) -> str:
        """
        Substitute template variables in text.
        
        Replaces all placeholders matching ${variable_name} with corresponding
        values from the variables dictionary. Variable names must start with a
        letter and contain only lowercase letters, underscores, and digits.
        
        Nested placeholder syntax (e.g., ${var_${other}}) is treated as literal
        text and not substituted.
        
        Args:
            text: Text containing template placeholders
        
        Returns:
            Text with substituted variables. Undefined placeholders remain unchanged.
        """
        if not isinstance(text, str):
            return text
        
        # First, find all placeholders and check for nested syntax
        # Pattern matches ${...} where ... can be anything
        all_placeholders = re.finditer(r'\$\{([^}]+)\}', text)
        
        # Build a list of valid (non-nested) placeholders to replace
        replacements = []
        for match in all_placeholders:
            content = match.group(1)
            # Check if this placeholder contains nested ${ syntax
            if '${' in content:
                # Skip nested placeholders - treat as literal text
                continue
            
            # Check if the content matches valid variable name pattern (uppercase allowed for bot vars)
            if re.match(r'^[a-zA-Z][a-zA-Z0-9_]*$', content):
                # This is a valid, non-nested placeholder
                if content in self.variables:
                    replacements.append((match.start(), match.end(), str(self.variables[content])))
        
        # Apply replacements in reverse order to maintain positions
        result = text
        for start, end, replacement in reversed(replacements):
            result = result[:start] + replacement + result[end:]
        
        return result
    
    def _substitute_templates(self) -> None:
        """
        Perform template substitution on all relevant fields during initialization.
        
        This method substitutes variables in:
        - system_prompt for all agents
        - knowledge_base for all agents
        - Final_Message_Prompt in agent tools
        """
        # Substitute in supervisor_config.system_prompt if present
        if "system_prompt" in self.bot_config["supervisor_config"]:
            self.bot_config["supervisor_config"]["system_prompt"] = self._fill(
                self.bot_config["supervisor_config"]["system_prompt"]
            )

        # Substitute in global_instructions (agent_persona, rules, guidelines, summary)
        if "global_instructions" in self.bot_config:
            gi = self.bot_config["global_instructions"]
            for field in ("agent_persona",):
                if field in gi and isinstance(gi[field], str):
                    gi[field] = self._fill(gi[field])
            if "summary_of_calls" in gi and isinstance(gi["summary_of_calls"], dict):
                soc = gi["summary_of_calls"]
                if "summary_value" in soc:
                    soc["summary_value"] = self._fill(str(soc["summary_value"]))
                if "summary_prompt_suffix" in soc:
                    soc["summary_prompt_suffix"] = self._fill(soc["summary_prompt_suffix"])

        # Substitute in each agent's configuration
        for agent_name, agent_config in self.bot_config["agents"].items():
            # Substitute system_prompt
            if "system_prompt" in agent_config:
                agent_config["system_prompt"] = self._fill(agent_config["system_prompt"])
            
            # Substitute knowledge_base
            if "knowledge_base" in agent_config:
                kb = agent_config["knowledge_base"]
                if isinstance(kb, str):
                    agent_config["knowledge_base"] = self._fill(kb)
                elif isinstance(kb, list):
                    agent_config["knowledge_base"] = [
                        self._fill(item) if isinstance(item, str) else item
                        for item in kb
                    ]
            
            # Substitute Final_Message_Prompt in tools
            if "metadata" in agent_config and "tools" in agent_config["metadata"]:
                tools = agent_config["metadata"]["tools"]
                if isinstance(tools, list):
                    for tool in tools:
                        if isinstance(tool, dict) and "Final_Message_Prompt" in tool:
                            tool["Final_Message_Prompt"] = self._fill(
                                tool["Final_Message_Prompt"]
                            )
    
    def _agent(self, name: str) -> dict:
        """
        Get agent configuration by name.
        
        Args:
            name: Agent name
        
        Returns:
            Agent configuration dictionary
        
        Raises:
            KeyError: If agent does not exist
        """
        return self.bot_config["agents"][name]
    
    def _all_agent_names(self) -> List[str]:
        """
        Get list of all agent names.
        
        Returns:
            List of agent names from bot configuration
        """
        return list(self.bot_config["agents"].keys())
    
    def _available_agents(self, agent_name: str) -> List[str]:
        """
        Get list of agents this agent can route to.
        
        Args:
            agent_name: Name of the agent
        
        Returns:
            List of available agent names, or empty list if not specified
        """
        agent_config = self._agent(agent_name)
        available = agent_config.get("available_agents", [])
        
        # Ensure we return a list
        if not isinstance(available, list):
            return []
        
        return available
    
    def _is_terminal_agent(self, agent_name: str) -> bool:
        """
        Check if agent has end_call_tool configuration.
        
        A terminal agent is one that has End_Call_Condition or Final_Message_Prompt
        in its tools metadata.
        
        Args:
            agent_name: Name of the agent
        
        Returns:
            True if agent is a terminal agent, False otherwise
        """
        agent_config = self._agent(agent_name)
        
        # Check if metadata and tools exist
        if "metadata" not in agent_config:
            return False
        
        if "tools" not in agent_config["metadata"]:
            return False
        
        tools = agent_config["metadata"]["tools"]
        if not isinstance(tools, list):
            return False
        
        # Check each tool for End_Call_Condition or Final_Message_Prompt
        for tool in tools:
            if isinstance(tool, dict):
                if "End_Call_Condition" in tool or "Final_Message_Prompt" in tool:
                    return True
        
        return False
    
    def _get_final_message_prompt(self, agent_name: str) -> Optional[str]:
        """
        Extract Final_Message_Prompt from agent's tools.
        
        Args:
            agent_name: Name of the agent
        
        Returns:
            Final_Message_Prompt string if found, None otherwise
        """
        agent_config = self._agent(agent_name)
        
        # Check if metadata and tools exist
        if "metadata" not in agent_config:
            return None
        
        if "tools" not in agent_config["metadata"]:
            return None
        
        tools = agent_config["metadata"]["tools"]
        if not isinstance(tools, list):
            return None
        
        # Find the first tool with Final_Message_Prompt
        for tool in tools:
            if isinstance(tool, dict) and "Final_Message_Prompt" in tool:
                return tool["Final_Message_Prompt"]
        
        return None
    
    def _get_end_call_condition(self, agent_name: str) -> Optional[str]:
        """
        Extract End_Call_Condition from agent's tools.
        
        Args:
            agent_name: Name of the agent
        
        Returns:
            End_Call_Condition string if found, None otherwise
        """
        agent_config = self._agent(agent_name)
        
        # Check if metadata and tools exist
        if "metadata" not in agent_config:
            return None
        
        if "tools" not in agent_config["metadata"]:
            return None
        
        tools = agent_config["metadata"]["tools"]
        if not isinstance(tools, list):
            return None
        
        # Find the first tool with End_Call_Condition
        for tool in tools:
            if isinstance(tool, dict) and "End_Call_Condition" in tool:
                return tool["End_Call_Condition"]
        
        return None
    
    def _parse_agent_name(self, raw_output: str) -> Optional[str]:
        """
        Parse agent name from LLM output.
        
        Extracts the first valid agent name found in the LLM's response.
        
        Args:
            raw_output: Raw text output from LLM
        
        Returns:
            Agent name if found and valid, None otherwise
        """
        if not raw_output:
            return None
        
        # Clean the output
        cleaned = raw_output.strip()
        
        # Try to find an exact match with any agent name
        all_agents = self._all_agent_names()
        for agent_name in all_agents:
            if agent_name in cleaned:
                return agent_name
        
        # If no exact match, return None
        return None
    
    def _supervisor_signal(self, conversation_history: List[dict]) -> Optional[str]:
        """
        Get supervisor's routing decision.
        
        The supervisor evaluates the conversation against its system_prompt and
        all available agents to determine which agent should handle the next turn.
        This is the authoritative routing signal.
        
        Args:
            conversation_history: List of conversation messages
        
        Returns:
            Selected agent name, or None if decision fails
        """
        sup = self.bot_config["supervisor_config"]
        supervisor_prompt = sup.get("system_prompt", "")
        
        # Full agent menu with descriptions
        agent_menu = "\n".join(
            f'  "{name}": {cfg.get("description", "(no description)")[:200]}'
            for name, cfg in self.bot_config["agents"].items()
        )
        
        # Current agent's available_agents list — passed as context (not hard fence)
        available = self._available_agents(self.current_agent)
        available_hint = (
            f"The current agent '{self.current_agent}' can typically hand off to: "
            f"{', '.join(available)}. "
            f"You may override this if your routing rules explicitly require a different agent."
            if available else
            f"The current agent '{self.current_agent}' is a terminal agent."
        )
        
        # Current agent's next_agent_description — local routing hint
        next_desc = self._agent(self.current_agent).get("next_agent_description", "").strip()
        next_hint = f"\nCurrent agent routing note: {next_desc}" if next_desc else ""
        
        # Get the LAST BOT MESSAGE and LAST USER MESSAGE for context
        last_bot_msg = None
        last_user_msg = None
        last_bot_agent = None
        
        for msg in reversed(conversation_history):
            if msg["role"] == "user" and last_user_msg is None:
                last_user_msg = msg["content"]
            elif msg["role"] == "bot" and last_bot_msg is None:
                last_bot_msg = msg["content"]
                last_bot_agent = msg.get("agent", self.current_agent)
                break
        
        # Build conversation context from recent messages
        conv_lines = []
        for msg in conversation_history[-10:]:
            role = "Bot" if msg["role"] == "bot" else "User"
            agent_info = f" ({msg.get('agent', 'unknown')})" if msg["role"] == "bot" else ""
            conv_lines.append(f"{role}{agent_info}: {msg['content']}")
        
        conv_text = "\n".join(conv_lines) if conv_lines else "(no conversation yet)"
        
        # Build prompt for supervisor routing decision with STRONG context emphasis
        prompt = f"""{supervisor_prompt}

--- ALL AGENTS ---
{agent_menu}

--- CURRENT STATE ---
Current agent: {self.current_agent}
Previous agent in conversation: {last_bot_agent if last_bot_agent else self.current_agent}
{available_hint}{next_hint}

--- IMMEDIATE CONVERSATION CONTEXT ---
{conv_text}

Based on the routing rules above and the latest user message, which agent should respond next?
Reply with ONLY the agent name — nothing else. Must be one of:
{", ".join(self._all_agent_names())}"""
        
        # Use OllamaClient for deterministic routing decision
        if self.ollama_client is None:
            return None
        
        try:
            raw = self.ollama_client.quick_decision(prompt, max_tokens=20)
            return self._parse_agent_name(raw)
        except Exception as e:
            logger.error(f"Error in _supervisor_signal: {e}")
            return None
    
    def _route(self, conversation_history: List[dict]) -> str:
        """
        Route to the next agent using the supervisor signal.

        Terminal agents (empty available_agents) stay put until end-call fires.
        """
        available = self._available_agents(self.current_agent)
        if not available and self._is_terminal_agent(self.current_agent):
            return self.current_agent

        sup_pick = self._supervisor_signal(conversation_history)
        if not sup_pick or sup_pick not in self._all_agent_names():
            return self.current_agent

        return sup_pick
    
    def _detect_loop(self) -> Optional[str]:
        """Detect stuck-agent, ping-pong, or max-turns loop conditions."""
        history = self._route_history
        _excluded = {"closing_agent", "voicemail_agent"}

        # 1. Stuck agent: same agent repeated 3 consecutive times at the end
        if len(history) >= 3:
            last3 = history[-3:]
            if len(set(last3)) == 1 and last3[0] not in _excluded:
                agent = last3[0]
                logger.warning(f"⛔ stuck-agent: '{agent}' ×3")
                return self._get_fallback_agent("fallback_agent")

        # 2. Ping-pong: strict [A, B, A, B, A, B] alternation where A ≠ B
        if len(history) >= 6:
            last6 = history[-6:]
            evens = last6[0::2]
            odds  = last6[1::2]
            if len(set(evens)) == 1 and len(set(odds)) == 1 and evens[0] != odds[0]:
                logger.warning(f"⛔ ping-pong: '{evens[0]}' ↔ '{odds[0]}' ×3")
                return self._get_fallback_agent("closing_agent")

        # 3. Max turns: hard ceiling at 28
        if self._turn_count >= 28:
            logger.warning(f"⛔ max-turns: {self._turn_count} turns reached")
            return self._get_fallback_agent("closing_agent")

        return None
    
    def _get_fallback_agent(self, preferred_agent: str) -> str:
        """
        Get fallback agent with cascading fallback logic.
        
        This method implements the fallback logic:
        - If preferred_agent exists, return it
        - If preferred_agent is "fallback_agent" and doesn't exist, try "closing_agent"
        - If preferred_agent is "closing_agent" and doesn't exist, use initial_agent
        - Otherwise, use initial_agent
        
        Args:
            preferred_agent: The preferred agent name (e.g., "fallback_agent", "closing_agent")
        
        Returns:
            Agent name to use (guaranteed to exist)
        """
        all_agents = self._all_agent_names()
        initial_agent = self.bot_config["supervisor_config"]["initial_agent"]
        
        # If preferred agent exists, use it
        if preferred_agent in all_agents:
            return preferred_agent
        
        # Cascading fallback logic
        if preferred_agent == "fallback_agent":
            # Try closing_agent as fallback
            if "closing_agent" in all_agents:
                logger.warning(f"fallback_agent does not exist, using closing_agent")
                return "closing_agent"
            else:
                logger.warning(f"fallback_agent and closing_agent do not exist, using initial_agent")
                return initial_agent
        elif preferred_agent == "closing_agent":
            # Use initial_agent as fallback
            logger.warning(f"closing_agent does not exist, using initial_agent")
            return initial_agent
        else:
            # For any other agent, use initial_agent
            return initial_agent
    
    def _build_system_prompt(self, agent_name: str) -> str:
        """
        Build complete system prompt for agent.
        
        Concatenates sections in order:
        1. global_instructions.agent_persona
        2. global_instructions.llm_prompting_rules
        3. global_instructions.response_guidelines
        4. agent.system_prompt
        5. agent.knowledge_base
        6. Final_Message_Prompt (for terminal agents only)
        
        Args:
            agent_name: Name of the agent
        
        Returns:
            Complete system prompt string
        """
        sections = []
        
        # 1. global_instructions.agent_persona
        if "global_instructions" in self.bot_config:
            global_inst = self.bot_config["global_instructions"]
            
            if "agent_persona" in global_inst:
                persona = global_inst["agent_persona"]
                if persona:
                    sections.append(str(persona))
            
            # 2. global_instructions.llm_prompting_rules
            if "llm_prompting_rules" in global_inst:
                rules = global_inst["llm_prompting_rules"]
                if rules:
                    if isinstance(rules, list):
                        # Format as bulleted list
                        formatted_rules = "\n".join(f"- {rule}" for rule in rules)
                        sections.append(formatted_rules)
                    else:
                        sections.append(str(rules))
            
            # 3. global_instructions.response_guidelines
            if "response_guidelines" in global_inst:
                guidelines = global_inst["response_guidelines"]
                if guidelines:
                    if isinstance(guidelines, list):
                        # Format as bulleted list
                        formatted_guidelines = "\n".join(f"- {guideline}" for guideline in guidelines)
                        sections.append(formatted_guidelines)
                    else:
                        sections.append(str(guidelines))
        
        # 4. agent.system_prompt
        agent_config = self._agent(agent_name)
        if "system_prompt" in agent_config:
            sys_prompt = agent_config["system_prompt"]
            if sys_prompt:
                sections.append(str(sys_prompt))
        
        # 5. agent.knowledge_base
        if "knowledge_base" in agent_config:
            kb = agent_config["knowledge_base"]
            if kb:
                if isinstance(kb, list):
                    # Format as bulleted list with "- " prefix
                    formatted_kb = "\n".join(f"- {item}" for item in kb)
                    sections.append(formatted_kb)
                else:
                    sections.append(str(kb))
        
        # 6. Final_Message_Prompt (for terminal agents only)
        if self._is_terminal_agent(agent_name):
            final_msg = self._get_final_message_prompt(agent_name)
            if final_msg:
                important_section = (
                    f"IMPORTANT — When you have completed your task and are ready to end the call:\n"
                    f"1. {final_msg}\n"
                    f"2. On the very last line of your response write EXACTLY: end_call_tool\n"
                    f"Do NOT write end_call_tool until you are truly done. "
                    f"Do NOT write anything after end_call_tool."
                )
                sections.append(important_section)
        
        # Join sections with two newlines
        return "\n\n".join(sections)
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace in text for comparison.
        
        Replaces multiple consecutive spaces with a single space and
        trims leading/trailing whitespace.
        
        Args:
            text: Text to normalize
        
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        # Replace multiple spaces with single space
        normalized = re.sub(r'\s+', ' ', text)
        
        # Trim leading/trailing whitespace
        return normalized.strip()
    
    def _clean_reply(self, reply: str) -> str:
        """
        Strip "end_call_tool" text from displayed response.
        
        Removes all occurrences of "end_call_tool" (case-insensitive) from
        the reply while preserving all other content.
        
        Args:
            reply: Bot response text
        
        Returns:
            Cleaned response text
        """
        if not reply:
            return reply
        
        # Remove "end_call_tool" case-insensitively
        cleaned = re.sub(r'end_call_tool', '', reply, flags=re.IGNORECASE)
        
        # Normalize whitespace after removal
        return self._normalize_whitespace(cleaned)
    
    def _llm_end_call_check(self, agent_name: str, reply: str,
                            conversation_history: List[dict]) -> bool:
        """
        Evaluate End_Call_Condition using LLM with 5s timeout.
        
        This method uses the LLM to evaluate whether the End_Call_Condition
        is met based on the conversation history and the bot's reply.
        
        Args:
            agent_name: Name of the terminal agent
            reply: Bot's response text
            conversation_history: List of conversation messages
        
        Returns:
            True if End_Call_Condition is met, False otherwise
        """
        end_call_condition = self._get_end_call_condition(agent_name)
        
        if not end_call_condition:
            return False
        
        # Build conversation context from recent messages
        conv_lines = []
        for msg in conversation_history[-10:]:
            role = "Bot" if msg["role"] == "bot" else "User"
            conv_lines.append(f"{role}: {msg['content']}")
        conv_text = "\n".join(conv_lines) if conv_lines else "(no conversation yet)"
        
        # Build prompt for LLM evaluation
        prompt = f"""You are evaluating whether a conversation should end based on a specific condition.

IMPORTANT: Be CONSERVATIVE. Only return YES if you are CERTAIN that EVERY requirement in the End-Call Condition is fully satisfied. If the condition mentions completing a sequence, flow, or "final closure", all steps of that sequence must be visible and complete in the conversation. Partial completion is NOT sufficient — return NO if any required step is missing.

End-Call Condition:
{end_call_condition}

Recent Conversation:
{conv_text}

Bot's Latest Reply:
{reply}

Has EVERY requirement in the End-Call Condition been fully met? (Check the full conversation — if a sequence or closure step is required, it must actually appear.)
Reply with ONLY "YES" or "NO" — nothing else."""
        
        # Use OllamaClient with 5 second timeout
        if self.ollama_client is None:
            return False
        
        try:
            raw = self.ollama_client.quick_decision(prompt, max_tokens=5)
            response = raw.strip().upper()
            return "YES" in response
        except Exception as e:
            logger.error(f"End-call condition evaluation failed: {e}")
            return False
    
    def _reply_signals_end(self, agent_name: str, reply: str,
                           conversation_history: List[dict]) -> bool:
        """
        Check if reply meets end-call conditions in priority order.
        
        This method checks end-call conditions in the following priority order:
        1. Literal "end_call_tool" text (case-insensitive) - highest priority
        2. Exact Final_Message_Prompt phrase (case-insensitive, whitespace-normalized)
        3. Universal closing phrases (list of 9 phrases)
        4. LLM evaluation of End_Call_Condition (lowest priority)
        
        Args:
            agent_name: Name of the agent
            reply: Bot's response text
            conversation_history: List of conversation messages
        
        Returns:
            True if any end-call condition is met, False otherwise
        """
        # Only check end-call conditions for terminal agents
        if not self._is_terminal_agent(agent_name):
            return False
        
        # Normalize reply for comparison
        normalized_reply = self._normalize_whitespace(reply.lower())
        
        # Priority 1: Check for literal "end_call_tool" text (case-insensitive)
        if "end_call_tool" in reply.lower():
            logger.info(f"End-call detected: literal 'end_call_tool' text")
            self._end_reason = "end_call_tool"
            return True
        
        # Priority 2: Check for exact Final_Message_Prompt phrase
        final_message_prompt = self._get_final_message_prompt(agent_name)
        if final_message_prompt:
            normalized_prompt = self._normalize_whitespace(final_message_prompt.lower())
            if normalized_prompt in normalized_reply:
                logger.info(f"End-call detected: Final_Message_Prompt match")
                self._end_reason = "Final_Message_Prompt"
                return True
        
        # Priority 3: Check for universal closing phrases
        universal_closing_phrases = [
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
        
        for phrase in universal_closing_phrases:
            normalized_phrase = self._normalize_whitespace(phrase.lower())
            if normalized_phrase in normalized_reply:
                logger.info(f"End-call detected: universal closing phrase '{phrase}'")
                self._end_reason = "universal_closing_phrase"
                return True
        
        # Priority 4: LLM evaluation of End_Call_Condition (lowest priority)
        end_call_condition = self._get_end_call_condition(agent_name)
        if end_call_condition:
            if self._llm_end_call_check(agent_name, reply, conversation_history):
                logger.info(f"End-call detected: End_Call_Condition met")
                self._end_reason = "End_Call_Condition_met"
                return True
        
        return False
    
    def _generate_response(self, agent_name: str, 
                           conversation_history: List[dict]) -> str:
        """
        Generate agent response using OllamaClient.
        
        This method builds the system prompt for the agent, includes the last 30
        conversation messages as context, and calls the OllamaClient to generate
        a response. If the Ollama client fails, it returns a fallback message.
        
        Args:
            agent_name: Name of the agent generating the response
            conversation_history: List of conversation messages
        
        Returns:
            Generated response text, or fallback message if Ollama fails
        """
        # Build system prompt for the agent
        system_prompt = self._build_system_prompt(agent_name)
        
        scope_boundary = """
SCOPE BOUNDARY (mandatory):
This is a credit card collections call for Mumbai Bank. Only discuss credit card dues, payments, outstanding balance, and directly related topics.
If the customer says anything unrelated (sports, jokes, personal chat, flirting, random questions), respond with one sentence redirecting back to the credit card matter, then continue your flow.
Never break character. Be natural and conversational within your role — use judgment, do not robotically repeat exact phrases.

OUTPUT FORMAT (critical):
Respond with ONLY the exact words you will speak to the customer right now.
Do NOT include script notes, (if/else) branches, parenthetical instructions, conditional logic, brackets, or any internal guidance.
Output only the spoken dialogue — nothing else.
"""
        enhanced_system_prompt = system_prompt + scope_boundary
        
        # Prepare messages for LLM
        # Start with enhanced system prompt
        messages = [{"role": "system", "content": enhanced_system_prompt}]
        
        # Include last 30 conversation messages as context
        recent_history = conversation_history[-30:] if len(conversation_history) > 30 else conversation_history
        
        # Format conversation history with role="user" for user messages and role="assistant" for bot messages
        for msg in recent_history:
            if msg["role"] == "user":
                messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "bot":
                messages.append({"role": "assistant", "content": msg["content"]})
        
        # Call OllamaClient to generate response
        if self.ollama_client is None:
            # Return fallback message if no client available
            return "Sorry, I encountered a technical issue. Please try again."
        
        try:
            # Use max_tokens=250, temperature=0.3 for more deterministic script adherence
            response = self.ollama_client.generate(
                messages=messages,
                temperature=0.3,  # Lower temperature for stricter adherence
                max_tokens=250
            )
            return response
        except Exception as e:
            # Catch all Ollama errors and return fallback message
            logger.error(f"Error generating response: {e}")
            return "Sorry, I encountered a technical issue. Please try again."
    
    def get_opening_message(self) -> Tuple[str, str]:
        """
        Generate the bot's first message using initial_agent.
        
        Returns:
            Tuple of (message_text, agent_name)
        """
        # Get initial agent from supervisor config
        initial_agent = self.bot_config["supervisor_config"]["initial_agent"]
        
        # Set current agent to initial agent
        self.current_agent = initial_agent
        
        # Add initial agent to routing history
        self._route_history.append(initial_agent)
        
        # Generate opening message with empty conversation history
        message = self._generate_response(initial_agent, [])
        
        return (message, initial_agent)
    
    def _route_and_generate(self, conversation_history: List[dict]) -> Tuple[str, str]:
        """
        Single LLM call that both routes to the next agent and generates its reply.

        Returns (reply_text, agent_name).  Falls back to separate calls if parsing
        fails so behaviour is unchanged on error.
        """
        sup = self.bot_config["supervisor_config"]
        supervisor_prompt = sup.get("system_prompt", "")

        agent_menu = "\n".join(
            f'  "{name}": {cfg.get("description", "(no description)")[:200]}'
            for name, cfg in self.bot_config["agents"].items()
        )
        available = self._available_agents(self.current_agent)
        available_hint = (
            f"The current agent '{self.current_agent}' can typically hand off to: "
            f"{', '.join(available)}."
            if available else
            f"The current agent '{self.current_agent}' is a terminal agent."
        )
        next_desc = self._agent(self.current_agent).get("next_agent_description", "").strip()
        next_hint = f"\nCurrent agent routing note: {next_desc}" if next_desc else ""

        conv_lines = []
        for msg in conversation_history[-10:]:
            role = "Bot" if msg["role"] == "bot" else "User"
            agent_info = f" ({msg.get('agent', 'unknown')})" if msg["role"] == "bot" else ""
            conv_lines.append(f"{role}{agent_info}: {msg['content']}")
        conv_text = "\n".join(conv_lines) if conv_lines else "(no conversation yet)"

        # Build agent system prompt for the most likely next agent (current by default)
        agent_system = self._build_system_prompt(self.current_agent)

        scope_boundary = """
SCOPE BOUNDARY (mandatory):
This is a credit card collections call for Mumbai Bank. Only discuss credit card dues, payments, outstanding balance, and directly related topics.
If the customer says anything unrelated, redirect back in one sentence.
Never break character.

OUTPUT FORMAT (critical — follow exactly):
Line 1: AGENT: <agent_name>
Remaining lines: the spoken reply only — no script notes, brackets, or internal guidance.
If you are a terminal agent and the call-ending condition is fully met, the very last line must be exactly: end_call_tool
"""

        combined_prompt = f"""{supervisor_prompt}

--- ALL AGENTS ---
{agent_menu}

--- CURRENT STATE ---
Current agent: {self.current_agent}
{available_hint}{next_hint}

--- RECENT CONVERSATION ---
{conv_text}

--- AGENT INSTRUCTIONS ---
{agent_system}

{scope_boundary}
First, decide which agent should speak next (must be one of: {", ".join(self._all_agent_names())}).
Then write that agent's spoken reply."""

        try:
            messages = [{"role": "system", "content": combined_prompt}]
            recent = conversation_history[-30:]
            for msg in recent:
                if msg["role"] == "user":
                    messages.append({"role": "user", "content": msg["content"]})
                elif msg["role"] == "bot":
                    messages.append({"role": "assistant", "content": msg["content"]})

            raw = self.ollama_client.generate(messages=messages, temperature=0.3, max_tokens=300)

            lines = raw.strip().splitlines()
            agent_name = self.current_agent
            reply_lines = []
            for i, line in enumerate(lines):
                if line.startswith("AGENT:"):
                    candidate = line[len("AGENT:"):].strip()
                    if candidate in self._all_agent_names():
                        agent_name = candidate
                    reply_lines = lines[i + 1:]
                    break
            else:
                reply_lines = lines

            reply = "\n".join(reply_lines).strip() or raw.strip()

            # If routing changed agents, the combined call used the old agent's system
            # prompt, so the reply may be wrong (e.g. hallucinated card number).
            # Re-generate using the correct agent's instructions.
            if agent_name != self.current_agent:
                reply = self._generate_response(agent_name, conversation_history)

            return reply, agent_name
        except Exception as e:
            logger.error(f"_route_and_generate failed, falling back: {e}")
            # Fallback: separate calls
            next_agent = self._route(conversation_history)
            reply = self._generate_response(next_agent, conversation_history)
            return reply, next_agent

    def respond(self, user_msg: str, conversation_history: List[dict]) -> Tuple[str, str]:
        """
        Process user message and generate bot response.

        Args:
            user_msg: User's message text
            conversation_history: List of {"role": "user"|"bot", "content": str} dicts

        Returns:
            Tuple of (bot_reply, agent_name)

        Raises:
            RuntimeError: If call already ended
        """
        if self._call_ended:
            raise RuntimeError("Call already ended. Cannot process further messages.")

        self._turn_count += 1

        # Step 1: Detect routing loops and force routing if needed
        forced_agent = self._detect_loop()

        if forced_agent:
            self.current_agent = forced_agent
            self._route_history.append(forced_agent)
            reply = self._generate_response(self.current_agent, conversation_history)
        else:
            # Combined routing + generation in one LLM call
            reply, next_agent = self._route_and_generate(conversation_history)
            self.current_agent = next_agent
            self._route_history.append(next_agent)

        # Step 2: Check for end-call conditions (phrase checks are free; LLM check only if needed)
        if self._reply_signals_end(self.current_agent, reply, conversation_history):
            self._call_ended = True
            self._ending_agent = self.current_agent
            reply = self._clean_reply(reply)

        return (reply, self.current_agent)
    
    def is_call_ended(self) -> bool:
        """Check if conversation has ended."""
        return self._call_ended
    
    @property
    def ending_agent(self) -> Optional[str]:
        """
        Get name of agent that ended the call.
        
        Returns:
            Agent name if call has ended, None otherwise
        """
        return self._ending_agent if self._call_ended else None
    
    @property
    def end_reason(self) -> Optional[str]:
        """
        Get the reason why the call ended.
        
        Returns:
            End reason string if call has ended, None otherwise.
            Possible values: "end_call_tool", "Final_Message_Prompt", 
            "universal_closing_phrase", "End_Call_Condition_met"
        """
        return self._end_reason if self._call_ended else None
    
    @property
    def routing_conflicts(self) -> list:
        """Get list of routing conflict events."""
        return self._routing_conflicts

    @property
    def loop_detections(self) -> List[dict]:
        """
        Get list of loop detection events.
        
        Returns:
            List of dicts with keys: loop_type, target_agent
        """
        return self._loop_detections
