"""
Disposition analysis engine — runs all 4 disposition checks against a call transcript.
Each disposition gets one LLM call that returns "Yes | detail1 | detail2" or "No".
"""
import json
import os
import logging

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'disposition_config.json')


def _load_config():
    with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def _format_transcript(conversation: list) -> str:
    lines = []
    for msg in conversation:
        role = msg.get('role', '')
        content = msg.get('content', '')
        agent = msg.get('agent', '')
        label = f"Agent ({agent})" if role == 'bot' and agent else ("Agent" if role == 'bot' else "Customer")
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def _parse_response(raw: str, fields: list) -> dict:
    """Parse 'Yes | val1 | val2' or 'No' into a structured dict."""
    raw = raw.strip()
    if raw.lower().startswith('yes'):
        parts = [p.strip() for p in raw.split('|')]
        result = {"occurred": True}
        for i, field in enumerate(fields):
            val = parts[i + 1] if i + 1 < len(parts) else "N/A"
            result[field["key"]] = val if val and val.upper() != "N/A" else None
        return result
    return {"occurred": False}


def analyze_disposition(conversation: list, llm_client) -> dict:
    """
    Run all 4 disposition checks on a conversation.

    Returns:
        dict keyed by disposition id, each value has 'occurred' (bool) + field values
    """
    config = _load_config()
    transcript_text = _format_transcript(conversation)
    init_prompt = config.get('initialising_prompt', '')

    results = {}
    any_success = False
    for disp in config['dispositions']:
        full_prompt = (
            f"{init_prompt}\n\n"
            f"--- TRANSCRIPT ---\n{transcript_text}\n--- END TRANSCRIPT ---\n\n"
            f"{disp['prompt']}"
        )
        try:
            raw = llm_client.generate(
                [{"role": "user", "content": full_prompt}],
                temperature=0.1,
                max_tokens=80
            )
            results[disp['id']] = _parse_response(raw.strip(), disp['fields'])
            any_success = True
        except Exception as e:
            logger.error(f"Disposition '{disp['name']}' failed: {e}")
            results[disp['id']] = {"occurred": False, "_error": True}

    if not any_success:
        raise Exception("All disposition API calls failed — quota exhausted or API unavailable")

    return results


def analyze_from_transcript_file(transcript_path: str, llm_client) -> dict:
    with open(transcript_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return analyze_disposition(data.get('conversation', []), llm_client)
