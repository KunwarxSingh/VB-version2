"""
Chat interface for JSON-configured multi-agent conversational bots.
Simulates a phone-call-style interaction: bot leads, user responds.
"""

import argparse
import json
import os
import sys
import signal
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from bot_engine import BotEngine
from ollama_client import OllamaClient

_shutdown_requested = False
_start_time = None


def load_bot_config(file_path: str) -> dict:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    if path.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {file_path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"Config file is not readable: {file_path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def signal_handler(sig, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print("\n\nInterrupt received. Saving transcript...", file=sys.stderr)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collections Bot Chat — simulates a bank collections call"
    )
    parser.add_argument("--model", default="gemini-2.0-flash",
                        help="LLM model name (default: gemini-2.0-flash)")
    parser.add_argument("--provider", default="gemini", choices=["gemini"],
                        help="LLM provider (default: gemini)")
    parser.add_argument("--bot-config", default="bot.json",
                        help="Path to bot configuration JSON (default: bot.json)")

    # Customer-specific variables
    parser.add_argument("--customer-name", default="Rajesh Kumar",
                        help="Customer full name")
    parser.add_argument("--card-no", default="4291",
                        help="Last 4 digits of card number")
    parser.add_argument("--last-stmt-bal", default="15,420",
                        help="Last statement balance (e.g. 15,420)")
    parser.add_argument("--min-amt-due", default="2,150",
                        help="Minimum amount due (e.g. 2,150)")
    parser.add_argument("--total-outs", default="15,420",
                        help="Total outstanding amount")
    parser.add_argument("--product", default="Axis Bank Credit Card",
                        help="Credit card product type")
    parser.add_argument("--boe-flag", default="0",
                        help="Balance on EMI flag: 1=eligible, 0=not eligible")
    parser.add_argument("--prev-summary", default="",
                        help="Summary of previous interaction (optional)")
    parser.add_argument("--attempt-no", default="1",
                        help="Connected call attempt number")
    return parser.parse_args()


def save_transcript(messages: List[Dict], bot_engine: BotEngine) -> None:
    """Save a plain conversation transcript."""
    Path("transcripts").mkdir(exist_ok=True)
    filename = f"transcripts/transcript_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    lines = [
        "Conversation Transcript",
        f"Start: {_start_time.strftime('%Y-%m-%dT%H:%M:%S') if _start_time else 'unknown'}",
        f"End:   {datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}",
        "",
    ]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        agent = msg.get("agent", "")
        if role == "bot":
            lines.append(f"[{agent}]: {content}")
        else:
            lines.append(f"[you]: {content}")
        lines.append("")

    if bot_engine.ending_agent:
        lines.append(f"Call ended by: {bot_engine.ending_agent}")
        lines.append(f"End reason: {bot_engine.end_reason}")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nTranscript saved: {filename}")


def main():
    global _start_time, _shutdown_requested

    signal.signal(signal.SIGINT, signal_handler)
    _start_time = datetime.now()

    args = parse_arguments()

    # Load bot config
    try:
        bot_config = load_bot_config(args.bot_config)
    except (FileNotFoundError, IsADirectoryError, PermissionError, json.JSONDecodeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # ── Interactive variable setup ────────────────────────────────
    print()
    print("=" * 60)
    print("  CUSTOMER SETUP  (press Enter to use default value)")
    print("=" * 60)

    def ask(label, default):
        val = input(f"  {label} [{default}]: ").strip()
        return val if val else default

    customer_name  = ask("Customer name",             args.customer_name)
    card_no        = ask("Card last 4 digits",        args.card_no)
    last_stmt_bal  = ask("Last statement balance (₹)", args.last_stmt_bal)
    min_amt_due    = ask("Minimum amount due (₹)",     args.min_amt_due)
    total_outs     = ask("Total outstanding (₹)",      args.total_outs)
    product        = ask("Card product type",          args.product)
    boe_flag       = ask("EMI eligible? (1=yes 0=no)", args.boe_flag)
    prev_summary   = ask("Previous call summary",      args.prev_summary or "First contact attempt.")
    attempt_no     = ask("Call attempt number",        args.attempt_no)
    print()

    variables = {
        "customer_name_hi": customer_name,
        "customer_name":    customer_name,
        "CARDNO":           card_no,
        "LASTSTMTBAL":      last_stmt_bal,
        "MIN_AMT_DUE":      min_amt_due,
        "TOTAL_OUTS":       total_outs,
        "PRODUCT":          product,
        "BOE_TYPE_FLAG":    boe_flag,
        "previous_interaction_summary": prev_summary,
        "total_connected_attempt":      attempt_no,
    }

    # Initialise LLM client
    llm = OllamaClient(model=args.model, provider=args.provider)

    # Initialise bot engine
    try:
        engine = BotEngine(bot_config=bot_config, variables=variables, ollama_client=llm)
    except ValueError as e:
        print(f"Error initialising bot: {e}", file=sys.stderr)
        sys.exit(1)

    conversation: List[Dict] = []
    previous_agent = None

    print()
    print("=" * 60)
    print("  Axis Bank Collections — Chat Simulation")
    print("  (type your reply and press Enter)")
    print("  (Ctrl+C to end and save transcript)")
    print("=" * 60)
    print()

    # ── Bot speaks first ──────────────────────────────────────────
    try:
        opening, agent = engine.get_opening_message()
    except Exception as e:
        print(f"Error generating opening message: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Bot: {opening}")
    print()
    conversation.append({"role": "bot", "content": opening, "agent": agent})
    previous_agent = agent

    # ── Conversation loop ─────────────────────────────────────────
    try:
        while not engine.is_call_ended() and not _shutdown_requested:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                break

            if not user_input:
                continue
            if len(user_input) > 1000:
                user_input = user_input[:1000]

            conversation.append({"role": "user", "content": user_input})

            try:
                reply, agent = engine.respond(user_input, conversation)
            except RuntimeError:
                break
            except Exception as e:
                print(f"(error: {e})")
                print()
                continue

            # Show agent transition quietly (one line, not spammy)
            if previous_agent and agent != previous_agent:
                print(f"  ── {previous_agent} → {agent} ──")

            print(f"Bot: {reply}")
            print()
            conversation.append({"role": "bot", "content": reply, "agent": agent})
            previous_agent = agent

            if engine.is_call_ended():
                print("[ Call ended ]")
                break

    finally:
        save_transcript(conversation, engine)


if __name__ == "__main__":
    main()
