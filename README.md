# VoiceBot — Multi-Agent Conversational AI

A Python platform for building and running JSON-configured multi-agent voicebots. Supports phone calls via Twilio, speech-to-text via Deepgram, text-to-speech via Sarvam, and local LLM inference via Ollama.

---

## Features

- **Multi-agent routing** — define agents in JSON; the supervisor automatically routes between them based on conversation context
- **Phone call support** — inbound/outbound calls via Twilio with real-time STT/TTS
- **Web UI** — Flask interface for testing bots in a browser without a phone
- **Local LLM** — runs on Ollama (llama3.2, mistral, qwen, etc.) with no cloud dependency
- **Multiple AI providers** — Anthropic, Groq, SiliconFlow, Gemini via `.env` keys
- **Conversation recordings** — calls and transcripts saved locally
- **Disposition engine** — post-call analysis from transcripts

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| Ollama | latest |

Install and start Ollama:

```bash
# Install from https://ollama.ai, then:
ollama serve
ollama pull llama3.2
```

---

## Setup

```bash
git clone https://github.com/KunwarxSingh/VB-version2.git
cd VB-version2

pip install -r requirements.txt

cp .env.example .env
# Fill in your API keys in .env
```

---

## Configuration

Copy `.env.example` to `.env` and fill in:

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic Claude API key |
| `GROQ_API_KEY` | Groq API key |
| `GEMINI_API_KEY` | Google Gemini API key |
| `SARVAM_API_KEY` | Sarvam TTS key |
| `DEEPGRAM_API_KEY` | Deepgram STT key |
| `TWILIO_ACCOUNT_SID` | Twilio account SID |
| `TWILIO_AUTH_TOKEN` | Twilio auth token |
| `TWILIO_PHONE_NUMBER` | Your Twilio phone number |
| `BASE_URL` | Public URL for Twilio webhooks (e.g. ngrok) |
| `WEBHOOK_URL` | Endpoint to receive call outcomes |

---

## Running

### Web UI (browser testing)

```bash
python web_app.py
# Open http://localhost:8082
```

Or use the convenience script:

```bash
./start_web.sh
```

### CLI (terminal testing)

```bash
python chat_app.py --model llama3.2
python chat_app.py --model llama3.2 --bot-config my_bot.json
python chat_app.py --model llama3.2 --customer "John Doe" --advisor "Jane Smith"
```

---

## Bot Configuration (`bot.json`)

Bots are defined in JSON. The supervisor routes between agents automatically.

```json
{
  "name": "My Bot",
  "supervisor_config": {
    "initial_agent": "greeting_agent",
    "system_prompt": "Route to the appropriate agent based on conversation context."
  },
  "global_instructions": {
    "agent_persona": "You are a helpful assistant.",
    "llm_prompting_rules": [],
    "response_guidelines": []
  },
  "agents": {
    "greeting_agent": {
      "name": "Greeting Agent",
      "description": "Handles initial greetings",
      "system_prompt": "Greet the user warmly.",
      "available_agents": ["closing_agent"],
      "next_agent_description": "Route to closing_agent when user is ready to end."
    },
    "closing_agent": {
      "name": "Closing Agent",
      "description": "Ends the conversation",
      "system_prompt": "Say goodbye politely.",
      "available_agents": [],
      "metadata": {
        "tools": [{
          "tool_id": "end_call",
          "Final_Message_Prompt": "Thank you, goodbye!",
          "End_Call_Condition": "When user says goodbye"
        }]
      }
    }
  }
}
```

See `bot.json` for a full production example.

---

## Project Structure

```
├── web_app.py            # Flask web interface + Twilio webhooks
├── chat_app.py           # CLI chat interface
├── bot_engine.py         # Multi-agent routing and conversation logic
├── ollama_client.py      # Ollama API client
├── disposition_engine.py # Post-call transcript analysis
├── bot.json              # Example bot configuration
├── .env.example          # Environment variable template
└── requirements.txt      # Python dependencies
```

---

## Tests

```bash
pytest
pytest -v
pytest -k property   # property-based tests only
```

---

## License

MIT
