#!/usr/bin/env python3
"""
Web-based Chat Interface for JSON Chat Bot Extractor

This provides a Flask web interface for testing bot configurations.
"""

from flask import Flask, render_template, request, jsonify, session, Response, stream_with_context
from twilio.rest import Client as TwilioClient
from twilio.twiml.voice_response import VoiceResponse, Gather
from datetime import datetime
import json
import re
import subprocess
import tempfile
import os
import secrets
import base64
import logging
import threading
import requests as http_client
from dotenv import load_dotenv
from bot_engine import BotEngine
from ollama_client import OllamaClient
from disposition_engine import analyze_from_transcript_file

load_dotenv()
logger = logging.getLogger(__name__)

SARVAM_API_KEY      = os.environ.get("SARVAM_API_KEY", "")
DEEPGRAM_API_KEY    = os.environ.get("DEEPGRAM_API_KEY", "")
RECORDINGS_DIR      = os.environ.get("RECORDINGS_DIR", "recordings")
TWILIO_ACCOUNT_SID  = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN   = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.environ.get("TWILIO_PHONE_NUMBER", "")
WEBHOOK_URL         = os.environ.get("WEBHOOK_URL", "")

def _detect_base_url() -> str:
    """Return current ngrok HTTPS URL if ngrok is running, else fall back to .env value."""
    try:
        resp = http_client.get("http://127.0.0.1:4040/api/tunnels", timeout=2)
        for tunnel in resp.json().get("tunnels", []):
            url = tunnel.get("public_url", "")
            if url.startswith("https://"):
                print(f"[Twilio] Auto-detected BASE_URL: {url}")
                return url
    except Exception:
        pass
    fallback = os.environ.get("BASE_URL", "http://localhost:8082")
    print(f"[Twilio] Using BASE_URL from .env: {fallback}")
    return fallback

BASE_URL = _detect_base_url()
os.makedirs(RECORDINGS_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# Store active bot sessions
bot_sessions = {}


def _save_session_to_disk(session_id: str) -> None:
    """Persist transcript (JSON + text) for a completed/active session."""
    session_data = bot_sessions.get(session_id)
    if not session_data:
        return
    session_dir = session_data.get('session_dir')
    if not session_dir:
        return

    bot_engine = session_data['bot_engine']
    transcript_data = {
        'version': 'v3',
        'session_id': session_id,
        'start_time': session_data['start_time'].isoformat(),
        'end_time': datetime.now().isoformat(),
        'model': session_data['model'],
        'customer_name': session_data['customer_name'],
        'advisor_name': session_data['advisor_name'],
        'conversation': session_data['conversation_history'],
        'routing_history': bot_engine._route_history if hasattr(bot_engine, '_route_history') else [],
        'routing_conflicts': getattr(bot_engine, 'routing_conflicts', []),
        'call_ended': bot_engine.is_call_ended(),
        'ending_agent': bot_engine.ending_agent,
    }

    json_path = os.path.join(session_dir, 'transcript.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(transcript_data, f, ensure_ascii=False, indent=2)

    txt_path = os.path.join(session_dir, 'transcript.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Conversation Transcript\n")
        f.write(f"Session: {session_id}\n")
        f.write(f"Customer: {session_data['customer_name']}\n")
        f.write(f"Advisor: {session_data['advisor_name']}\n")
        f.write(f"Start: {session_data['start_time'].isoformat()}\n")
        f.write(f"End:   {transcript_data['end_time']}\n")
        f.write("-" * 60 + "\n\n")
        for msg in session_data['conversation_history']:
            if msg['role'] == 'bot':
                label = f"[{msg.get('agent', 'bot')}]"
            else:
                label = "[customer]"
            f.write(f"{label}: {msg['content']}\n\n")
        if bot_engine.is_call_ended():
            f.write(f"Call ended by: {bot_engine.ending_agent}\n")

    logger.info(f"Session {session_id} saved to {session_dir}")


def _disposition_file_is_valid(disposition_path: str) -> bool:
    """Return True only if the file has the new format with no API errors."""
    try:
        with open(disposition_path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        # Old format has a top-level "type" key
        if 'type' in d:
            return False
        # New format must have at least one disposition key without _error
        for val in d.values():
            if isinstance(val, dict) and not val.get('_error'):
                return True
        return False
    except Exception:
        return False


def _send_webhook(transcript: dict, disposition: dict) -> bool:
    """POST call outcome to WEBHOOK_URL if configured. Returns True on success."""
    if not WEBHOOK_URL:
        return False
    try:
        payload = {
            "session_id":    transcript.get("session_id"),
            "customer_name": transcript.get("customer_name"),
            "advisor_name":  transcript.get("advisor_name"),
            "start_time":    transcript.get("start_time"),
            "end_time":      transcript.get("end_time"),
            "call_ended":    transcript.get("call_ended"),
            "outcome": {
                "promise_to_pay": {
                    "occurred": disposition.get("promise_to_pay", {}).get("occurred", False),
                    "date":     disposition.get("promise_to_pay", {}).get("date"),
                    "amount":   disposition.get("promise_to_pay", {}).get("amount"),
                },
                "already_paid": {
                    "occurred": disposition.get("already_paid", {}).get("occurred", False),
                    "mode":     disposition.get("already_paid", {}).get("mode"),
                    "date":     disposition.get("already_paid", {}).get("date"),
                },
                "callback_request": {
                    "occurred": disposition.get("callback_request", {}).get("occurred", False),
                    "time":     disposition.get("callback_request", {}).get("time"),
                },
                "dispute_transfer": {
                    "occurred": disposition.get("dispute_transfer", {}).get("occurred", False),
                    "reason":   disposition.get("dispute_transfer", {}).get("reason"),
                },
            },
        }
        resp = http_client.post(WEBHOOK_URL, json=payload, timeout=10)
        if resp.status_code < 300:
            logger.info(f"Webhook sent → {WEBHOOK_URL} [{resp.status_code}]")
            return True
        logger.error(f"Webhook rejected by server: {resp.status_code}")
        return False
    except Exception as e:
        logger.error(f"Webhook delivery failed: {e}")
        return False


def _run_disposition(session_dir: str):
    """Background thread: run disposition analysis, save disposition.json, fire webhook."""
    transcript_path  = os.path.join(session_dir, 'transcript.json')
    disposition_path = os.path.join(session_dir, 'disposition.json')
    webhook_flag     = os.path.join(session_dir, '.webhook_sent')

    if not os.path.exists(transcript_path):
        return

    disposition_ready = os.path.exists(disposition_path) and _disposition_file_is_valid(disposition_path)
    webhook_sent      = os.path.exists(webhook_flag)

    # Nothing left to do
    if disposition_ready and webhook_sent:
        return

    # Run disposition analysis if not yet done
    if not disposition_ready:
        try:
            llm = OllamaClient(model='claude-haiku-4-5', provider='anthropic+groq')
            result = analyze_from_transcript_file(transcript_path, llm)
            with open(disposition_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"Disposition saved: {session_dir}")
        except Exception as e:
            logger.error(f"Disposition analysis failed for {session_dir}: {e}")
            return  # Leave disposition missing so it retries next time

    # Fire webhook if not yet sent (covers calls where WEBHOOK_URL was set after first run)
    if not webhook_sent:
        try:
            with open(disposition_path, 'r', encoding='utf-8') as f:
                result = json.load(f)
            with open(transcript_path, 'r', encoding='utf-8') as f:
                transcript = json.load(f)
            if _send_webhook(transcript, result):
                open(webhook_flag, 'w').close()  # Mark sent only on success
        except Exception as e:
            logger.error(f"Webhook delivery failed for {session_dir}: {e}")


@app.route('/api/dispositions', methods=['GET'])
def get_dispositions():
    """Return all completed calls with disposition info."""
    if not os.path.exists(RECORDINGS_DIR):
        return jsonify([])

    entries = []
    for name in sorted(os.listdir(RECORDINGS_DIR)):
        session_dir = os.path.join(RECORDINGS_DIR, name)
        if not os.path.isdir(session_dir):
            continue
        transcript_path = os.path.join(session_dir, 'transcript.json')
        if not os.path.exists(transcript_path):
            continue
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
                t = json.load(f)
        except Exception:
            continue

        # Compute duration
        duration_seconds = None
        try:
            start_dt = datetime.fromisoformat(t.get('start_time', ''))
            end_dt   = datetime.fromisoformat(t.get('end_time', ''))
            duration_seconds = int((end_dt - start_dt).total_seconds())
        except Exception:
            pass

        # Load or trigger disposition
        disposition_path = os.path.join(session_dir, 'disposition.json')
        disposition = None
        disp_status = 'pending'
        if os.path.exists(disposition_path) and _disposition_file_is_valid(disposition_path):
            try:
                with open(disposition_path, 'r', encoding='utf-8') as f:
                    disposition = json.load(f)
                disp_status = 'done'
            except Exception:
                pass
        # Run disposition / fire webhook for any call with a transcript —
        # regardless of formal ending. Also retries webhook for old calls
        # where WEBHOOK_URL wasn't set at analysis time.
        webhook_flag = os.path.join(session_dir, '.webhook_sent')
        if disp_status != 'done' or not os.path.exists(webhook_flag):
            threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()
            if disp_status != 'done':
                disp_status = 'analyzing'

        entries.append({
            'session_dir': name,
            'session_id': t.get('session_id', name),
            'start_time': t.get('start_time', ''),
            'duration_seconds': duration_seconds,
            'customer_name': t.get('customer_name', ''),
            'advisor_name': t.get('advisor_name', ''),
            'call_ended': t.get('call_ended', False),
            'disposition': disposition,
            'disp_status': disp_status,
        })

    for i, e in enumerate(entries):
        e['call_id'] = i + 1

    # Include disposition schema so frontend knows all names/fields
    try:
        import json as _json
        cfg_path = os.path.join(os.path.dirname(__file__), 'disposition_config.json')
        with open(cfg_path) as f:
            disp_schema = _json.load(f)['dispositions']
    except Exception:
        disp_schema = []

    return jsonify({"calls": entries, "schema": disp_schema})


@app.route('/')
def index():
    return render_template('voice.html')


@app.route('/api/start', methods=['POST'])
def start_conversation():
    """Start a new conversation."""
    data = request.json
    
    # Get configuration
    model = data.get('model', 'claude-haiku-4-5')
    customer_name = data.get('customer_name', 'Rajesh Kumar')
    advisor_name = data.get('advisor_name', 'Amit Sharma')
    
    # Load bot configuration - support both JSON object and file path
    bot_config = None
    if 'bot_config_json' in data and data['bot_config_json']:
        # User provided bot config as JSON object
        try:
            if isinstance(data['bot_config_json'], str):
                bot_config = json.loads(data['bot_config_json'])
            else:
                bot_config = data['bot_config_json']
        except Exception as e:
            return jsonify({'error': f'Invalid bot config JSON: {str(e)}'}), 400
    else:
        # Fall back to loading from file
        bot_config_path = data.get('bot_config_path', 'bot.json')
        try:
            with open(bot_config_path, 'r') as f:
                bot_config = json.load(f)
        except Exception as e:
            return jsonify({'error': f'Failed to load bot config from file: {str(e)}'}), 400
    
    # Create session ID
    session_id = secrets.token_hex(8)
    
    # Initialize LLM client and bot engine
    try:
        llm_client = OllamaClient(model=model, provider='anthropic+groq')
        variables = {
            'customer_name': customer_name,
            'advisor_name': advisor_name
        }
        extra_vars = data.get('variables', {})
        if isinstance(extra_vars, dict):
            variables.update(extra_vars)
        bot_engine = BotEngine(
            bot_config=bot_config,
            variables=variables,
            ollama_client=llm_client
        )
        
        # Get opening message
        opening_message, agent_name = bot_engine.get_opening_message()
        
        # Create a per-session directory for recordings and transcripts
        ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        session_dir = os.path.join(RECORDINGS_DIR, f"{session_id}_{ts}")
        os.makedirs(session_dir, exist_ok=True)

        # Store session
        bot_sessions[session_id] = {
            'bot_engine': bot_engine,
            'conversation_history': [
                {
                    'role': 'bot',
                    'content': opening_message,
                    'agent': agent_name,
                    'timestamp': datetime.now().isoformat()
                }
            ],
            'start_time': datetime.now(),
            'model': model,
            'customer_name': customer_name,
            'advisor_name': advisor_name,
            'session_dir': session_dir,
            'audio_turn': 0,
        }
        
        return jsonify({
            'session_id': session_id,
            'message': opening_message,
            'agent': agent_name,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to initialize bot: {str(e)}'}), 500


@app.route('/api/send', methods=['POST'])
def send_message():
    """Send a user message and get bot response."""
    data = request.json
    session_id = data.get('session_id')
    user_message = data.get('message', '').strip()
    
    if not session_id or session_id not in bot_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400
    
    session_data = bot_sessions[session_id]
    bot_engine = session_data['bot_engine']
    conversation_history = session_data['conversation_history']
    
    # Add user message to history
    conversation_history.append({
        'role': 'user',
        'content': user_message,
        'timestamp': datetime.now().isoformat()
    })
    
    # Check if call already ended
    if bot_engine.is_call_ended():
        return jsonify({
            'error': 'Call has already ended',
            'call_ended': True
        }), 400
    
    # Get previous agent for transition detection
    previous_agent = conversation_history[-2].get('agent') if len(conversation_history) > 1 else None
    
    # Get bot response
    try:
        bot_reply, agent_name = bot_engine.respond(user_message, conversation_history)
        
        # Add bot response to history
        conversation_history.append({
            'role': 'bot',
            'content': bot_reply,
            'agent': agent_name,
            'timestamp': datetime.now().isoformat()
        })
        
        # Check for routing transition
        routing_transition = None
        if previous_agent and agent_name != previous_agent:
            routing_transition = {
                'from': previous_agent,
                'to': agent_name
            }
        
        # Get routing conflicts
        conflicts = getattr(bot_engine, 'routing_conflicts', [])
        new_conflicts = conflicts[-1:] if conflicts else []
        
        # Get loop detections
        loops = bot_engine.loop_detections if hasattr(bot_engine, 'loop_detections') else []
        new_loops = loops[-1:] if loops else []
        
        # Check if call ended
        call_ended = bot_engine.is_call_ended()
        ending_agent = bot_engine.ending_agent if call_ended else None

        # Always persist transcript so abandoned calls are also captured
        try:
            _save_session_to_disk(session_id)
        except Exception as e:
            logger.error(f"Failed to save session {session_id}: {e}")

        # Run disposition + webhook immediately when call ends formally
        if call_ended:
            session_dir = bot_sessions.get(session_id, {}).get('session_dir')
            if session_dir:
                threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()

        response = {
            'message': bot_reply,
            'agent': agent_name,
            'timestamp': datetime.now().isoformat(),
            'routing_transition': routing_transition,
            'conflicts': new_conflicts,
            'loops': new_loops,
            'call_ended': call_ended,
            'ending_agent': ending_agent
        }

        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Bot error: {str(e)}'}), 500


@app.route('/api/push_webhooks', methods=['POST'])
def push_webhooks():
    """Fire webhooks for all past sessions that have a transcript but haven't been pushed yet."""
    if not os.path.exists(RECORDINGS_DIR):
        return jsonify({'queued': 0})
    queued = 0
    for name in os.listdir(RECORDINGS_DIR):
        session_dir = os.path.join(RECORDINGS_DIR, name)
        if not os.path.isdir(session_dir):
            continue
        transcript_path = os.path.join(session_dir, 'transcript.json')
        webhook_flag    = os.path.join(session_dir, '.webhook_sent')
        if os.path.exists(transcript_path) and not os.path.exists(webhook_flag):
            threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()
            queued += 1
    return jsonify({'queued': queued, 'message': f'Queued {queued} session(s) for webhook delivery'})


@app.route('/api/end', methods=['POST'])
def end_call():
    """Force-end a call (e.g. timeout) and persist transcript + dispositions."""
    data = request.json or {}
    session_id = data.get('session_id')
    if not session_id or session_id not in bot_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    try:
        _save_session_to_disk(session_id)
    except Exception as e:
        logger.error(f"Failed to save session {session_id} on forced end: {e}")
    session_dir = bot_sessions.get(session_id, {}).get('session_dir')
    if session_dir:
        threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()
    return jsonify({'ok': True})


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current conversation status."""
    session_id = request.args.get('session_id')
    
    if not session_id or session_id not in bot_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session_data = bot_sessions[session_id]
    bot_engine = session_data['bot_engine']
    
    return jsonify({
        'call_ended': bot_engine.is_call_ended(),
        'ending_agent': bot_engine.ending_agent,
        'message_count': len(session_data['conversation_history']),
        'conflicts_count': len(getattr(bot_engine, 'routing_conflicts', [])),
        'routing_history': bot_engine._route_history if hasattr(bot_engine, '_route_history') else []
    })


@app.route('/api/transcript', methods=['GET'])
def get_transcript():
    """Get conversation transcript."""
    session_id = request.args.get('session_id')
    
    if not session_id or session_id not in bot_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session_data = bot_sessions[session_id]
    bot_engine = session_data['bot_engine']
    
    transcript = {
        'start_time': session_data['start_time'].isoformat(),
        'model': session_data['model'],
        'customer_name': session_data['customer_name'],
        'advisor_name': session_data['advisor_name'],
        'conversation': session_data['conversation_history'],
        'routing_history': bot_engine._route_history if hasattr(bot_engine, '_route_history') else [],
        'routing_conflicts': getattr(bot_engine, 'routing_conflicts', []),
        'call_ended': bot_engine.is_call_ended(),
        'ending_agent': bot_engine.ending_agent
    }
    
    return jsonify(transcript)


@app.route('/voice')
def voice_interface():
    return render_template('voice.html')


@app.route('/api/tts', methods=['POST'])
def text_to_speech():
    data = request.json
    text = data.get('text', '').strip()
    language = data.get('language', 'hi-IN')

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    text = text[:500]  # Sarvam TTS character limit guard
    speaker = 'priya' if language == 'en-IN' else 'shubh'

    headers = {
        'api-subscription-key': SARVAM_API_KEY,
        'Content-Type': 'application/json'
    }
    payload = {
        'text': text,
        'target_language_code': language,
        'speaker': speaker,
        'model': 'bulbul:v3',
        'pace': 1.1,
        'speech_sample_rate': 22050,
        'output_audio_codec': 'mp3',
        'enable_preprocessing': True
    }

    def generate():
        try:
            with http_client.post(
                'https://api.sarvam.ai/text-to-speech/stream',
                headers=headers,
                json=payload,
                stream=True,
                timeout=30
            ) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=4096):
                    if chunk:
                        yield chunk
        except Exception as e:
            logger.error(f'TTS error: {e}')

    return Response(stream_with_context(generate()), mimetype='audio/mpeg')


@app.route('/api/stt', methods=['POST'])
def speech_to_text():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    audio_bytes = request.files['audio'].read()
    if not audio_bytes:
        return jsonify({'error': 'Empty audio data'}), 400

    # Persist raw audio to session directory
    stt_session_id = request.form.get('session_id', '')
    if stt_session_id and stt_session_id in bot_sessions:
        sess = bot_sessions[stt_session_id]
        sess['audio_turn'] += 1
        turn_n = sess['audio_turn']
        audio_path = os.path.join(sess['session_dir'], f'user_turn_{turn_n:03d}.webm')
        try:
            with open(audio_path, 'wb') as af:
                af.write(audio_bytes)
        except Exception as e:
            logger.warning(f'Could not save audio for session {stt_session_id}: {e}')

    # Deepgram pre-recorded STT — accepts WebM directly, no conversion needed
    try:
        resp = http_client.post(
            'https://api.deepgram.com/v1/listen?model=nova-3&language=hi&punctuate=true',
            headers={
                'Authorization': f'Token {DEEPGRAM_API_KEY}',
                'Content-Type': 'audio/webm',
            },
            data=audio_bytes,
            timeout=15
        )
        resp.raise_for_status()
        transcript = (
            resp.json()
            .get('results', {})
            .get('channels', [{}])[0]
            .get('alternatives', [{}])[0]
            .get('transcript', '')
        )
        logger.info(f'STT transcript: {transcript}')
        return jsonify({'transcript': transcript})
    except Exception as e:
        logger.error(f'STT error: {e}')
        return jsonify({'error': str(e)}), 500


def _clean_for_tts(text: str) -> str:
    """Strip internal tool-call blocks from bot reply before sending to Twilio TTS.

    The bot sometimes appends XML-wrapped JSON like:
      <tool_name>{ ... }</tool_name>  or  <>{ ... }</>
    These are invalid inside TwiML and must be removed.
    """
    # Remove named XML-like tool blocks: <anything>...</anything>
    text = re.sub(r'<[A-Za-z_][^>]*>.*?</[A-Za-z_][^>]*>', '', text, flags=re.DOTALL)
    # Remove anonymous blocks: <>...</>
    text = re.sub(r'<>.*?</>', '', text, flags=re.DOTALL)
    # Remove any bare JSON objects that weren't inside tags
    text = re.sub(r'\{[^{}]*\}', '', text, flags=re.DOTALL)
    # Collapse extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text or 'Theek hai.'


# ── Twilio outbound call routes ─────────────────────────────────────────────


def _build_bot_session(data: dict) -> tuple[str, str]:
    """Create a bot session from request data. Returns (session_id, error_msg)."""
    model         = data.get('model', 'claude-haiku-4-5')
    customer_name = data.get('customer_name', 'Rajesh Kumar')
    advisor_name  = data.get('advisor_name', 'Amit Sharma')

    bot_config = None
    if 'bot_config_json' in data and data['bot_config_json']:
        try:
            raw = data['bot_config_json']
            bot_config = json.loads(raw) if isinstance(raw, str) else raw
        except Exception as e:
            return '', f'Invalid bot config JSON: {e}'
    else:
        path = data.get('bot_config_path', 'bot.json')
        try:
            with open(path) as f:
                bot_config = json.load(f)
        except Exception as e:
            return '', f'Failed to load bot config: {e}'

    session_id = secrets.token_hex(8)
    try:
        llm_client = OllamaClient(model=model, provider='anthropic+groq')
        variables  = {'customer_name': customer_name, 'advisor_name': advisor_name}
        variables.update(data.get('variables') or {})
        bot_engine = BotEngine(bot_config=bot_config, variables=variables, ollama_client=llm_client)
        opening_message, agent_name = bot_engine.get_opening_message()

        ts          = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        session_dir = os.path.join(RECORDINGS_DIR, f"{session_id}_{ts}")
        os.makedirs(session_dir, exist_ok=True)

        bot_sessions[session_id] = {
            'bot_engine': bot_engine,
            'conversation_history': [{
                'role': 'bot', 'content': opening_message,
                'agent': agent_name, 'timestamp': datetime.now().isoformat()
            }],
            'start_time':     datetime.now(),
            'model':          model,
            'customer_name':  customer_name,
            'advisor_name':   advisor_name,
            'session_dir':    session_dir,
            'audio_turn':     0,
        }
        return session_id, ''
    except Exception as e:
        return '', f'Failed to initialize bot: {e}'


@app.route('/twilio/call', methods=['POST'])
def twilio_initiate_call():
    """Initiate an outbound Twilio call linked to a new bot session."""
    data         = request.json or {}
    phone_number = data.get('phone_number', '').strip()
    if not phone_number:
        return jsonify({'error': 'phone_number required'}), 400
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN or not TWILIO_PHONE_NUMBER:
        return jsonify({'error': 'Twilio credentials not configured in .env'}), 500

    session_id, err = _build_bot_session(data)
    if err:
        return jsonify({'error': err}), 400

    try:
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        call   = client.calls.create(
            to=phone_number,
            from_=TWILIO_PHONE_NUMBER,
            url=f'{BASE_URL}/twilio/voice?session_id={session_id}',
            status_callback=f'{BASE_URL}/twilio/status?session_id={session_id}',
            status_callback_event=['completed'],
            status_callback_method='POST',
        )
        bot_sessions[session_id]['twilio_call_sid'] = call.sid
        logger.info(f'Twilio call initiated: {call.sid} → {phone_number}')
        return jsonify({'session_id': session_id, 'call_sid': call.sid, 'status': call.status})
    except Exception as e:
        logger.error(f'Twilio call error: {e}')
        return jsonify({'error': str(e)}), 500


@app.route('/twilio/voice', methods=['POST', 'GET'])
def twilio_voice():
    """TwiML webhook: speaks opening message and starts listening."""
    session_id   = request.args.get('session_id', '')
    session_data = bot_sessions.get(session_id)
    response     = VoiceResponse()

    try:
        if not session_data:
            response.say('Sorry, session not found. Goodbye.')
            response.hangup()
            return str(response), 200, {'Content-Type': 'text/xml'}

        history = session_data['conversation_history']
        # On first call use the opening message; on re-prompts use the last bot message
        last_bot = next(
            (m['content'] for m in reversed(history) if m['role'] == 'bot'), None
        )
        prompt_text = last_bot if last_bot else (history[0]['content'] if history else 'Namaste.')

        gather = Gather(
            input='speech',
            action=f'{BASE_URL}/twilio/gather?session_id={session_id}',
            method='POST',
            language='hi-IN',
            timeout=10,
            speech_timeout='3',
        )
        gather.say(_clean_for_tts(prompt_text), voice='Polly.Aditi')
        response.append(gather)
        response.redirect(f'{BASE_URL}/twilio/voice?session_id={session_id}')
    except Exception as e:
        logger.error(f'twilio_voice error for {session_id}: {e}', exc_info=True)
        response = VoiceResponse()
        response.say('An error occurred. Please try again later.')
        response.hangup()

    return str(response), 200, {'Content-Type': 'text/xml'}


@app.route('/twilio/gather', methods=['POST'])
def twilio_gather():
    """TwiML webhook: receives caller speech, runs bot, returns next TwiML."""
    session_id   = request.args.get('session_id', '')
    session_data = bot_sessions.get(session_id)
    user_speech  = request.form.get('SpeechResult', '').strip()
    response     = VoiceResponse()

    try:
        if not session_data:
            response.say('Session expired. Goodbye.')
            response.hangup()
            return str(response), 200, {'Content-Type': 'text/xml'}

        if not user_speech:
            # No speech detected — re-speak the last bot message via /voice
            # (which now uses the last bot message, not the opening)
            response.redirect(f'{BASE_URL}/twilio/voice?session_id={session_id}')
            return str(response), 200, {'Content-Type': 'text/xml'}

        bot_engine = session_data['bot_engine']
        history    = session_data['conversation_history']

        history.append({'role': 'user', 'content': user_speech, 'timestamp': datetime.now().isoformat()})

        if bot_engine.is_call_ended():
            response.say('Thank you for calling. Goodbye.', voice='Polly.Aditi')
            response.hangup()
            return str(response), 200, {'Content-Type': 'text/xml'}

        # Keep only the last 12 messages to bound LLM context size on long calls.
        # Full history is still stored in session_data for transcripts.
        trimmed_history = history[:1] + history[-11:] if len(history) > 12 else history
        try:
            bot_reply, agent_name = bot_engine.respond(user_speech, trimmed_history)
            logger.info(f'[{session_id}] user={user_speech!r} | bot={bot_reply[:80]!r}')
        except Exception as e:
            logger.error(f'Bot respond error [{session_id}]: {e}', exc_info=True)
            err = str(e).lower()
            if 'rate_limit' in err or '429' in err:
                bot_reply = 'Ek second dijiye, main abhi free ho raha hoon.'
            elif 'timeout' in err:
                bot_reply = 'Ek second, main check kar raha hoon.'
            else:
                bot_reply = 'Kripaya ek baar aur bataiye.'
            agent_name = 'error'

        # Truncate reply to 500 chars to avoid TwiML / TTS issues
        bot_reply = bot_reply[:500]

        history.append({'role': 'bot', 'content': bot_reply, 'agent': agent_name, 'timestamp': datetime.now().isoformat()})

        call_ended = bot_engine.is_call_ended()
        if call_ended:
            try:
                _save_session_to_disk(session_id)
            except Exception as e:
                logger.error(f'Save failed [{session_id}]: {e}')
            session_dir = session_data.get('session_dir')
            if session_dir:
                threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()
            response.say(_clean_for_tts(bot_reply), voice='Polly.Aditi')
            response.hangup()
        else:
            gather = Gather(
                input='speech',
                action=f'{BASE_URL}/twilio/gather?session_id={session_id}',
                method='POST',
                language='hi-IN',
                timeout=5,
                speech_timeout='auto',
            )
            gather.say(_clean_for_tts(bot_reply), voice='Polly.Aditi')
            response.append(gather)
            response.redirect(f'{BASE_URL}/twilio/voice?session_id={session_id}')

    except Exception as e:
        logger.error(f'twilio_gather unhandled error [{session_id}]: {e}', exc_info=True)
        response = VoiceResponse()
        response.say('Kripaya dobara try karein.')
        gather = Gather(
            input='speech',
            action=f'{BASE_URL}/twilio/gather?session_id={session_id}',
            method='POST',
            language='hi-IN',
            timeout=10,
            speech_timeout='3',
        )
        response.append(gather)

    return str(response), 200, {'Content-Type': 'text/xml'}


@app.route('/twilio/status', methods=['POST'])
def twilio_status():
    """Twilio status callback — saves transcript and kicks off disposition when call completes."""
    session_id  = request.args.get('session_id', '')
    call_status = request.form.get('CallStatus', '')
    if session_id in bot_sessions and call_status == 'completed':
        try:
            _save_session_to_disk(session_id)
        except Exception as e:
            logger.error(f'Status-callback save failed for {session_id}: {e}')
        session_dir = bot_sessions.get(session_id, {}).get('session_dir')
        if session_dir:
            threading.Thread(target=_run_disposition, args=(session_dir,), daemon=True).start()
    return '', 204


if __name__ == '__main__':
    print("=" * 80)
    print("JSON CHAT BOT - WEB INTERFACE")
    print("=" * 80)
    print()
    print("Starting web server...")
    print()
    print("Open your browser and go to:")
    print("  http://localhost:8082")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 80)
    print()
    
    app.run(debug=True, host='0.0.0.0', port=8082)
