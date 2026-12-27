import os
import httpx
from flask import Flask, jsonify, request
from google.genai import errors
from llm import ConfigurationError, MODEL, ask, is_configured
from memory import MAX_TURNS, clear_conversation, get_context, get_stats, save_turn

app = Flask(__name__, static_folder="static", static_url_path="/static")

MAX_MESSAGE_LENGTH = 4000
MAX_CID_LENGTH = 128


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        configured=is_configured(),
        model=MODEL,
        max_turns=MAX_TURNS,
    )


@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    cid = data.get("conversation_id")
    raw_message = data.get("message")

    if not isinstance(cid, str) or not cid.strip() or len(cid.strip()) > MAX_CID_LENGTH:
        return jsonify(error="Missing or invalid conversation_id."), 400
    cid = cid.strip()

    if not isinstance(raw_message, str):
        return jsonify(error="Send a message of 1-4000 characters."), 400
    text = raw_message.strip()
    if not text or len(text) > MAX_MESSAGE_LENGTH:
        return jsonify(error="Send a message of 1-4000 characters."), 400

    try:
        reply = ask(get_context(cid, text))
    except ConfigurationError as e:
        return jsonify(error=str(e)), 500
    except (httpx.TimeoutException, TimeoutError):
        return jsonify(error="The model took too long to respond. Please retry."), 504
    except httpx.RequestError as e:
        app.logger.error("Network error calling Gemini: %s", e)
        return jsonify(error="Network error reaching the AI service. Please check your connection and retry."), 502
    except errors.APIError as e:
        app.logger.error("Gemini API error (%s): %s", e.code, e)
        if e.code == 429:
            return jsonify(error="Rate limit reached. Please wait a moment and retry."), 429
        if e.code in (401, 403):
            return jsonify(error="API key was rejected. Check GEMINI_API_KEY in your .env file."), 502
        if e.code == 404:
            return jsonify(error=f"Configured model '{MODEL}' was not found. Check GEMINI_MODEL in your .env file."), 502
        if e.code == 503:
            return jsonify(error="The AI service is temporarily overloaded. Please retry shortly."), 503
        if e.code == 504:
            return jsonify(error="The model took too long to respond. Please retry."), 504
        return jsonify(error="The AI service returned an error. Please retry."), 502
    except ValueError as e:
        app.logger.warning("Invalid model response: %s", e)
        return jsonify(error="The AI did not return a usable reply. Try rephrasing your message."), 502
    except Exception:
        app.logger.exception("Chat failed")
        return jsonify(error="Something went wrong. Please retry."), 500

    save_turn(cid, text, reply)  # only successful turns are saved
    return jsonify(reply=reply, context=get_stats(cid))


@app.delete("/chat/<cid>")
def reset_chat(cid):
    cid = cid.strip()
    if not cid or len(cid) > MAX_CID_LENGTH:
        return jsonify(error="Invalid conversation_id."), 400
    clear_conversation(cid)
    return jsonify(cleared=True, context=get_stats(cid))


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug)
