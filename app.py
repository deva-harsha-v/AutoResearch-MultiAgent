"""Flask server for AutoResearch Multi-Agent System."""

import json
import logging
import os
from pathlib import Path
import queue
import threading
from typing import Optional, Tuple

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS

from pipeline.orchestrator import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "ui"
MAX_QUERY_LENGTH = 500

app = Flask(__name__)

allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
origins = [o.strip() for o in allowed_origins.split(",") if o.strip()] if allowed_origins != "*" else "*"
CORS(app, resources={r"/*": {"origins": origins}})

if not os.environ.get("GEMINI_API_KEY"):
    logger.warning("GEMINI_API_KEY is not set; /run and /run/stream will return 503 until configured.")


def _validate_query(raw_query) -> Tuple[Optional[str], Optional[Tuple[dict, int]]]:
    if not isinstance(raw_query, str):
        return None, ({"error": "Query must be a non-empty string."}, 400)
    query = raw_query.strip()
    if not query:
        return None, ({"error": "Query cannot be empty."}, 400)
    if len(query) > MAX_QUERY_LENGTH:
        return None, ({"error": f"Query must be at most {MAX_QUERY_LENGTH} characters."}, 400)
    return query, None


@app.route("/")
def home():
    return send_from_directory(UI_DIR, "dashboard.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/run", methods=["POST"])
def run():
    if not os.environ.get("GEMINI_API_KEY"):
        return jsonify({"error": "Server is missing GEMINI_API_KEY configuration."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "query" not in data:
        return jsonify({"error": "Query not provided."}), 400

    query, err = _validate_query(data.get("query"))
    if err:
        body, status = err
        return jsonify(body), status

    try:
        result = run_pipeline(query)
        return jsonify({"result": result})
    except Exception:
        logger.exception("Pipeline execution failed for /run")
        return jsonify({"error": "Internal server error while running research pipeline."}), 500


@app.route("/run/stream", methods=["GET"])
def run_stream():
    if not os.environ.get("GEMINI_API_KEY"):
        return jsonify({"error": "Server is missing GEMINI_API_KEY configuration."}), 503

    query, err = _validate_query(request.args.get("query"))
    if err:
        body, status = err
        return jsonify(body), status

    event_queue: "queue.Queue[Optional[dict]]" = queue.Queue()

    def worker():
        try:
            result = run_pipeline(query, on_event=event_queue.put)
            event_queue.put({"type": "result", "result": result})
        except Exception:
            logger.exception("Pipeline execution failed for /run/stream")
            event_queue.put({"type": "error", "error": "Internal server error while running research pipeline."})
        finally:
            event_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def generate():
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
    )
