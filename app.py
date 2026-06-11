"""
Flask application entry point.
Run with:  python app.py
"""
from __future__ import annotations

import logging
import threading
from functools import wraps

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

import rag
from config import get_api_key, get_proxy, is_index_built, save_api_key, save_proxy
from ai_client import AIClient

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "movieqa-rag-secret-key-change-in-prod"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Startup: try to load existing index
# ---------------------------------------------------------------------------
_startup_api_key = get_api_key()
if _startup_api_key:
    rag.init_client(_startup_api_key, proxy=get_proxy())
    if is_index_built():
        logger.info("Loading existing vector index from disk…")
        rag.load_index()
    else:
        logger.info("API key found but no index yet. Visit /setup to build index.")


# ---------------------------------------------------------------------------
# Auth / middleware helpers
# ---------------------------------------------------------------------------

def _api_key_required(f):
    """Redirect to /setup if API key is not configured."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not get_api_key():
            return redirect(url_for("setup"))
        return f(*args, **kwargs)
    return decorated


def _api_key_required_json(f):
    """Return 401 JSON error if API key is not configured."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not get_api_key():
            return jsonify({"error": "API key not configured. Please visit /setup."}), 401
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
@_api_key_required
def index():
    return render_template("index.html")


@app.route("/setup", methods=["GET", "POST"])
def setup():
    error = None
    success = None

    if request.method == "POST":
        key = (request.form.get("api_key") or "").strip()
        proxy = (request.form.get("proxy") or "").strip()
        if not key:
            error = "API Key 不能为空。"
        else:
            logger.info("Validating OpenAI API key…")
            if not AIClient.validate_key(key, proxy=proxy or None):
                error = "API Key 无效，请检查后重试。确认格式以 sk- 开头。"
            else:
                save_api_key(key)
                save_proxy(proxy)
                rag.init_client(key, proxy=proxy or None)
                success = "API Key 已保存。"
                # Trigger index build in background if not already built
                status = rag.get_build_status()
                if status["status"] not in ("ready", "building"):
                    thread = threading.Thread(target=rag.build_index, daemon=True)
                    thread.start()
                    success += " 正在后台构建向量索引，请稍候…"

    return render_template(
        "setup.html",
        error=error,
        success=success,
        has_key=bool(get_api_key()),
        current_proxy=get_proxy() or "",
        index_status=rag.get_build_status(),
    )


@app.route("/chat")
@_api_key_required
def chat():
    return render_template("chat.html")


@app.route("/quiz")
@_api_key_required
def quiz():
    return render_template("quiz.html")


# ---------------------------------------------------------------------------
# API: Index management
# ---------------------------------------------------------------------------

@app.route("/api/index/status")
def api_index_status():
    status = rag.get_build_status()
    status["is_built"] = is_index_built()
    return jsonify(status)


@app.route("/api/index/rebuild", methods=["POST"])
@_api_key_required_json
def api_index_rebuild():
    status = rag.get_build_status()
    if status["status"] == "building":
        return jsonify({"message": "索引正在构建中，请稍候。", "status": status}), 409
    thread = threading.Thread(target=rag.build_index, daemon=True)
    thread.start()
    return jsonify({"message": "索引重建已启动。"}), 202


# ---------------------------------------------------------------------------
# API: Free Q&A
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
@_api_key_required_json
def api_chat():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "请输入问题。"}), 400

    build_status = rag.get_build_status()
    if build_status["status"] != "ready":
        return jsonify(
            {"error": "向量索引尚未就绪。请先在设置页面构建索引。", "status": build_status["status"]}
        ), 503

    try:
        context_docs = rag.retrieve(query, top_k=5)
        answer = rag.answer_question(query, context_docs)
        # Return sources (only lightweight fields)
        sources = [
            {
                "movie_name": d.get("movie_name", ""),
                "type": d.get("type", ""),
                "text": d.get("text", ""),
                "score": round(d.get("score", 0), 4),
            }
            for d in context_docs
        ]
        return jsonify({"answer": answer, "sources": sources})
    except Exception as exc:
        logger.exception("Chat API error: %s", exc)
        return jsonify({"error": f"回答生成失败：{exc}"}), 500


# ---------------------------------------------------------------------------
# API: Quiz
# ---------------------------------------------------------------------------

@app.route("/api/quiz/question")
@_api_key_required_json
def api_quiz_question():
    build_status = rag.get_build_status()
    if build_status["status"] != "ready":
        return jsonify(
            {"error": "向量索引尚未就绪。请先在设置页面构建索引。"}
        ), 503

    item = rag.get_random_question()
    if item is None:
        return jsonify({"error": "无法获取题目，请稍后再试。"}), 503

    return jsonify(
        {
            "qid": item["qid"],
            "movie_name": item["movie_name"],
            "question": item["question"],
            "answers": item["answers"],
            # Do NOT expose correct_index to the frontend before user answers
        }
    )


@app.route("/api/quiz/answer", methods=["POST"])
@_api_key_required_json
def api_quiz_answer():
    data = request.get_json(silent=True) or {}
    qid = (data.get("qid") or "").strip()
    user_index = data.get("user_index")  # may be None if user asks AI directly

    if not qid:
        return jsonify({"error": "缺少 qid 参数。"}), 400

    build_status = rag.get_build_status()
    if build_status["status"] != "ready":
        return jsonify({"error": "向量索引尚未就绪。"}), 503

    item = rag.get_question_by_qid(qid)
    if item is None:
        return jsonify({"error": "题目未找到。"}), 404

    try:
        ai_result = rag.answer_quiz(
            movie_name=item["movie_name"],
            question=item["question"],
            choices=item["answers"],
        )
        sources = [
            {
                "movie_name": d.get("movie_name", ""),
                "type": d.get("type", ""),
                "text": d.get("text", ""),
                "score": round(d.get("score", 0), 4),
            }
            for d in ai_result.get("context", [])
        ]
        return jsonify(
            {
                "correct_index": item["correct_index"],
                "correct_answer": item["answers"][item["correct_index"]],
                "ai_chosen_index": ai_result["chosen_index"],
                "ai_explanation": ai_result["explanation"],
                "user_index": user_index,
                "sources": sources,
            }
        )
    except Exception as exc:
        logger.exception("Quiz answer API error: %s", exc)
        return jsonify({"error": f"AI 回答失败：{exc}"}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # NOTE: On Windows, running on port 80 may require admin privileges.
    app.run(host="0.0.0.0", port=80, debug=False)
