"""
Flask API server for the PDF RAG Agent
Routes: /upload, /ask, /summarize, /stats, /reset
"""

import os, io, traceback
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from agent.rag_agent import PDFRagAgent

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

# Single agent instance (one document at a time)
agent = PDFRagAgent()

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    filename = secure_filename(f.filename)
    pdf_bytes = f.read()

    try:
        info = agent.ingest(pdf_bytes, filename)
        return jsonify({
            "success" : True,
            "filename": filename,
            "pages"   : info["pages"],
            "chunks"  : info["chunks"],
            "chars"   : info["chars"],
            "message" : f"✓ Document indexed: {info['pages']} pages → {info['chunks']} chunks",
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    if not agent.is_loaded:
        return jsonify({"error": "No document loaded. Upload a PDF first."}), 400

    try:
        result = agent.ask(question)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/summarize", methods=["POST"])
def summarize():
    if not agent.is_loaded:
        return jsonify({"error": "No document loaded. Upload a PDF first."}), 400
    try:
        summary = agent.summarize()
        return jsonify({"answer": summary, "sources": [], "chunks_used": 0})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def stats():
    return jsonify(agent.stats)


@app.route("/api/reset", methods=["POST"])
def reset():
    agent._reset_store()
    return jsonify({"success": True, "message": "Document cleared."})


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"\n🚀  PDF RAG Agent running at http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
