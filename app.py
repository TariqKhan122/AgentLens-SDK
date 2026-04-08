from flask import Flask, render_template, request, jsonify, session
from config import APP_SECRET_KEY
from ollama_client import is_running, list_models, best_model
from pipeline import run_pipeline, test_model

app = Flask(__name__)
app.secret_key = APP_SECRET_KEY


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    ok = is_running()
    models = list_models() if ok else []
    model  = best_model() if ok else None
    return jsonify({
        "ollama":      ok,
        "model_count": len(models),
        "best_model":  model,
    })


@app.route("/api/models")
def models():
    return jsonify({"models": [m["name"] for m in list_models()]})


@app.route("/api/search", methods=["POST"])
def search():
    data  = request.get_json()
    query = data.get("query", "").strip()
    model = data.get("model") or None

    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400
    if not is_running():
        return jsonify({"error": "Ollama is not running. Start it and try again."}), 503

    try:
        result = run_pipeline(query, model_override=model)

        history = session.get("history", [])
        if query not in history:
            history.insert(0, query)
        session["history"] = history[:10]

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/test-model", methods=["POST"])
def test():
    data = request.get_json()
    name   = data.get("model_name", "")
    prompt = data.get("prompt", "")
    if not name or not prompt:
        return jsonify({"error": "model_name and prompt required."}), 400
    return jsonify({"response": test_model(name, prompt)})


@app.route("/api/history")
def history():
    return jsonify({"history": session.get("history", [])})


if __name__ == "__main__":
    print("=" * 54)
    print("  AgentLens SDK — Three-Agent Ollama Pipeline")
    print("  URL : http://localhost:5000")
    print("=" * 54)
    app.run(debug=True, port=5000)
