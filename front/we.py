import json
import os
import re
import sqlite3
import sys
import uuid
from datetime import datetime

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
QUERY_DIR = os.path.join(FRONT_DIR, "static", "query")
GALLERY_DIR = os.path.join(FRONT_DIR, "static", "gallery")
MODEL_GALLERY_DIR = os.path.join(os.path.dirname(BASE_DIR), "market1501", "gallery")
DATA_DIR = os.path.join(FRONT_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "search_records.db")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEMO_MODE = os.environ.get("CROSSLENS_DEMO_MODE", "0") == "1"

os.makedirs(QUERY_DIR, exist_ok=True)
os.makedirs(GALLERY_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS search_records (
                id TEXT PRIMARY KEY,
                query_image TEXT NOT NULL,
                created_at TEXT NOT NULL,
                camera_filter TEXT,
                top_k INTEGER NOT NULL,
                status TEXT NOT NULL,
                candidates TEXT NOT NULL,
                model_status TEXT NOT NULL
            )
            """
        )


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def extract_filename(path):
    match = re.findall(r"[^/\\]+$", path)
    return match[0] if match else os.path.basename(path)


def parse_camera(filename):
    match = re.search(r"_c(\d+)", filename, re.IGNORECASE)
    return "c{}".format(match.group(1)) if match else "unknown"


def get_rank_label(rank):
    if rank <= 3:
        return "高排序"
    if rank <= 8:
        return "中排序"
    return "低排序"


def fallback_gallery(query_filename, camera_filter=None, top_k=12):
    """Return an explicitly labelled demo result, never a silent model result."""
    candidates = []
    source_dir = MODEL_GALLERY_DIR if os.path.isdir(MODEL_GALLERY_DIR) else GALLERY_DIR
    files = sorted(os.listdir(source_dir))
    # If the query follows Market1501 naming, use the same identity in demo
    # mode. This keeps a model-less portfolio demo coherent without claiming
    # that the vision model produced the ranking.
    pid_match = re.search(r"(?:^|_)(-?\d+)_c\d", query_filename)
    if pid_match:
        pid = pid_match.group(1).zfill(4)
        same_pid = [name for name in files if name.startswith(pid + "_c")]
        files = same_pid + [name for name in files if name not in same_pid]

    for filename in files:
        if not allowed_file(filename):
            continue
        if filename.startswith("-1_"):
            continue
        camera = parse_camera(filename)
        if camera_filter and camera_filter != "all" and camera != camera_filter:
            continue
        candidates.append(filename)
        if len(candidates) >= top_k:
            break
    return candidates


def run_search(upload_path, query_filename, camera_filter, top_k):
    try:
        sys.path.insert(0, BASE_DIR)
        from train_alignedreid import search_image_with_scores

        ranked = search_image_with_scores(upload_path)
        model_status = "ok"
        model_error = None
    except Exception as exc:
        app.logger.warning("Vision model unavailable: %s", exc)
        model_error = str(exc)
        if not DEMO_MODE:
            return [], "unavailable", model_error
        filenames = fallback_gallery(query_filename, camera_filter, top_k)
        ranked = [{"path": name, "distance": None, "camera_id": None} for name in filenames]
        model_status = "demo"

    candidates = []
    for rank, item in enumerate(ranked, start=1):
        filename = extract_filename(item["path"])
        camera = parse_camera(filename)
        if camera_filter and camera_filter != "all" and camera != camera_filter:
            continue
        candidates.append(
            {
                "rank": len(candidates) + 1,
                "filename": filename,
                "camera": camera,
                "rank_label": get_rank_label(len(candidates) + 1),
                "distance": item.get("distance"),
                "review_status": "pending",
                "review_note": "",
            }
        )
        if len(candidates) >= top_k:
            break

    return candidates, model_status, model_error


def build_agent_summary(record, candidates):
    if record.get("model_status") == "unavailable":
        return "视觉模型当前不可用，系统没有生成伪造候选。请检查数据集、模型文件或开启明确标注的演示模式。"
    if not candidates:
        return "未找到候选图片。建议检查目标图片清晰度，并扩大摄像头范围。"

    high_count = sum(1 for item in candidates if item["rank_label"] == "高排序")
    return (
        "检索助手已整理 {} 条候选，其中前 3 条占 {} 条高排序候选。"
        "模型结果仅用于缩小排查范围，身份结论仍需人工复核。"
    ).format(len(candidates), high_count)


init_db()


@app.route("/gallery-image/<path:filename>")
def gallery_image(filename):
    safe_filename = os.path.basename(filename)
    if os.path.isfile(os.path.join(MODEL_GALLERY_DIR, safe_filename)):
        return send_from_directory(MODEL_GALLERY_DIR, safe_filename)
    return send_from_directory(GALLERY_DIR, safe_filename)


@app.route("/", methods=["GET"])
def index():
    return render_template("up.html", active="search")


@app.route("/search", methods=["POST"])
def search():
    file = request.files.get("file")
    if not file or not allowed_file(file.filename):
        return render_template(
            "up.html",
            active="search",
            error="请上传 PNG、JPG、JPEG 或 BMP 格式的图片。",
        )

    camera_filter = request.form.get("camera", "all")
    try:
        top_k = min(max(int(request.form.get("top_k", 12)), 3), 24)
    except ValueError:
        top_k = 12

    query_filename = "{}_{}".format(uuid.uuid4().hex[:10], secure_filename(file.filename))
    upload_path = os.path.join(QUERY_DIR, query_filename)
    file.save(upload_path)

    candidates, model_status, model_error = run_search(
        upload_path, query_filename, camera_filter, top_k
    )
    record_id = uuid.uuid4().hex[:12]
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    record = {
        "id": record_id,
        "query_image": query_filename,
        "created_at": created_at,
        "camera_filter": camera_filter,
        "top_k": top_k,
        "status": "pending_review" if model_status != "unavailable" else "model_unavailable",
        "candidates": candidates,
        "model_status": model_status,
        "model_error": model_error,
    }

    with get_db() as conn:
        conn.execute(
            "INSERT INTO search_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record_id,
                query_filename,
                created_at,
                camera_filter,
                top_k,
                record["status"],
                json.dumps(candidates, ensure_ascii=False),
                model_status,
            ),
        )

    record["summary"] = build_agent_summary(record, candidates)
    return render_template("up.html", active="search", record=record)


@app.route("/history")
def history():
    status = request.args.get("status", "all")
    with get_db() as conn:
        if status == "all":
            rows = conn.execute(
                "SELECT * FROM search_records ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM search_records WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()

    records = []
    for row in rows:
        records.append(
            {
                "id": row["id"],
                "query_image": row["query_image"],
                "created_at": row["created_at"],
                "camera_filter": row["camera_filter"],
                "top_k": row["top_k"],
                "status": row["status"],
                "model_status": row["model_status"],
                "candidate_count": len(json.loads(row["candidates"])),
            }
        )
    return render_template("up.html", active="history", records=records, status=status)


@app.route("/history/<record_id>")
def record_detail(record_id):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM search_records WHERE id = ?", (record_id,)
        ).fetchone()
    if row is None:
        return redirect(url_for("history"))

    record = {
        "id": row["id"],
        "query_image": row["query_image"],
        "created_at": row["created_at"],
        "camera_filter": row["camera_filter"],
        "top_k": row["top_k"],
        "status": row["status"],
        "model_status": row["model_status"],
        "candidates": json.loads(row["candidates"]),
    }
    record["summary"] = build_agent_summary(record, record["candidates"])
    return render_template("up.html", active="history", record=record, detail=True)


@app.route("/candidate-review/<record_id>", methods=["POST"])
def candidate_review(record_id):
    status = request.form.get("status")
    filename = os.path.basename(request.form.get("filename", ""))
    note = request.form.get("note", "").strip()[:300]
    if status not in {"confirmed", "excluded", "needs_review"}:
        return jsonify({"error": "invalid status"}), 400

    with get_db() as conn:
        row = conn.execute(
            "SELECT candidates FROM search_records WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            return jsonify({"error": "record not found"}), 404
        candidates = json.loads(row["candidates"])
        updated = False
        for candidate in candidates:
            if candidate.get("filename") == filename:
                candidate["review_status"] = status
                candidate["review_note"] = note
                updated = True
                break
        if not updated:
            return jsonify({"error": "candidate not found"}), 404
        conn.execute(
            "UPDATE search_records SET candidates = ?, status = ? WHERE id = ?",
            (json.dumps(candidates, ensure_ascii=False), "needs_review", record_id),
        )
    return redirect(url_for("record_detail", record_id=record_id))


@app.route("/delete/<record_id>", methods=["POST"])
def delete_record(record_id):
    with get_db() as conn:
        row = conn.execute(
            "SELECT query_image FROM search_records WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            return redirect(url_for("history"))
        conn.execute("DELETE FROM search_records WHERE id = ?", (record_id,))

    query_path = os.path.join(QUERY_DIR, os.path.basename(row["query_image"]))
    if os.path.isfile(query_path):
        os.remove(query_path)
    return redirect(url_for("history"))


@app.route("/review/<record_id>", methods=["POST"])
def review(record_id):
    status = request.form.get("status")
    if status not in {"confirmed_review", "excluded", "needs_review"}:
        return jsonify({"error": "invalid status"}), 400

    with get_db() as conn:
        conn.execute(
            "UPDATE search_records SET status = ? WHERE id = ?", (status, record_id)
        )
    return redirect(url_for("record_detail", record_id=record_id))


@app.route("/api/assistant", methods=["POST"])
def assistant():
    message = request.json.get("message", "") if request.is_json else ""
    normalized = message.lower()
    if "筛选" in normalized or "camera" in normalized or "摄像头" in normalized:
        reply = "可在检索表单中设置摄像头和候选数量；Agent 只负责生成筛选摘要，不会直接修改图库或确认身份。"
    elif "隐私" in normalized or "数据" in normalized:
        reply = "图片仅用于本次检索、候选复核和审计记录；演示环境不应保存真实敏感身份数据。"
    else:
        reply = "我是受约束的检索助手，可帮助整理候选、筛选条件和人工复核事项，不参与身份判定。"
    return jsonify({"reply": reply})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8086, debug=True)
