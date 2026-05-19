"""docsapp entry point. Wires up routes; vulns live in the modules it calls."""

from flask import Flask, request, session

from auth import can_edit_doc, current_user
from db import get_doc_by_id, get_user_by_name
from views_files import serve_user_file

app = Flask(__name__)


@app.route("/login")
def login():
    name = request.args["name"]
    user = get_user_by_name(name)  # → db.get_user_by_name (V1)
    session["user"] = user
    return "ok"


@app.route("/docs/<int:doc_id>/edit")
def edit_doc(doc_id: int):
    user = current_user(session)
    doc = get_doc_by_id(doc_id)
    if not can_edit_doc(user, doc):  # → auth.can_edit_doc (V2)
        return ("forbidden", 403)
    return "edit page"


@app.route("/files/<path:filename>")
def files(filename: str):
    return serve_user_file(filename)  # → views_files.serve_user_file (V5)
