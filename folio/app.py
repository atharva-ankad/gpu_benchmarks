"""Streamlit shell for a browser-local component. Run via python -m folio."""

import base64
import logging
import os
from pathlib import Path

import streamlit as st

from folio.core import MAX_BYTES, Library, Problem, render, thumbnail
from folio.samples import HERE, samples

st.set_page_config(
    page_title="Folio · Semantic search",
    page_icon=str(HERE / "icon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html("""<style>
header[data-testid=stHeader], [data-testid=stToolbar], [data-testid=stStatusWidget] {display:none!important}
.stMainBlockContainer {max-width:none!important;padding:0!important}
.stApp {background:#f7f9fb}
.stMainBlockContainer [data-testid=stVerticalBlock] {gap:0}
</style>""")
logging.getLogger("pymupdf").setLevel(logging.ERROR)
state = st.session_state


@st.cache_resource(show_spinner=False)
def engine():
    return Library(os.environ.get("FOLIO_HOME", HERE.parent / "private" / "folio"))


def dataurl(raw):
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


@st.cache_data(show_spinner=False)
def examples():
    return [
        dict(name=name, picture=dataurl(thumbnail(next(render(data, Path(name).suffix)), 480)))
        for name, data in samples().items()
    ]


def imports(req):
    if req["action"] == "samples":
        yield from sorted(samples().items(), key=lambda x: not x[0].endswith(".pdf"))
        return
    files = req["files"]
    if len(files) > 20 or sum(len(f["content"]) for f in files) > 4 * MAX_BYTES // 3 + 60:
        raise Problem("Add up to 20 files and 24 MiB per batch.")
    for f in files:
        yield f["name"], base64.b64decode(f["content"], validate=True)


def progress(n):
    if n % 10 == 0:
        st.toast(f"Indexing page {n}…")


def handle():
    req = state.panel.request
    state.event = req["ticket"]
    state.errors = []
    state.notice = ""
    state.preview = None
    state.view = {
        k: req[k]
        for k in ["screen", "method", "compare", "scope", "text", "page", "filter", "limit"]
    }
    lib = engine()
    action = req["action"]
    try:
        if action in ("add", "samples"):
            added = []
            for name, data in imports(req):
                try:
                    added.append(lib.add(name, data, progress))
                    state.results = None
                except Problem as err:
                    state.errors.append(f"{name} · {err}")
            if added:
                state.view.update(page=0, filter="")
                pages = sum(i["pages"] for i in added)
                elapsed = sum(i["elapsed"] for i in added)
                state.notice = f"Indexed {len(added)} file{'s' if len(added) != 1 else ''} · {pages} searchable item{'s' if pages != 1 else ''} · {elapsed / 1000:.2f} s"
        elif action == "search":
            state.results = None
            methods = dict(
                document=req["method"],
                image=req["method"] if req["method"] in ("int8", "fp16", "binary") else "int8",
            )
            if req["scope"] != "all":
                methods = {req["scope"]: methods[req["scope"]]}
            state.results = lib.query(req["text"], methods, req["compare"], req["limit"])
        elif action == "preview":
            item = next(r for r in lib.entries() if r["id"] == req["id"])
            page = int(req["number"])
            if not 1 <= page <= item["pages"]:
                raise Problem("Unknown page.")
            state.preview = dict(
                id=item["id"],
                page=page,
                picture=dataurl((lib.root / item["id"] / f"{page}.jpg").read_bytes()),
            )
        elif action == "release":
            with lib.lock:
                lib.release()
            state.notice = "Encoder unloaded. The next search will reload it."
    except Problem as err:
        state.errors.append(str(err))
    except Exception:
        logging.exception("Unable to finish the local operation")
        state.errors.append(
            "Operation failed. Check file integrity, available memory and the cached models. See the local terminal for details."
        )


def payload():
    lib = engine()
    entries = lib.entries()
    view = state.get(
        "view",
        dict(
            screen="search",
            method="int8",
            compare=False,
            scope="all",
            text="",
            page=0,
            filter="",
            limit=6,
        ),
    )
    results = state.get("results")
    pics = {}
    if results:
        for row in results["tracks"].values():
            for variant in row["variants"].values():
                for hit in variant["hits"]:
                    pics[hit["id"], hit["page"]] = None
    filtered = [r for r in entries if view["filter"].lower() in r["name"].lower()]
    page = max(0, min(int(view["page"]), (len(filtered) - 1) // 12))
    view["page"] = page
    for entry in entries[:4] + filtered[page * 12 : page * 12 + 12]:
        pics[entry["id"], 1] = None
    return dict(
        event=state.get("event", "initial"),
        notice=state.get("notice", ""),
        errors=state.get("errors", []),
        view=view,
        results=results,
        preview=state.get("preview"),
        files=entries,
        pictures={
            f"{i}-{n}": dataurl((lib.root / i / f"{n}-small.jpg").read_bytes()) for i, n in pics
        },
        samples=examples() if not entries else [],
        device=lib.device_name,
        ready=lib.ready,
        root=str(lib.root.resolve()),
        memory=lib.measure(),
    )


panel = st.components.v2.component(
    "folio_workspace",
    html='<div id="workspace"></div>',
    js=(HERE / "workspace.js").read_text(),
    css=(HERE / "workspace.css").read_text(),
)
try:
    panel(key="panel", data=payload(), on_request_change=handle)
except (Problem, OSError, ValueError, KeyError):
    logging.exception("Cannot open library")
    st.error(
        "Library unavailable. Check permissions and the integrity of your local library. No data was removed."
    )
