"""Optional end-to-end UI check. Start Folio with a new empty test library first."""

import argparse
import json
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(page, port, record):
    page.set_default_timeout(90000)
    errors = []
    remote = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def offline(route):
        url = urlsplit(route.request.url)
        if url.hostname == "127.0.0.1" and url.port == port:
            return route.continue_()
        remote.append(url.hostname)
        return route.abort()

    page.route("**/*", offline)
    page.goto(f"http://127.0.0.1:{port}")
    find = page.locator

    def click(selector):
        find(selector).first.click()

    def wait(selector):
        find(selector).first.wait_for()

    wait("#q")
    if not find("[data-do=samples]").count():
        raise RuntimeError("This test needs an empty library. Choose a new --library directory.")
    assert find("#method").input_value() == "int8"
    record["device"] = find(".device").inner_text()
    click("[data-do=samples]")
    wait(".note")
    record["initial"] = find(".note").inner_text()
    assert "Indexed 4 files" in record["initial"]
    find("#q").fill("When is the rocket launch scheduled?")
    find("#compare").check()
    click("button.search")
    wait(".dual")
    assert find(".dual").count() == 2
    assert "Page 2" in find(".dual .card").first.inner_text()
    click(".dual .card")
    wait("dialog[open] .preview")
    click("[data-do=backpage]")
    wait("[data-do=forwardpage]")
    click("[data-do=close]")
    click("nav [data-do=stats]")
    record["comparison"] = find(".panel").nth(1).inner_text()
    click("nav [data-do=library]")
    click("header [data-do=add]")
    find(".drop input").set_input_files(
        [
            ROOT / "tests/fixtures/astronaut.png",
            ROOT / "phase5_results/tables.pdf",
            ROOT / "phase5_results/figures/memory.png",
        ]
    )
    click("#submit")
    wait(".note.error")
    record["increment"] = find(".note").inner_text()
    assert "Already indexed" in record["increment"] and "Indexed 2 files" in record["increment"]
    page.reload()
    wait("#q")
    assert "6 files" in find(".section").inner_text()
    find("#method").select_option("merge-4")
    find("#q").fill("Flickr30k search quality and candidate storage")
    click("button.search")
    wait(".result")
    record["new_hit"] = find(".result .card").first.inner_text()
    assert "tables.pdf" in record["new_hit"] and "Page 5" in record["new_hit"]
    page.set_viewport_size(dict(width=390, height=840))
    assert find("#workspace").evaluate("(el)=>el.scrollWidth<=el.clientWidth")
    record.update(errors=errors, external_requests=remote)
    assert not errors and not remote


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8518, type=int)
    args = parser.parse_args()
    path = ROOT / "results/phase6" / str(time.time_ns())
    path.mkdir(parents=True)
    print(path, flush=True)
    report = {"status": "failed"}
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=shutil.which("google-chrome"),
                headless=True,
                args=["--disable-gpu", "--disable-dev-shm-usage"],
            )
            try:
                page = browser.new_page(viewport=dict(width=1360, height=900))
                check(page, args.port, report)
            finally:
                browser.close()
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        (path / "browser.json").write_text(json.dumps(report, indent=2))
        print(report["status"])
