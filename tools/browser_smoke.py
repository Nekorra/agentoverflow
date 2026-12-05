"""Optional real-Chrome smoke test; see --help. Uses disposable local cases."""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MODES = ("BM25", "Dense", "Hybrid (RRF)")
QUERIES = (
    "ValueError: operands could not be broadcast together",
    "My install succeeded in the shell but the notebook can't see that library.",
    "HTTP 429 Too Many Requests",
)
LOCAL_SAMPLE = ("Orchid build path", "OrchidBuildConfig", "The old path points at another project.",
                "Use the project root as the working directory.", "Python", "Local build", "Configuration")


def spare_port():
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        return bound.getsockname()[1]


def start_server(url, port, local, log_path):
    with log_path.open("ab") as log:
        server = subprocess.Popen(
            [str(sys.executable), "-m", "streamlit", "run", str(ROOT / "app.py"),
             "--server.port", str(port), "--server.address", "127.0.0.1"],
            cwd=ROOT, env={**os.environ, "AGENTOVERFLOW_LOCAL_PATH": str(local)},
            stdout=log, stderr=subprocess.STDOUT,
        )
    deadline = time.monotonic() + 25
    try:
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urlopen(f"{url}/_stcore/health", timeout=1) as response:
                    if response.read() == b"ok":
                        return server
            except (URLError, TimeoutError):
                pass
            time.sleep(0.2)
        raise RuntimeError(f"Server did not become healthy; see {log_path}")
    except BaseException:
        stop_server(server)
        raise


def stop_server(server):
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=10)


def choose_mode(page, label):
    page.get_by_role("combobox").click()
    page.get_by_role("option", name=label, exact=True).click()


def submit_query(page, query):
    page.get_by_role("textbox", name="Error or problem description").fill(query)
    page.get_by_role("button", name="Search", exact=True).click()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Fresh directory for screenshots and logs")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    port = spare_port()
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="agentoverflow-") as scratch, sync_playwright() as tools:
        local = Path(scratch) / "cases.jsonl"
        log = output / "streamlit.log"
        server = start_server(url, port, local, log)
        try:
            browser = tools.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page.set_default_timeout(25_000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            expect(page.get_by_role("heading", name="AgentOverflow")).to_be_visible()
            submit_query(page, "")
            expect(page.get_by_text("Paste an error or describe the problem", exact=False)).to_be_visible()
            runs = 0
            for query in QUERIES:
                choose_mode(page, "BM25")
                submit_query(page, query)
                for mode in MODES:
                    if mode != "BM25":
                        choose_mode(page, mode)
                    expect(page.get_by_text(f"ranked cases · {mode}.", exact=False)).to_be_visible(timeout=90_000)
                    expect(page.get_by_role("link", name="Open source").first).to_be_visible()
                    runs += 1
            page.screenshot(path=output / "search-desktop.png")
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("document.fonts.ready")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Search overflows mobile viewport"
            page.screenshot(path=output / "search-mobile.png")
            page.get_by_role("tab", name="Add a case").click()
            save = page.get_by_role("button", name="Save case", exact=True)
            save.click()
            expect(page.get_by_test_id("stAlert").last).to_be_visible()
            labels = ("Title", "Error message or symptom", "What was happening?", "What fixed it?",
                      "Language", "Tool or framework", "Error type")
            for label, value in zip(labels, LOCAL_SAMPLE, strict=True):
                page.get_by_role("textbox", name=label, exact=True).fill(value)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Form overflows mobile viewport"
            page.screenshot(path=output / "add-mobile.png", full_page=True)
            save.click()
            expect(page.get_by_text("Case saved.", exact=False)).to_be_visible()
            assert local.is_file(), "No case file was written"
            stop_server(server)
            server = start_server(url, port, local, log)
            page.goto(url)
            expect(page.get_by_role("heading", name="AgentOverflow")).to_be_visible()
            submit_query(page, LOCAL_SAMPLE[1])
            expect(page.get_by_role("heading", name=LOCAL_SAMPLE[0], exact=False)).to_be_visible()
            expect(page.get_by_text("Local contribution · No external source")).to_be_visible()
            assert not errors, errors
            browser.close()
            print(f"PASS: {runs} method/query combinations, source links, blank query, invalid form, add + restart, mobile widths")
        finally:
            stop_server(server)


if __name__ == "__main__":
    main()
