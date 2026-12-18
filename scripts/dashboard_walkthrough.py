"""Run an actual Chromium walkthrough and capture browser evidence.

Optional: pip install playwright; playwright install chromium.
Specify --chromium for an existing Chromium executable.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/walkthrough")
    parser.add_argument("--chromium")
    parser.add_argument("--port", type=int, default=8876)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{args.port}"
    process = subprocess.Popen([sys.executable, "-m", "explainmed", "dashboard",
                                "data/example", "--port", str(args.port)])
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError("Dashboard exited early")
            try:
                with urlopen(url, timeout=0.25):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Dashboard did not start")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=args.chromium)
            context = browser.new_context(viewport={"width": 1100, "height": 920}, record_video_dir=out)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            expect(page.locator("#status")).to_contain_text("Verified synthetic dataset")
            assert page.locator("#terms tr").count() == 4
            assert page.locator("#contributions progress").count() == 4
            page.screenshot(path=out/"overview.jpg", type="jpeg", quality=65)
            page.wait_for_timeout(1800)  # readable pause in the recorded walkthrough
            chosen = page.select_option("#record", index=1)[0]
            expect(page.locator("#record-summary")).to_contain_text(chosen)
            page.wait_for_timeout(1800)
            page.select_option("#threshold", value="0.8")
            assert page.locator("#bins tr").count() == 10
            assert "TP" in page.locator("#confusion").inner_text()
            page.locator("#threshold").scroll_into_view_if_needed()
            page.screenshot(path=out/"threshold.jpg", type="jpeg", quality=65)
            assert not errors, errors
            page.wait_for_timeout(1800)
            video = page.video
            context.close()
            video.save_as(out / "walkthrough.webm")
            video.delete()
            browser.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    main()
