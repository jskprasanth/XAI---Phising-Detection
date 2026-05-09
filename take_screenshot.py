# take_screenshot.py (safe version)
import sys
import os
from playwright.sync_api import sync_playwright, TimeoutError

def take_screenshot(url):
    os.makedirs("screenshots", exist_ok=True)
    path = os.path.join("screenshots", f"snap_{int(os.times().elapsed)}.png")

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=30000)
            page.screenshot(path=path, full_page=True)
            browser.close()
        print(path)
    except TimeoutError:
        print("(timeout)")
    except Exception as e:
        print(f"(error: {e})")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)
    take_screenshot(sys.argv[1])
