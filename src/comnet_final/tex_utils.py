"""LaTeX compilation relay, page counter, and tabular formatting utilities."""

import atexit
import os
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

TECTONIC = Path(
    os.environ.get(
        "TECTONIC_BIN",
        shutil.which("tectonic") or str(Path(tempfile.gettempdir()) / "tectonic" / "tectonic.exe"),
    )
)

_BUNDLE_URL_CACHE = None


def get_bundle_relay_url() -> str:
    """Start one daemon HTTP range relay over sanctioned proxy CA for Tectonic on Windows."""
    global _BUNDLE_URL_CACHE
    if _BUNDLE_URL_CACHE is not None:
        return _BUNDLE_URL_CACHE
    base_url = "https://data1b.fullyjustified.net"
    sess = requests.Session()

    class _RelayHandler(BaseHTTPRequestHandler):
        def _proxy(self, method: str):
            hdrs = {"Range": self.headers["Range"]} if "Range" in self.headers else {}
            r = sess.request(
                method,
                base_url + self.path,
                headers=hdrs,
                allow_redirects=True,
                timeout=60,
                stream=True,
            )
            self.send_response(r.status_code)
            for k, v in r.headers.items():
                if k.lower() in ("content-length", "content-range", "accept-ranges", "content-type", "etag"):
                    self.send_header(k, v)
            self.end_headers()
            if method != "HEAD":
                for ch in r.iter_content(65536):
                    if ch:
                        self.wfile.write(ch)

        def do_HEAD(self):
            self._proxy("HEAD")

        def do_GET(self):
            self._proxy("GET")

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RelayHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    atexit.register(srv.shutdown)
    _BUNDLE_URL_CACHE = f"http://127.0.0.1:{srv.server_address[1]}/tlextras-2022.0r0.tar"
    return _BUNDLE_URL_CACHE


def run_tectonic(tex_path: Path) -> str:
    """Compile a LaTeX source with Tectonic inside its own directory."""
    if not TECTONIC.exists():
        raise FileNotFoundError(f"Tectonic compiler missing: {TECTONIC}")
    url = get_bundle_relay_url()
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy")}
    res = subprocess.run(
        [str(TECTONIC), "-X", "compile", "-w", url, tex_path.name],
        cwd=str(tex_path.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out_log = (res.stdout or "") + "\n" + (res.stderr or "")
    pdf_path = tex_path.with_suffix(".pdf")
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Tectonic failed on {tex_path}:\n{out_log[-2500:]}")
    return out_log


def count_pdf_pages(pdf_path: Path) -> int:
    import fitz

    with fitz.open(str(pdf_path)) as doc:
        return len(doc)


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )
