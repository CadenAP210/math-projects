"""Serve the portfolio locally: python3 serve.py, then open http://127.0.0.1:8765/

Like `python3 -m http.server`, except it tells the browser to check for changes on every load, so an edited
page or Python file is never served stale from the cache.
"""

import functools
import http.server
import sys


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    handler = functools.partial(NoCacheHandler, directory=sys.path[0])
    print(f"Serving on http://127.0.0.1:{port}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
