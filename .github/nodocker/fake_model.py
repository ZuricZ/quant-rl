"""OpenAI-compatible stand-in: walks each rollout through every tool."""
import json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CODE = '''class A(Alpha):
    def features(self, df):
        return df.with_columns(f=-pl.col("ret").rolling_mean(5).over("asset"))
    def fit(self, train):
        pass
    def predict(self, df):
        return pl.col("f").fill_null(0.0)
'''
STEPS = [("describe", {}), ("docs", {"name": "polars.Expr.rank"}), ("check", {"code": CODE}),
         ("analyze", {"code": CODE, "columns": ["f"]}), ("backtest", {"code": CODE}),
         ("submit", {"code": CODE, "claimed_sharpe": 0.1})]
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def _stream(self, msg, fin):
        d = dict(msg)
        if d.get("tool_calls"): d["tool_calls"] = [{"index": 0, **d["tool_calls"][0]}]
        base = {"id": "x", "object": "chat.completion.chunk", "created": int(time.time()), "model": "fake"}
        chunks = [{**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]},
                  {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]},
                  {**base, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}]
        b = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send({"object": "list", "data": [{"id": "fake", "object": "model"}]})
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = sum(m["role"] == "tool" for m in q.get("messages", []))
        msg = {"role": "assistant", "content": "done"}; fin = "stop"
        if n < len(STEPS):
            name, args = STEPS[n]; fin = "tool_calls"
            msg = {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{n}", "type": "function",
                   "function": {"name": name, "arguments": json.dumps(args)}}]}
        if q.get("stream"): return self._stream(msg, fin)
        self._send({"id": "x", "object": "chat.completion", "created": int(time.time()), "model": "fake",
                    "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})
ThreadingHTTPServer(("127.0.0.1", 8111), H).serve_forever()
