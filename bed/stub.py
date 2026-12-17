import json, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
SCRIPT = json.load(open(sys.argv[2], encoding="utf-8"))   # list of {"tool": name, "args": {...}} then ends with text
PORT = int(sys.argv[1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type","application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/v1/models"): self._send(200, {"object":"list","data":[{"id":"lq","object":"model"}]})
        else: self._send(200, {"status":"ok"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); req = json.loads(self.rfile.read(n) or b"{}")
        msgs = req.get("messages", [])
        step = sum(1 for m in msgs if m.get("role") == "tool")
        with open(sys.argv[3], "a", encoding="utf-8") as f: f.write(json.dumps({"step": step, "last": (msgs[-1] if msgs else None)})[:1500] + "\n")
        stream = req.get("stream")
        if step == 0: open(sys.argv[3]+".tools","w",encoding="utf-8").write(json.dumps([(t["function"]["name"], list(t["function"].get("parameters",{}).get("properties",{}).keys())) for t in req.get("tools",[])]))
        if step < len(SCRIPT):
            s = SCRIPT[step]; tc = [{"index":0,"id":"call_"+uuid.uuid4().hex[:8],"type":"function","function":{"name":s["tool"],"arguments":json.dumps(s["args"])}}]
            delta = {"role":"assistant","content":None,"tool_calls":tc}; fin = "tool_calls"
        else:
            delta = {"role":"assistant","content":"DONE"}; fin = "stop"
        if not stream:
            self._send(200, {"id":"x","object":"chat.completion","created":int(time.time()),"model":"lq","choices":[{"index":0,"message":delta,"finish_reason":fin}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}); return
        self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.end_headers()
        def ev(o): self.wfile.write(("data: "+json.dumps(o)+"\n\n").encode()); self.wfile.flush()
        base = {"id":"x","object":"chat.completion.chunk","created":int(time.time()),"model":"lq"}
        ev({**base,"choices":[{"index":0,"delta":delta,"finish_reason":None}]})
        ev({**base,"choices":[{"index":0,"delta":{},"finish_reason":fin}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
