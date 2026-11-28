# /// script
# requires-python = ">=3.10"
# dependencies = ["chess"]
# ///
"""Stand-in backend for working on the web app without the real data, model or Stockfish.

Same endpoints and response shapes as docs/API.md, but the "agent" plays random legal
moves and every grade, eval and citation is fake. Use it to test the UI only, never to
judge how well the agent plays.

Run:  uv run mock_backend.py      (serves http://localhost:8000)
"""
import json, random, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import chess

OPENINGS = [
    {"id": "ruy_lopez", "name": "Ruy Lopez", "user_color": "white",
     "root_moves": ["e4", "e5", "Nf3", "Nc6", "Bb5"]},
    {"id": "taimanov", "name": "Sicilian Taimanov", "user_color": "black",
     "root_moves": ["e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "Nc6"]},
]
GAMES = {}
random.seed(1)

def record(board, move, by, agent=None):
    side = "white" if board.turn else "black"
    san = board.san(move); ply = board.ply()
    fb = None
    if by != "setup":
        cls = random.choice(["good", "good", "inaccuracy", "mistake", "blunder"])
        loss = {"good": 0, "inaccuracy": 60, "mistake": 140, "blunder": 320}[cls]
        fb = {"text": f"{san} is {'a good move' if cls == 'good' else 'a ' + cls}. Masters most often played Ba4 (2270 of 2398 games, 95%).",
              "llm_text": None,
              "facts": {"classification": cls, "cp_loss": loss, "best": {"uci": "b5a4", "san": "Ba4"},
                        "eval_best_cp": 40, "eval_played_cp": 40 - loss},
              "citations": [{"game_id": "e03", "white": "Caruana, Fabiano", "black": "Carlsen, Magnus",
                             "white_elo": 2819, "black_elo": 2875, "year": 2019, "event": "Croatia GCT",
                             "result": "1/2-1/2", "move_uci": "b5a4", "move_san": "Ba4"}]}
    board.push(move)
    return {"ply": ply, "side": side, "uci": move.uci(), "san": san, "by": by, "agent": agent,
            "tier": random.choice(["book", "repertoire", "policy"]) if by == "agent" else None,
            "fen": board.fen(), "feedback": fb, "similar_games": []}

def state(g):
    b = g["board"]
    status = "game_over" if b.is_game_over() else ("opening_over" if b.ply() >= 40 else "active")
    ev = [{"type": "opening_end", "ply": b.ply()-1, "severity": "info", "side": "white",
           "feedback": {"text": "End.", "facts": {"reason": "ply_cap"}, "citations": []}}] if status == "opening_over" else []
    return {"game_id": g["id"], "opening_id": g["opening"], "mode": "play", "start": "root",
            "user_color": g["color"], "agents": {"white": None if g["color"] == "white" else g["agent"],
                                                 "black": None if g["color"] == "black" else g["agent"]},
            "status": status, "fen": b.fen(), "ply": b.ply(), "turn": "white" if b.turn else "black",
            "legal_moves": [m.uci() for m in b.legal_moves] if status == "active" else [],
            "moves": g["moves"], "events": g["events"] + ev, "pgn": ""}

def agent_move(g):
    b = g["board"]
    if b.is_game_over(): return None
    return record(b, random.choice(list(b.legal_moves)), "agent", g["agent"])

def new_game(req, gid=None):
    o = next(o for o in OPENINGS if o["id"] == req["opening_id"])
    b = chess.Board(); moves = []
    for san in o["root_moves"]:
        moves.append(record(b, b.parse_san(san), "setup"))
    g = {"id": gid or uuid.uuid4().hex[:12], "opening": o["id"], "color": req.get("user_color") or o["user_color"],
         "agent": req.get("agent") or "hybrid", "board": b, "moves": moves, "events": [], "req": req}
    if (g["color"] == "white") != b.turn:
        g["moves"].append(agent_move(g))
    GAMES[g["id"]] = g
    return g

class H(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers(); self.wfile.write(data)
    def do_OPTIONS(self): self._send(200, {})
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health": return self._send(200, {"status": "ok"})
        if self.path == "/openings": return self._send(200, OPENINGS)
        if self.path == "/agents": return self._send(200, {"agents": ["book", "hybrid", "resnet_main"], "default": "hybrid", "llm": False})
        self._send(404, {"detail": {"error": "not_found", "message": "nope"}})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        parts = self.path.strip("/").split("/")
        if parts == ["games"]: return self._send(201, state(new_game(req)))
        g = GAMES.get(parts[1]) if len(parts) > 2 else None
        if not g: return self._send(404, {"detail": {"error": "unknown_game", "message": "Unknown game"}})
        if parts[2] == "reset": return self._send(200, state(new_game(g["req"], g["id"])))
        if parts[2] == "moves":
            b = g["board"]; m = chess.Move.from_uci(req["uci"])
            if m not in b.legal_moves:
                return self._send(400, {"detail": {"error": "illegal_move", "message": f"{req['uci']} is not legal here", "legal_moves": []}})
            mv = record(b, m, "user"); g["moves"].append(mv)
            if b.ply() == 10: g["events"].append({"type": "castled", "ply": mv["ply"], "severity": "info", "side": mv["side"], "feedback": {"text": "White castled kingside.", "facts": {}, "citations": []}})
            rep = agent_move(g)
            if rep: g["moves"].append(rep)
            time.sleep(0.4)
            return self._send(200, {"move": mv, "agent_reply": rep, "events": [], "state": state(g)})

if __name__ == "__main__":
    print("Mock backend on http://localhost:8000 (random agent, fake feedback). Ctrl+C to stop.")
    ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()

    