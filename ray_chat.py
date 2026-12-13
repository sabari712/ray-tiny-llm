"""Talk to Ray through Ollama, in a styled terminal screen with an intro animation.

Usage (from the project root):
    python ray_chat.py              # or just:  .\\ray
    python ray_chat.py --no-intro   # skip the animation
    python ray_chat.py --no-filter  # start with the keyword safety filter off

`ollama run ray` can't be restyled, so this is a small front end for the same Ollama model: an animated
"ray" logo, an input box, and a conversation where every message is labelled You or Ray. Replies stream in
word by word.

It talks to the Ollama server (127.0.0.1:11434, or OLLAMA_HOST) and starts `ollama serve` for the session
if it isn't running. The Ollama model must already exist:  ollama create ray -f exports/Modelfile

The keyword safety filter from safety.py runs here too (Ollama itself has none).
Keys: Enter sends, Esc clears the line, Up/Down bring back earlier messages, Ctrl+C stops a reply
(or quits when the line is empty).
Commands: /clear  /temp 0.5  /system <text>  /filter on|off  /help  /quit (or /bye)
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request

try:
    from wcwidth import wcswidth
except ImportError:
    wcswidth = None
try:
    from safety import check as safety_check
except ImportError:
    safety_check = None

HERE = os.path.dirname(os.path.abspath(__file__))
CTX, MAX_REPLY = 512, 200  # num_ctx and num_predict in exports/Modelfile
DEFAULT_SYSTEM = "You are a friendly assistant."  # the SYSTEM line in exports/Modelfile
EXAMPLES = ["Tell me a short story", "Why is the sky blue?", "Write a poem about the moon",
            "How do I make new friends?", "What is your name?", "Give me a fun fact about cats"]

# ----------------------------------------------------------------------------- colours and drawing
WHITE, SHADE = (238, 238, 238), (84, 84, 84)        # logo
TEXT, DIM, FAINT = (214, 214, 214), (128, 128, 128), (92, 92, 92)
PANEL, BLACK = (34, 34, 36), (10, 10, 10)
BLUE, AMBER, RED = (92, 156, 245), (240, 165, 70), (232, 106, 106)

RESET, BOLD, NOBOLD, HIDE, SHOW = "\x1b[0m", "\x1b[1m", "\x1b[22m", "\x1b[?25l", "\x1b[?25h"
DEFAULT_BG = "\x1b[49m"


def fg(c):
    return f"\x1b[38;2;{c[0]};{c[1]};{c[2]}m"


def bg(c):
    return f"\x1b[48;2;{c[0]};{c[1]};{c[2]}m"


def mix(a, b, t):
    """Colour a blended toward b by t (0..1)."""
    t = min(1.0, max(0.0, t))
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def right(n):
    return f"\x1b[{n}C" if n > 0 else ""


def width(s):
    if wcswidth is not None:
        w = wcswidth(s)
        if w >= 0:
            return w
    return len(s)


def styled(parts, alpha=1.0):
    """parts: [(text, colour, bold)]. Returns (escaped string without a reset, display width)."""
    out, w = "", 0
    for text, colour, bold in parts:
        out += (BOLD if bold else NOBOLD) + fg(mix(BLACK, colour, alpha)) + text
        w += width(text)
    return out + NOBOLD, w


# The logo is drawn with half blocks: every terminal row shows two pixel rows.
# '#' = letter, '+' = shaded inside of a letter, '.' = empty. 10 pixel rows = 5 terminal rows.
GLYPHS = {
    "r": ["########", "##......", "##......", "##......", "##......", "##......", "##......", "##......",
          "........", "........"],
    "a": ["########", "......##", "......##", "########", "##++++##", "##++++##", "##++++##", "########",
          "........", "........"],
    "y": ["##....##", "##....##", "##....##", "##++++##", "##++++##", "##++++##", "##++++##", "########",
          "......##", "########"],
}
LOGO = ["..".join(GLYPHS[ch][y] for ch in "ray") for y in range(10)]
LOGO_W, LOGO_H = len(LOGO[0]), len(LOGO) // 2


def half_cell(top, bottom):
    if top is None and bottom is None:
        return DEFAULT_BG + " "
    if bottom is None:
        return DEFAULT_BG + fg(top) + "▀"
    if top is None:
        return DEFAULT_BG + fg(bottom) + "▄"
    if top == bottom:
        return DEFAULT_BG + fg(top) + "█"
    return fg(top) + bg(bottom) + "▀"


def logo_lines(colour_at=None):
    """colour_at(x, pixel) -> colour or None (hidden). Default: the finished logo."""
    colour_at = colour_at or (lambda x, p: WHITE if p == "#" else SHADE)
    lines = []
    for y in range(0, len(LOGO), 2):
        cells = []
        for x in range(LOGO_W):
            top, bottom = LOGO[y][x], LOGO[y + 1][x]
            cells.append(half_cell(colour_at(x, top) if top != "." else None,
                                   colour_at(x, bottom) if bottom != "." else None))
        lines.append("".join(cells) + RESET)
    return lines


# ----------------------------------------------------------------------------- Ollama
class OllamaError(Exception):
    pass


def ollama_url(host):
    """OLLAMA_HOST may be '0.0.0.0', 'host:port' or 'http://host:port'; connect to it locally."""
    host = (host or os.environ.get("OLLAMA_HOST") or "").strip() or "127.0.0.1:11434"
    scheme = "http"
    if "://" in host:
        scheme, host = host.split("://", 1)
    host = host.rstrip("/")
    name, port = host, "11434"
    if host.count(":") == 1:
        name, port = host.split(":")
    if name in ("", "0.0.0.0", "::", "[::]"):
        name = "127.0.0.1"
    return f"{scheme}://{name}:{port}"


class Ollama:
    def __init__(self, base):
        self.base = base

    def _request(self, path, body=None, timeout=5):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def running(self):
        try:
            with self._request("/api/version", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def has_model(self, name):
        with self._request("/api/tags") as r:
            names = {m["name"] for m in json.load(r).get("models", [])}
        return name in names or f"{name}:latest" in names

    def load(self, model):
        """An empty chat request loads the model into memory, so the first reply is quick."""
        try:
            with self._request("/api/chat", {"model": model, "messages": []}, timeout=60) as r:
                r.read()
        except (urllib.error.URLError, OSError):
            pass

    def chat(self, body):
        """Yields the streamed JSON objects of /api/chat."""
        try:
            with self._request("/api/chat", body, timeout=120) as r:
                for line in r:
                    if line.strip():
                        obj = json.loads(line)
                        if "error" in obj:
                            raise OllamaError(obj["error"])
                        yield obj
        except urllib.error.HTTPError as e:
            raise OllamaError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}") from None
        except (urllib.error.URLError, ConnectionError) as e:
            raise OllamaError(f"can't reach Ollama ({e})") from None


def start_ollama_server():
    exe = shutil.which("ollama")
    if not exe:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=flags)


def stop_ollama_server(proc):
    if os.name == "nt":  # also ends the model runner that `ollama serve` started
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()


# ----------------------------------------------------------------------------- conversation state
def token_counter():
    """Count tokens with Ray's own tokenizer (the same one Ollama uses); fall back to an estimate."""
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer", "tokenizer.json"))
        return lambda s: len(tok.encode(s).ids)
    except Exception:
        return lambda s: len(s) // 3 + 1


class Chat:
    def __init__(self, ollama, model, temperature, use_filter, seed):
        self.ollama, self.model, self.temperature = ollama, model, temperature
        self.system = DEFAULT_SYSTEM
        self.history = []  # [(role, text)]
        self.use_filter = use_filter and safety_check is not None
        self.rng = random.Random(seed)
        self.count = token_counter()

    def prompt_tokens(self):  # <|endoftext|> <|system|>S<|end|> (<|role|>T<|end|>)* <|assistant|>
        return 4 + self.count(self.system) + sum(2 + self.count(t) for _, t in self.history)

    def fit(self):
        """Drop the oldest exchanges until the prompt leaves room for a full reply. Returns how many."""
        dropped = 0
        while self.prompt_tokens() > CTX - MAX_REPLY and len(self.history) > 1:
            del self.history[:2]
            dropped += 1
        return dropped

    def check(self, text):
        return safety_check(text, self.rng) if self.use_filter else None

    def stream(self):
        messages = [{"role": "system", "content": self.system}]
        messages += [{"role": role, "content": text} for role, text in self.history]
        yield from self.ollama.chat({"model": self.model, "messages": messages, "stream": True,
                                     "options": {"temperature": self.temperature}})

    def command(self, line):
        """Handle a /command. Returns (kind, message), kind in quit/clear/info/error."""
        cmd, _, rest = line.partition(" ")
        cmd, rest = cmd.lower(), rest.strip()
        if cmd in ("/quit", "/exit", "/bye"):
            return "quit", ""
        if cmd in ("/clear", "/reset"):
            self.history.clear()
            return "clear", "conversation forgotten"
        if cmd == "/temp":
            try:
                self.temperature = max(0.0, float(rest))
                return "info", f"temperature {self.temperature}"
            except ValueError:
                return "error", f"temperature is {self.temperature}; use e.g. /temp 0.5"
        if cmd == "/system":
            if not rest:
                return "info", f"system prompt: {self.system}"
            self.system = rest
            self.history.clear()
            return "info", "system prompt set; conversation forgotten"
        if cmd == "/filter":
            if safety_check is None:
                return "error", "safety.py not found, so there is no filter"
            if rest.lower() in ("on", "off"):
                self.use_filter = rest.lower() == "on"
            elif rest:
                return "error", "use /filter on or /filter off"
            return "info", f"safety filter {'on' if self.use_filter else 'off'}"
        if cmd == "/help":
            return "info", HELP
        return "error", f"unknown command {cmd}; type /help"


HELP = """/clear            forget the conversation
/temp 0.5         set the temperature (lower = safer, higher = more creative)
/system <text>    set the system prompt ("/system" shows it)
/filter on|off    turn the keyword safety filter on or off
/quit             leave (also /bye or Ctrl+C on an empty line)
Esc clears the line, Up/Down bring back earlier messages, Ctrl+C stops a reply."""


# ----------------------------------------------------------------------------- terminal input/output
def enable_vt():
    """Turn on ANSI escape codes in the Windows console. Returns False if this isn't a console."""
    if os.name != "nt":
        return True
    import ctypes
    k32 = ctypes.windll.kernel32
    handle = k32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(k32.SetConsoleMode(handle, mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING


class Screen:
    """Writes to the terminal (and optionally records an asciinema .cast file for previews)."""

    def __init__(self, size=None, record=None):
        self.size_override = size
        self.lock = threading.Lock()
        self.record = None
        if record:
            cols, rows = self.size()
            self.record = open(record, "w", encoding="utf-8")
            self.record.write(json.dumps({"version": 2, "width": cols, "height": rows}) + "\n")
            self.t0 = time.time()

    def size(self):
        if self.size_override:
            return self.size_override
        s = shutil.get_terminal_size((100, 30))
        return s.columns, s.lines

    def emit(self, s):
        with self.lock:
            sys.stdout.write(s)
            sys.stdout.flush()
            if self.record:
                self.record.write(json.dumps([round(time.time() - self.t0, 4), "o", s]) + "\n")

    def close(self):
        if self.record:
            self.record.close()


class ConsoleKeys:
    """Reads single key presses from the Windows console."""
    SPECIAL = {"H": "up", "P": "down", "K": "left", "M": "right", "G": "home", "O": "end", "S": "delete"}

    def __init__(self):
        import msvcrt
        self.msvcrt = msvcrt

    def pending(self):
        return self.msvcrt.kbhit()

    def read(self):
        ch = self.msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            return "key", self.SPECIAL.get(self.msvcrt.getwch(), "")
        named = {"\r": "enter", "\n": "enter", "\x08": "backspace", "\x7f": "backspace", "\x1b": "esc",
                 "\x03": "ctrl_c", "\x04": "eof", "\x1a": "eof"}
        if ch in named:
            return "key", named[ch]
        if ch == "\t":
            return "char", " "
        return ("char", ch) if ch >= " " else ("key", "")


class DemoKeys:
    """Types scripted messages, for recording a preview (--demo)."""

    def __init__(self, messages):
        self.it = self._keys(messages)

    def pending(self):
        return False

    def read(self):
        return next(self.it)

    @staticmethod
    def _keys(messages):
        for message in messages:
            time.sleep(0.9)
            for ch in message:
                time.sleep(0.045)
                yield "char", ch
            time.sleep(0.35)
            yield "key", "enter"
        time.sleep(2.0)
        yield "key", "ctrl_c"


class Wrap:
    """Word-wraps streamed text; `newline` moves to the next line and draws its left margin."""

    def __init__(self, emit, cols, newline):
        self.emit, self.cols, self.newline = emit, cols, newline
        self.col, self.word, self.space, self.breaks, self.started = 0, "", False, 0, False

    def feed(self, text):
        for ch in text:
            if ch == "\n":
                self._flush()
                if self.started:
                    self.breaks += 1
            elif ch.isspace():
                self._flush()
                self.space = self.col > 0
            else:
                self.word += ch

    def finish(self):
        self._flush()

    def _flush(self):
        word, self.word = self.word, ""
        if not word:
            return
        if self.breaks:  # at most one blank line between paragraphs
            self.emit(self.newline * min(self.breaks, 2))
            self.col, self.space, self.breaks = 0, False, 0
        if self.col and self.col + self.space + width(word) > self.cols:
            self.emit(self.newline)
            self.col, self.space = 0, False
        if self.space:
            self.emit(" ")
            self.col += 1
            self.space = False
        while self.col + width(word) > self.cols:  # a word longer than the line
            room = max(1, self.cols - self.col)
            self.emit(word[:room])
            word = word[room:]
            self.emit(self.newline)
            self.col = 0
        self.emit(word)
        self.col += width(word)
        self.started = True


class Spinner(threading.Thread):
    def __init__(self, emit, prefix):
        super().__init__(daemon=True)
        self.emit, self.prefix, self.done = emit, prefix, threading.Event()

    def run(self):
        i = 0
        while not self.done.is_set():
            dots = "." * (i % 4)
            self.emit("\r" + self.prefix + fg(DIM) + "thinking" + dots + RESET + "\x1b[K")
            i += 1
            self.done.wait(0.25)

    def stop(self):
        if not self.done.is_set():
            self.done.set()
            self.join()


# ----------------------------------------------------------------------------- the styled screen
class FancyUI:
    def __init__(self, chat, screen, keys, intro=True):
        self.chat, self.screen, self.keys, self.animate = chat, screen, keys, intro
        self.emit = screen.emit
        self.placeholder = random.choice(EXAMPLES)
        self.sent = []  # earlier messages, for Up/Down
        self.in_session = False

    # ---- layout
    def layout(self):
        cols, rows = self.screen.size()
        w = max(30, min(cols - 4, 84))
        return w, max(0, (cols - w) // 2), cols, rows

    def panel(self, w, rows, bar=BLUE, alpha=1.0):
        """A dark panel with a coloured bar on the left; rows are (string, width). Half-row padding."""
        p, b = mix(BLACK, PANEL, alpha), mix(BLACK, bar, alpha)
        inner = w - 1
        out = [DEFAULT_BG + fg(b) + "▗" + fg(p) + "▄" * inner + RESET]
        for text, tw in rows:
            out.append(DEFAULT_BG + fg(b) + "▐" + bg(p) + "  " + text + bg(p) + " " * max(0, inner - 2 - tw)
                       + RESET)
        out.append(DEFAULT_BG + fg(b) + "▝" + fg(p) + "▀" * inner + RESET)
        return out

    def status(self, alpha=1.0):
        parts = [("Chat", BLUE, False), (" · ", FAINT, False), (self.chat.model, WHITE, False),
                 (" Ollama", DIM, False), (" · ", FAINT, False), (f"temp {self.chat.temperature:g}", AMBER, False)]
        if safety_check is not None:
            parts += [(" · ", FAINT, False), (f"filter {'on' if self.chat.use_filter else 'off'}", DIM, False)]
        return styled(parts, alpha)

    def hints(self, alpha=1.0):
        parts = []
        for key, label in (("enter", "send"), ("/help", "commands"), ("ctrl+c", "quit")):
            parts += [(key, WHITE, True), (" " + label + "   ", DIM, False)]
        text, w = styled(parts[:-1] + [(parts[-1][0].rstrip(), DIM, False)], alpha)
        return text + RESET, w

    def placeholder_row(self, shown=None, alpha=1.0):
        example = f'"{self.placeholder}"'
        full = "Ask anything... " + example
        return styled([(full if shown is None else full[:shown], DIM, False)], alpha)

    def box_lines(self, w, input_row, alpha=1.0):
        return self.panel(w, [input_row, ("", 0), self.status(alpha)], alpha=alpha)

    # ---- intro
    def intro(self):
        w, left, cols, rows = self.layout()
        top = max(0, (rows - (LOGO_H + 2 + 6)) // 2 - 1)
        logo_x, box_y = max(0, (cols - LOGO_W) // 2), top + LOGO_H + 2
        hint_text, hint_w = self.hints()
        hint_x = left + w - hint_w

        def draw_logo(colour_at=None):
            return "".join(f"\x1b[{top + 1 + i};{logo_x + 1}H" + line for i, line in enumerate(logo_lines(colour_at)))

        def draw_box(alpha, shown):
            lines = self.box_lines(w, self.placeholder_row(shown, alpha), alpha)
            out = "".join(f"\x1b[{box_y + 1 + i};{left + 1}H" + line for i, line in enumerate(lines))
            if alpha > 0:
                text, _ = self.hints(alpha)
                out += f"\x1b[{box_y + 1 + len(lines)};{hint_x + 1}H" + text
            return out

        self.emit(RESET + HIDE + "\x1b[2J\x1b[H")
        if self.animate:
            # 1) a blue scan line sweeps left to right and leaves the letters behind; 2) the input box fades
            # in; 3) the example question types itself. Any key skips to the end.
            sweep, fade_at, fade_len, type_at, type_len = 0.7, 0.55, 0.3, 0.85, 0.45
            n_chars = len('Ask anything... "' + self.placeholder + '"')
            t0 = time.time()
            while not self.keys.pending():
                t = time.time() - t0
                if t > type_at + type_len:
                    break
                frame = ""
                if t <= sweep + 0.05:
                    front = (1 - (1 - min(1.0, t / sweep)) ** 2) * (LOGO_W + 10) - 2

                    def colour_at(x, p, front=front):
                        behind = front - x
                        if behind < 0:
                            return None
                        base = WHITE if p == "#" else SHADE
                        return mix(mix(BLACK, BLUE, min(1.0, 0.4 + behind / 2)), base, behind / 6)
                    frame += draw_logo(colour_at)
                if t >= fade_at:
                    alpha = min(1.0, (t - fade_at) / fade_len)
                    shown = int(n_chars * max(0.0, min(1.0, (t - type_at) / type_len)))
                    frame += draw_box(alpha, shown)
                self.emit(frame)
                time.sleep(1 / 60)
        self.emit(draw_logo() + draw_box(1.0, None) + f"\x1b[{box_y + 1};1H")

    def session_view(self):
        """After the first message: the logo moves to the top and the conversation flows below it."""
        cols = self.screen.size()[0]
        logo_x = max(0, (cols - LOGO_W) // 2)
        self.emit(RESET + "\x1b[2J\x1b[H\r\n" + "".join("\r" + right(logo_x) + line + "\r\n" for line in logo_lines())
                  + "\r\n")
        self.in_session = True

    # ---- input box
    def read_line(self):
        w, left, _, _ = self.layout()
        inner_w = w - 5
        hint_text, hint_w = self.hints()
        buf, cur, view = [], 0, 0
        recall, draft = len(self.sent), ""

        def input_row():
            nonlocal view
            if not buf:
                return self.placeholder_row()
            if cur < view:
                view = cur
            if cur > view + inner_w - 1:
                view = cur - inner_w + 1
            visible = "".join(buf[view:view + inner_w])
            return styled([(visible, WHITE, False)])[0], len(visible)

        def redraw():
            row = self.box_lines(w, input_row())[1]
            col = left + 3 + (cur - view if buf else 0)
            self.emit(HIDE + "\r" + right(left) + row + "\x1b[K\r" + right(col) + SHOW)

        lines = self.box_lines(w, input_row())
        out = "\r\n".join("\r" + right(left) + line + "\x1b[K" for line in lines)
        out += "\r\n\r" + right(left + w - hint_w) + hint_text + "\x1b[K"
        self.emit(HIDE + out + f"\x1b[{len(lines) - 1}A")
        redraw()

        while True:
            kind, key = self.keys.read()
            if kind == "char":
                buf.insert(cur, key)
                cur += 1
            elif key == "enter":
                if "".join(buf).strip():
                    break
            elif key == "backspace" and cur > 0:
                cur -= 1
                del buf[cur]
            elif key == "delete" and cur < len(buf):
                del buf[cur]
            elif key == "left":
                cur = max(0, cur - 1)
            elif key == "right":
                cur = min(len(buf), cur + 1)
            elif key == "home":
                cur = 0
            elif key == "end":
                cur = len(buf)
            elif key == "esc":
                buf, cur = [], 0
            elif key in ("up", "down") and self.sent:
                if recall == len(self.sent):
                    draft = "".join(buf)
                recall = max(0, recall - 1) if key == "up" else min(len(self.sent), recall + 1)
                buf = list(self.sent[recall] if recall < len(self.sent) else draft)
                cur = len(buf)
            elif key in ("ctrl_c", "eof"):
                if buf and key == "ctrl_c":
                    buf, cur = [], 0
                else:
                    self.emit(RESET + "\r\x1b[1A\x1b[J")
                    return None
            redraw()
        self.emit(RESET + "\r\x1b[1A\x1b[J")  # remove the box; the message is printed in its place
        text = "".join(buf).strip()
        self.sent.append(text)
        return text

    # ---- conversation blocks
    def user_block(self, text):
        w, left, _, _ = self.layout()
        rows = [styled([("You", BLUE, True)])]
        for para in text.split("\n"):
            rows += [styled([(line, WHITE, False)]) for line in (textwrap.wrap(para, w - 5) or [""])]
        self.emit("".join("\r" + right(left) + line + "\x1b[K\r\n" for line in self.panel(w, rows)) + "\r\n")

    def note(self, text, colour=DIM):
        w, left, _, _ = self.layout()
        lines = []
        for para in text.split("\n"):
            lines += textwrap.wrap(para, w - 3) or [""]
        self.emit("".join("\r" + right(left + 3) + fg(colour) + line + RESET + "\x1b[K\r\n" for line in lines)
                  + "\r\n")

    def ray_block(self, canned=None):
        """Stream Ray's reply (or show the safety filter's canned reply). Returns the text or None."""
        w, left, _, _ = self.layout()
        margin = "\r" + right(left) + DEFAULT_BG + fg(AMBER) + "▐" + RESET + "  "
        self.emit(margin + BOLD + fg(AMBER) + "Ray" + RESET + "\x1b[K\r\n")
        wrap = Wrap(self.emit, w - 5, RESET + "\x1b[K\r\n" + margin + fg(TEXT))
        if canned is not None:
            self.emit(margin + fg(TEXT))
            wrap.feed(canned.reply)
            wrap.finish()
            self.emit(RESET + "\x1b[K\r\n")
            self.note(f"answered by the safety filter: {canned.category.replace('_', '-')}", AMBER)
            return canned.reply

        spinner = Spinner(self.emit, margin)
        spinner.start()
        parts, stats, problem, t0 = [], None, None, time.time()
        try:
            for obj in self.chat.stream():
                chunk = obj.get("message", {}).get("content", "")
                if chunk:
                    if not parts:
                        spinner.stop()
                        self.emit("\r" + margin + fg(TEXT) + "\x1b[K")
                    parts.append(chunk)
                    wrap.feed(chunk)
                if obj.get("done"):
                    stats = obj
        except KeyboardInterrupt:
            problem = "stopped"
        except OllamaError as e:
            problem = str(e)
        spinner.stop()
        wrap.finish()
        if not parts:
            self.emit("\r" + margin + fg(DIM) + "(no reply)")
        self.emit(RESET + "\x1b[K\r\n")
        if problem == "stopped":
            self.note("stopped; this message is forgotten", DIM)
            return None
        if problem:
            self.note("error: " + problem, RED)
            return None
        n = stats.get("eval_count", 0) if stats else 0
        dt = time.time() - t0
        footer = f"{self.chat.model} · {n} tokens · " + (f"{dt * 1000:.0f} ms" if dt < 1 else f"{dt:.1f} s")
        if stats and stats.get("done_reason") == "length":
            footer += f" · cut off at {MAX_REPLY} tokens"
        self.note(footer, FAINT)
        return "".join(parts).strip()

    # ---- main loop
    def run(self):
        self.intro()
        try:
            while True:
                text = self.read_line()
                if text is None:
                    break
                if text.startswith("/"):
                    kind, message = self.chat.command(text)
                    if kind == "quit":
                        break
                    if kind == "clear":
                        self.in_session = False
                        self.intro()
                        continue
                    if not self.in_session:
                        self.session_view()
                    self.note(message, RED if kind == "error" else DIM)
                    continue
                if not self.in_session:
                    self.session_view()
                self.user_block(text)
                verdict = self.chat.check(text)
                self.chat.history.append(("user", text))
                if verdict is None:
                    dropped = self.chat.fit()
                    if dropped:
                        self.note(f"forgot the oldest {dropped} exchange{'s' if dropped > 1 else ''} to make room")
                reply = self.ray_block(verdict)
                if reply is None:
                    self.chat.history.pop()
                else:
                    self.chat.history.append(("assistant", reply))
        except KeyboardInterrupt:  # Ctrl+C outside a reply: just leave
            pass
        finally:
            self.emit(RESET + SHOW + "\r\x1b[K" + fg(FAINT) + "  bye" + RESET + "\r\n")


# ----------------------------------------------------------------------------- plain fallback
def plain_run(chat):
    """For pipes and terminals without colour support: plain You:/Ray: lines."""
    print(f"Ray via Ollama ({chat.model}). /help for commands, /quit to leave.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.startswith("/"):
            kind, message = chat.command(text)
            if kind == "quit":
                break
            print(f"({message})\n")
            continue
        verdict = chat.check(text)
        chat.history.append(("user", text))
        if verdict:
            print(f"Ray: {verdict.reply}\n(answered by the safety filter: {verdict.category.replace('_', '-')})\n")
            chat.history.append(("assistant", verdict.reply))
            continue
        chat.fit()
        print("Ray: ", end="", flush=True)
        parts = []
        try:
            for obj in chat.stream():
                chunk = obj.get("message", {}).get("content", "")
                if chunk:
                    print(chunk.lstrip() if not parts else chunk, end="", flush=True)
                    parts.append(chunk)
        except (KeyboardInterrupt, OllamaError) as e:
            print(f" [{e or 'stopped'}]\n")
            chat.history.pop()
            continue
        print("\n")
        chat.history.append(("assistant", "".join(parts).strip()))


# ----------------------------------------------------------------------------- start-up
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ray", help="Ollama model name (default: ray)")
    ap.add_argument("--host", default=None, help="Ollama server (default: OLLAMA_HOST or 127.0.0.1:11434)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--no-filter", action="store_true", help="start with the keyword safety filter off")
    ap.add_argument("--no-intro", action="store_true", help="skip the intro animation")
    ap.add_argument("--plain", action="store_true", help="plain You:/Ray: lines, no colours")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--demo", nargs="+", help=argparse.SUPPRESS)    # type these messages automatically
    ap.add_argument("--record", help=argparse.SUPPRESS)             # save the output as an asciinema .cast
    ap.add_argument("--size", help=argparse.SUPPRESS)               # COLSxROWS for --record
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ollama = Ollama(ollama_url(args.host))
    server = None
    if not ollama.running():
        print("Starting the Ollama server...", flush=True)
        server = start_ollama_server()
        deadline = time.time() + 20
        while server and time.time() < deadline and not ollama.running():
            time.sleep(0.25)
        if not ollama.running():
            print(f"Can't reach Ollama at {ollama.base}. Start it with `ollama serve` (or the Ollama app).")
            sys.exit(1)
    try:
        if not ollama.has_model(args.model):
            print(f"Ollama has no model called '{args.model}'. Create it from the project folder with:\n"
                  f"    ollama create {args.model} -f exports/Modelfile")
            sys.exit(1)
        threading.Thread(target=ollama.load, args=(args.model,), daemon=True).start()
        chat = Chat(ollama, args.model, args.temp, not args.no_filter, args.seed)

        console = sys.stdin.isatty() and sys.stdout.isatty() and os.name == "nt"
        if args.demo:
            size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
            screen = Screen(size=size, record=args.record)
            try:
                FancyUI(chat, screen, DemoKeys(args.demo), intro=not args.no_intro).run()
            finally:
                screen.close()
        elif console and not args.plain and enable_vt():
            FancyUI(chat, Screen(), ConsoleKeys(), intro=not args.no_intro).run()
        else:
            plain_run(chat)
    finally:
        if server:
            stop_ollama_server(server)


if __name__ == "__main__":
    main()
