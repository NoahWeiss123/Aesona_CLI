"""
Interactive CLI for the Aesona persona API.

Launch with:
    aesona
    aesona --base-url https://aesona.ai
    aesona --key sk_live_...

Config and the last-used API key are persisted to ~/.aesona/config.json so
you don't have to re-enter them next time. The key is stored in plaintext,
so this is for development use only.

Features:
- Health check, list/get/clear/delete aesonas
- Create aesona from local files (images, text snippets, text-blob files)
- Add more data to an existing aesona
- Watch a build job until status=ready with a live progress panel
- Chat (infer) with a ready aesona, keeping a per-aesona transcript in memory
- Generate persona-grounded images and open the URL in the default browser
- Usage summary
"""

from __future__ import annotations

from aesona import __version__

import base64
import glob
import io
import json
import mimetypes
import os
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import httpx
from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import ColorDepth
from rich.align import Align
from rich.box import ROUNDED
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
from rich.text import Text
from rich.theme import Theme


DEFAULT_BASE_URL = os.environ.get("AESONA_BASE_URL", "https://www.aesona.ai")
CONFIG_PATH = Path.home() / ".aesona" / "config.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
# Recognized as images for classification but unsupported by the API — we
# detect them so we can give a clear "convert first" error instead of a
# generic "unknown type".
UNSUPPORTED_IMAGE_EXTS = {".heic", ".heif", ".tiff", ".tif", ".bmp", ".avif"}
TEXT_BLOB_EXTS = {".txt", ".md", ".markdown", ".csv", ".log", ".json"}

# Palette: terminal-adaptive. Uses Rich style modifiers (bold/dim/named colors)
# instead of fixed hex codes so the CLI reads cleanly on both dark and light
# themes. Bold gets brighter on dark and darker on light; named colors like
# "green" map to the user's configured palette.
ACCENT = "bold"     # focus, emphasis, primary type — bold, default foreground
ACCENT_DIM = "dim"  # borders, hints, dim icons — dim default foreground
INK = ""            # body text — pure default foreground
INK_DIM = "dim"     # secondary text, metadata — dim default foreground
WARN = "yellow"     # building, partial failures
DANGER = "red"      # failed, delete
OK = "green"        # ready, success

console = Console(
    highlight=False,
    theme=Theme(
        {
            # Override Rich's bright-cyan/magenta prompt accents (unreadable on
            # light terminals) with adaptive modifiers that work on any theme.
            "prompt": "",
            "prompt.choices": "bold",
            "prompt.default": "dim",
            "prompt.invalid": "red",
            "prompt.invalid.choice": "red",
        }
    ),
)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@dataclass
class CliConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: Optional[str] = None
    last_aesona_id: Optional[str] = None
    # Update-check cache: last time we asked GitHub for the latest version,
    # and the version string we got back. Refreshed every 24h.
    update_check_at: float = 0.0
    update_check_latest: Optional[str] = None

    @classmethod
    def load(cls) -> "CliConfig":
        if not CONFIG_PATH.exists():
            return cls()
        try:
            data = json.loads(CONFIG_PATH.read_text())
            return cls(
                base_url=data.get("base_url", DEFAULT_BASE_URL),
                api_key=data.get("api_key"),
                last_aesona_id=data.get("last_aesona_id"),
                update_check_at=data.get("update_check_at", 0.0),
                update_check_latest=data.get("update_check_latest"),
            )
        except (json.JSONDecodeError, OSError):
            return cls()

    def save(self) -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps(
                {
                    "base_url": self.base_url,
                    "api_key": self.api_key,
                    "last_aesona_id": self.last_aesona_id,
                    "update_check_at": self.update_check_at,
                    "update_check_latest": self.update_check_latest,
                },
                indent=2,
            )
        )
        try:
            CONFIG_PATH.chmod(0o600)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Session: HTTP + transcripts
# --------------------------------------------------------------------------- #


@dataclass
class Session:
    config: CliConfig
    transcripts: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    _client: Optional[httpx.Client] = None

    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.config.base_url,
                timeout=httpx.Timeout(60.0, connect=10.0),
                headers={"User-Agent": f"aesona-cli/{__version__}"},
            )
        return self._client

    def headers(self) -> dict[str, str]:
        h: dict[str, str] = {}
        if self.config.api_key:
            h["X-API-Key"] = self.config.api_key
        return h

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #


class ApiError(RuntimeError):
    def __init__(self, status: int, body: Any):
        self.status = status
        self.body = body
        detail = body.get("detail") if isinstance(body, dict) else str(body)
        title = body.get("title") if isinstance(body, dict) else ""
        super().__init__(f"HTTP {status}: {title} — {detail}".strip(" —"))


def _request(
    session: Session,
    method: str,
    path: str,
    *,
    json_body: Any = None,
    params: Optional[dict[str, Any]] = None,
    extra_headers: Optional[dict[str, str]] = None,
) -> Any:
    headers = session.headers()
    if extra_headers:
        headers.update(extra_headers)
    try:
        resp = session.client().request(
            method,
            path,
            json=json_body,
            params=params,
            headers=headers,
        )
    except httpx.HTTPError as exc:
        raise ApiError(0, {"detail": f"network error: {exc}"}) from exc

    if resp.status_code >= 400:
        try:
            body = resp.json()
        except ValueError:
            body = {"detail": resp.text or "(no body)"}
        raise ApiError(resp.status_code, body)

    if not resp.content:
        return None
    try:
        return resp.json()
    except ValueError:
        return resp.text


# --------------------------------------------------------------------------- #
# Visual primitives
# --------------------------------------------------------------------------- #


def clear() -> None:
    console.clear()


def render_rich_to_ansi(renderable: Any, width: int) -> str:
    """Render a Rich renderable into ANSI-escaped text (for prompt_toolkit)."""
    buf = io.StringIO()
    c = Console(
        file=buf,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
        soft_wrap=False,
    )
    c.print(renderable, end="")
    return buf.getvalue()


def banner_renderable() -> Group:
    """The AESONA wordmark, shown only on first paint."""
    big = Text.assemble(
        ("█▀█ ", f"bold {ACCENT}"), ("█▀▀ ", f"bold {ACCENT}"), ("█▀ ", f"bold {ACCENT}"),
        ("█▀█ ", f"bold {ACCENT}"), ("█▄░█ ", f"bold {ACCENT}"), ("█▀█", f"bold {ACCENT}"),
        ("\n", ""),
        ("█▀█ ", f"bold {ACCENT}"), ("██▄ ", f"bold {ACCENT}"), ("▄█ ", f"bold {ACCENT}"),
        ("█▄█ ", f"bold {ACCENT}"), ("█░▀█ ", f"bold {ACCENT}"), ("█▀█", f"bold {ACCENT}"),
    )
    return Group(Align.center(big))


def status_bar(session: Session) -> Optional[Text]:
    """Minimal status line: only what's actionable — key state and current aesona.

    Returns None when there's nothing to say (no key set, no current aesona),
    so the header collapses cleanly on first runs.
    """
    cfg = session.config
    parts: list[tuple[str, str]] = []
    if cfg.api_key:
        suffix = cfg.api_key[-4:] if len(cfg.api_key) >= 4 else cfg.api_key
        parts.append((f"●●●● {suffix}", INK_DIM))
    else:
        parts.append(("no key", DANGER))
    if cfg.last_aesona_id:
        parts.append((cfg.last_aesona_id, INK))
    out = Text()
    for i, (txt, style) in enumerate(parts):
        if i:
            out.append("   ·   ", style=INK_DIM)
        out.append(txt, style=style)
    return out


def breadcrumb(path: Sequence[str]) -> Text:
    """home / settings / api key — accent on the last segment."""
    out = Text()
    for i, seg in enumerate(path):
        if i:
            out.append("  /  ", style=INK_DIM)
        out.append(seg, style=f"bold {ACCENT}" if i == len(path) - 1 else INK_DIM)
    return out


def header(session: Session, crumbs: Sequence[str]) -> None:
    clear()
    crumb = breadcrumb(crumbs)
    status = status_bar(session)
    if status is None:
        console.print(crumb)
    else:
        line = Table.grid(expand=True)
        line.add_column(justify="left", ratio=1)
        line.add_column(justify="right", ratio=1)
        line.add_row(crumb, status)
        console.print(line)
    console.print()


def pause(msg: str = "press enter") -> None:
    console.print()
    console.input(Text(f"  {msg}  ", style=INK_DIM).markup)


def _friendly_hint(status: int, detail: str) -> Optional[str]:
    """Map common HTTP failures into something a user can act on."""
    if status == 0:
        return "Looks like a network problem — check your connection and try again."
    if status == 401:
        return "Your API key is missing or invalid. Open Settings → Set API key, or get a fresh one from the console."
    if status == 403:
        return "Your key is valid but isn't allowed to do that."
    if status == 404 and "aesona" in detail.lower():
        return "That aesona ID isn't on your account. Use ‘List aesonas’ to see what's there."
    if status == 404:
        return "Nothing at that URL. The CLI may be talking to the wrong base URL — check Settings → Set base URL."
    if status == 409:
        return "Conflict — usually means the aesona isn't ready yet, or you reused an external_id."
    if status == 422:
        return "The request didn't validate. The detail above explains which field tripped."
    if status == 429:
        return "Rate-limited. Wait a minute and try again."
    if 500 <= status < 600:
        return "The server hit an error. Not your fault — try again, and if it persists let us know."
    return None


def print_error(exc: Exception) -> None:
    if isinstance(exc, ApiError):
        body = exc.body if isinstance(exc.body, dict) else {"detail": str(exc.body)}
        title = body.get("title") or "error"
        detail = body.get("detail") or ""
        hint = _friendly_hint(exc.status, detail)
        text = Text()
        text.append(f"{title}\n", style=f"bold {DANGER}")
        text.append(detail, style=INK)
        if hint:
            text.append("\n\n")
            text.append(hint, style=INK_DIM)
        status_label = f"HTTP {exc.status}" if exc.status else "network"
        console.print(Panel(text, title=status_label, title_align="left", border_style=DANGER, box=ROUNDED))
    else:
        console.print(Panel(Text(str(exc), style=INK), title="error", title_align="left", border_style=DANGER, box=ROUNDED))


def empty_state(title: str, message: str, hint: Optional[str] = None) -> None:
    """Render a friendly empty-state card. Use when an API call succeeds but
    returns nothing — e.g. ‘no aesonas yet’."""
    body = Text()
    body.append(title, style=ACCENT)
    body.append("\n\n")
    body.append(message, style=INK)
    if hint:
        body.append("\n\n")
        body.append(hint, style=INK_DIM)
    console.print(Panel(body, border_style=ACCENT_DIM, box=ROUNDED, padding=(1, 2)))


# --------------------------------------------------------------------------- #
# Arrow-key picker (prompt_toolkit)
# --------------------------------------------------------------------------- #


@dataclass
class PickOption:
    key: str  # action key returned when selected
    label: str  # plain text label
    hint: str = ""  # subtle right-aligned hint
    icon: str = "·"  # one-glyph icon

    @classmethod
    def normalize(cls, raw: Any) -> "PickOption":
        if isinstance(raw, PickOption):
            return raw
        if isinstance(raw, tuple):
            if len(raw) == 2:
                return cls(key=raw[0], label=raw[1])
            if len(raw) == 3:
                return cls(key=raw[0], label=raw[1], hint=raw[2])
            if len(raw) == 4:
                return cls(key=raw[0], label=raw[1], hint=raw[2], icon=raw[3])
        raise TypeError(f"cannot normalize {raw!r} to PickOption")


def _picker_table(options: list[PickOption], focused: int) -> Table:
    """Render the menu rows. Hint only on the focused row to keep noise down."""
    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(no_wrap=True, width=2)  # cursor
    t.add_column(ratio=1)  # label
    t.add_column(no_wrap=True, justify="right", style=INK_DIM)  # hint
    for i, opt in enumerate(options):
        is_focused = i == focused
        cursor = Text("›", style=f"bold {ACCENT}") if is_focused else Text(" ")
        label = Text(
            opt.label,
            style=f"bold {ACCENT}" if is_focused else INK_DIM,
        )
        hint = Text(opt.hint if is_focused else "", style=INK_DIM)
        t.add_row(cursor, label, hint)
    return t


def _picker_footer() -> Text:
    """Help row at the bottom of every menu — kept whisper-quiet."""
    return Text("↑↓ move   ⏎ select   esc back   q quit", style=INK_DIM)


def arrow_pick(
    title: str,
    options: Sequence[Any],
    *,
    allow_back: bool = True,
    initial: int = 0,
) -> str:
    """Render an arrow-key navigable menu and return the chosen option key.

    Returns "back" if the user pressed Esc/q-as-back (or always returns from a
    valid item key). Quitting the process (Ctrl-C, Ctrl-D, "q") raises
    SystemExit so the top-level loop unwinds.
    """
    opts = [PickOption.normalize(o) for o in options]
    state = {"focused": max(0, min(initial, len(opts) - 1)), "choice": None}

    kb = KeyBindings()

    @kb.add("up")
    @kb.add("k")
    def _up(event):
        state["focused"] = (state["focused"] - 1) % len(opts)

    @kb.add("down")
    @kb.add("j")
    def _down(event):
        state["focused"] = (state["focused"] + 1) % len(opts)

    @kb.add("home")
    @kb.add("g", "g")
    def _top(event):
        state["focused"] = 0

    @kb.add("end")
    @kb.add("G")
    def _bot(event):
        state["focused"] = len(opts) - 1

    @kb.add("enter")
    @kb.add(" ")
    def _enter(event):
        state["choice"] = opts[state["focused"]].key
        event.app.exit()

    @kb.add("escape", eager=True)
    def _esc(event):
        if allow_back:
            state["choice"] = "back"
            event.app.exit()

    @kb.add("q")
    def _q(event):
        # Quit only when at top-level (no back); otherwise treat as back.
        if allow_back:
            state["choice"] = "back"
        else:
            state["choice"] = "__quit__"
        event.app.exit()

    @kb.add("c-c")
    @kb.add("c-d")
    def _interrupt(event):
        state["choice"] = "__quit__"
        event.app.exit()

    for i in range(min(9, len(opts))):
        digit = str(i + 1)

        @kb.add(digit)
        def _jump(event, _i=i):
            state["focused"] = _i
            state["choice"] = opts[_i].key
            event.app.exit()

    def _render() -> ANSI:
        width = console.size.width
        title_text = Text(title, style=INK_DIM)
        body = Group(
            title_text,
            Text(""),
            _picker_table(opts, state["focused"]),
            Text(""),
            _picker_footer(),
        )
        return ANSI(render_rich_to_ansi(body, width))

    layout = Layout(
        HSplit([
            Window(content=FormattedTextControl(_render), always_hide_cursor=True),
        ])
    )
    app = Application(
        layout=layout,
        key_bindings=kb,
        full_screen=False,
        color_depth=ColorDepth.TRUE_COLOR,
        mouse_support=False,
    )
    app.run()
    choice = state["choice"]
    if choice == "__quit__":
        raise SystemExit(0)
    if choice is None:
        return "back" if allow_back else opts[state["focused"]].key
    return choice


# --------------------------------------------------------------------------- #
# Local file ingestion
# --------------------------------------------------------------------------- #


def _normalize_path_chunk(s: str) -> str:
    """Clean up a single path entry.

    Handles macOS drag-and-drop quirks: surrounding quotes, backslash-escaped
    spaces and other shell-special characters. Also trims whitespace.
    """
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    # Drag-and-drop escapes from Terminal.app / iTerm
    for esc, plain in [
        ("\\ ", " "),
        ("\\(", "("),
        ("\\)", ")"),
        ("\\&", "&"),
        ("\\'", "'"),
        ('\\"', '"'),
        ("\\[", "["),
        ("\\]", "]"),
    ]:
        s = s.replace(esc, plain)
    return s


def expand_paths(raw: str) -> tuple[list[Path], list[str]]:
    """Resolve a user-typed path expression into concrete file paths.

    Splits on commas and newlines (never on plain spaces, so paths with
    spaces work). Strips shell quoting / escaping. Returns the file list
    plus a list of unresolved chunks so the UI can show what didn't match.
    """
    out: list[Path] = []
    seen: set[Path] = set()
    unresolved: list[str] = []
    import re as _re
    chunks = [_normalize_path_chunk(c) for c in _re.split(r"[,\n]", raw)]
    chunks = [c for c in chunks if c]
    for chunk in chunks:
        expanded = os.path.expanduser(chunk)
        if os.path.exists(expanded):
            p = Path(expanded)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and not child.name.startswith(".") and child not in seen:
                        out.append(child)
                        seen.add(child)
            else:
                if p not in seen:
                    out.append(p)
                    seen.add(p)
            continue
        matches = sorted(Path(m) for m in glob.glob(expanded, recursive=True))
        if not matches:
            unresolved.append(chunk)
            continue
        for m in matches:
            if m.is_file() and m not in seen:
                out.append(m)
                seen.add(m)
    return out, unresolved


def classify_file(p: Path) -> str:
    ext = p.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in UNSUPPORTED_IMAGE_EXTS:
        return "unsupported_image"
    if ext in TEXT_BLOB_EXTS:
        return "text_blob"
    mt, _ = mimetypes.guess_type(str(p))
    if mt:
        if mt.startswith("image/"):
            return "image"
        if mt.startswith("text/"):
            return "text_blob"
    return "unknown"


def encode_image(p: Path) -> dict[str, Any]:
    ext = p.suffix.lower()
    media_type_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_type_map.get(ext)
    if media_type is None:
        guess, _ = mimetypes.guess_type(str(p))
        if guess in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
            media_type = guess
        else:
            raise ValueError(f"{p.name}: unsupported image type ({ext or 'no extension'})")
    raw = p.read_bytes()
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError(f"{p.name}: image is {len(raw) / 1e6:.1f}MB (max 10MB)")
    return {
        "type": "base64",
        "data": base64.b64encode(raw).decode("ascii"),
        "media_type": media_type,
    }


def load_text_blob(p: Path) -> dict[str, Any]:
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValueError(f"{p.name}: cannot read ({exc})") from exc
    if not content.strip():
        raise ValueError(f"{p.name}: empty file")
    return {
        "name": p.name,
        "content": content[:5_000_000],
        "source": "cli",
    }


@dataclass
class DataBundle:
    images: list[dict[str, Any]] = field(default_factory=list)
    image_labels: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    text_blobs: list[dict[str, Any]] = field(default_factory=list)
    text_blob_labels: list[str] = field(default_factory=list)

    def summary(self) -> Text:
        light = len(self.images) + len(self.text)
        t = Text()
        t.append(f"{len(self.images)}", style=f"bold {ACCENT}")
        t.append(" images   ", style=INK_DIM)
        t.append(f"{len(self.text)}", style=f"bold {ACCENT}")
        t.append(" snippets   ", style=INK_DIM)
        t.append(f"{len(self.text_blobs)}", style=f"bold {ACCENT}")
        t.append(" blobs", style=INK_DIM)
        t.append(f"    light {light}/30 · blobs {len(self.text_blobs)}/20", style=INK_DIM)
        return t

    def empty(self) -> bool:
        return not (self.images or self.text or self.text_blobs)

    def to_payload(self, include_external_id: Optional[str] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "images": self.images,
            "text": self.text,
            "text_blobs": self.text_blobs,
        }
        if include_external_id:
            payload["external_id"] = include_external_id
        return payload


def show_bundle(bundle: DataBundle) -> None:
    if bundle.empty():
        console.print(Text("  nothing added yet", style=INK_DIM))
        return
    t = Table.grid(padding=(0, 2))
    t.add_column(style=INK_DIM, no_wrap=True)
    t.add_column()
    if bundle.images:
        t.add_row(Text("images", style=f"bold {ACCENT}"), Text(""))
        for lbl in bundle.image_labels:
            t.add_row("", Text(lbl, style=INK))
    if bundle.text:
        t.add_row(Text("text", style=f"bold {ACCENT}"), Text(""))
        for x in bundle.text:
            preview = x if len(x) <= 80 else x[:77] + "..."
            t.add_row("", Text(preview, style=INK))
    if bundle.text_blobs:
        t.add_row(Text("blobs", style=f"bold {ACCENT}"), Text(""))
        for lbl in bundle.text_blob_labels:
            t.add_row("", Text(lbl, style=INK))
    console.print(t)


def add_files_to_bundle(bundle: DataBundle, paths: list[Path]) -> None:
    added_images = 0
    added_blobs = 0
    skipped: list[str] = []
    for p in paths:
        kind = classify_file(p)
        if kind == "image":
            try:
                bundle.images.append(encode_image(p))
                bundle.image_labels.append(f"{p.name}  ({p.stat().st_size / 1024:.0f} KB)")
                added_images += 1
            except (ValueError, OSError) as exc:
                skipped.append(f"{p.name}: {exc}")
        elif kind == "text_blob":
            try:
                bundle.text_blobs.append(load_text_blob(p))
                size_kb = p.stat().st_size / 1024
                bundle.text_blob_labels.append(f"{p.name}  ({size_kb:.0f} KB)")
                added_blobs += 1
            except ValueError as exc:
                skipped.append(str(exc))
        elif kind == "unsupported_image":
            skipped.append(
                f"{p.name}: {p.suffix.lstrip('.').upper()} not supported — export as JPG or PNG first"
            )
        else:
            skipped.append(f"{p.name}: unknown type ({p.suffix or 'no extension'})")
    summary = Text()
    summary.append(f"+{added_images}", style=f"bold {OK}")
    summary.append(" images   ", style=INK_DIM)
    summary.append(f"+{added_blobs}", style=f"bold {OK}")
    summary.append(" blobs", style=INK_DIM)
    if skipped:
        summary.append(f"   {len(skipped)} skipped", style=f"bold {WARN}")
    console.print(summary)
    for s in skipped:
        console.print(Text(f"  · {s}", style=WARN))


def build_bundle(session: Session, crumbs: Sequence[str], allow_external_id: bool) -> Optional[tuple[DataBundle, Optional[str]]]:
    bundle = DataBundle()
    external_id: Optional[str] = None
    while True:
        header(session, crumbs)
        console.print(bundle.summary())
        console.print()
        show_bundle(bundle)
        if allow_external_id:
            console.print()
            console.print(Text.assemble(("  external_id  ", INK_DIM), (external_id or "(unset)", ACCENT if external_id else INK_DIM)))
        console.print()
        opts: list[PickOption] = [
            PickOption("files", "Add local files", "images, .txt, .md, dirs", "📁"),
            PickOption("text", "Add text snippet", "one-liner", "✎"),
            PickOption("url", "Add image URL", "https://…", "↗"),
        ]
        if not bundle.empty():
            opts.append(PickOption("clear", "Clear payload", "", "⌫"))
        if allow_external_id:
            opts.append(PickOption("ext", "Set external_id", "your own ID", "#"))
        opts.append(PickOption("submit", "Submit", "ship it", "▶"))

        action = arrow_pick("compose", opts)
        if action == "back":
            if bundle.empty() or Confirm.ask(Text("  discard payload?", style=WARN).markup, default=False):
                return None
            continue
        if action == "files":
            console.print(Text("  tip: you can drag files in. multiple? separate with commas or newlines.", style=INK_DIM))
            raw = Prompt.ask(Text("  paths", style=ACCENT).markup, default="")
            if not raw.strip():
                continue
            paths, unresolved = expand_paths(raw)
            if unresolved:
                console.print(Text("  couldn't resolve:", style=WARN))
                for u in unresolved:
                    console.print(Text(f"    · {u}", style=WARN))
            if not paths:
                pause()
                continue
            console.print(Text(f"  found {len(paths)} file(s):", style=INK_DIM))
            for p in paths[:10]:
                console.print(Text(f"    · {p}", style=INK))
            if len(paths) > 10:
                console.print(Text(f"    …and {len(paths) - 10} more", style=INK_DIM))
            if not Confirm.ask(Text("  add these?", style=ACCENT).markup, default=True):
                continue
            add_files_to_bundle(bundle, paths)
            pause()
        elif action == "text":
            t = Prompt.ask(Text("  text", style=ACCENT).markup).strip()
            if t:
                bundle.text.append(t)
        elif action == "url":
            url = Prompt.ask(Text("  image URL", style=ACCENT).markup).strip()
            if url:
                if not url.startswith(("http://", "https://")):
                    console.print(Text("  URL must start with http(s)://", style=DANGER))
                    pause()
                    continue
                bundle.images.append({"type": "url", "url": url})
                bundle.image_labels.append(f"(url) {url}")
        elif action == "clear":
            if Confirm.ask(Text("  clear everything?", style=WARN).markup, default=False):
                bundle = DataBundle()
        elif action == "ext":
            external_id = Prompt.ask(Text("  external_id (your own ID)", style=ACCENT).markup, default=external_id or "")
            external_id = external_id.strip() or None
        elif action == "submit":
            if bundle.empty():
                console.print(Text("  payload is empty", style=DANGER))
                pause()
                continue
            light = len(bundle.images) + len(bundle.text)
            if light > 30:
                console.print(Text(f"  too many light items ({light}/30 max)", style=DANGER))
                pause()
                continue
            if len(bundle.text_blobs) > 20:
                console.print(Text(f"  too many text blobs ({len(bundle.text_blobs)}/20 max)", style=DANGER))
                pause()
                continue
            return bundle, external_id


# --------------------------------------------------------------------------- #
# Action handlers
# --------------------------------------------------------------------------- #


def require_key(session: Session) -> bool:
    if not session.config.api_key:
        empty_state(
            "Need an API key first",
            "This action talks to the Aesona API, which requires authentication.",
            "Get a key from the console at https://aesona.ai, then go to Settings → Set API key.",
        )
        pause()
        return False
    return True


def action_health(session: Session) -> None:
    header(session, ["home", "settings", "health"])
    try:
        body = _request(session, "GET", "/v1/health")
        console.print(Text.assemble(("  status  ", INK_DIM), (str(body.get("status", "?")), f"bold {OK}")))
    except ApiError as exc:
        print_error(exc)
    pause()


def _status_style(status: str) -> str:
    return {
        "ready": OK,
        "completed": OK,
        "building": WARN,
        "processing": WARN,
        "pending": ACCENT,
        "queued": ACCENT,
        "failed": DANGER,
        "cancelled": INK_DIM,
    }.get(status, INK)


def action_list_aesonas(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "list"])
    try:
        body = _request(session, "GET", "/v1/aesonas", params={"limit": 50})
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    items = body.get("data", []) if isinstance(body, dict) else []
    if not items:
        empty_state(
            "No aesonas yet",
            "You haven't created an aesona on this account.",
            "Go back to the home menu and pick ‘Create aesona’ — give it a handful of images or text and it'll build a persona for you.",
        )
        pause()
        return

    t = Table(box=ROUNDED, border_style=ACCENT_DIM, header_style=f"bold {ACCENT}", expand=True)
    t.add_column("#", justify="right", style=INK_DIM, width=3)
    t.add_column("id", style=ACCENT)
    t.add_column("external_id", style=INK)
    t.add_column("status")
    t.add_column("imgs", justify="right", style=INK_DIM)
    t.add_column("text", justify="right", style=INK_DIM)
    t.add_column("created", style=INK_DIM)
    for i, a in enumerate(items, start=1):
        status = a.get("status", "")
        t.add_row(
            str(i),
            a["id"],
            a.get("external_id") or Text("—", style=INK_DIM),
            Text(status, style=f"bold {_status_style(status)}"),
            str(a.get("image_count", 0)),
            str(a.get("text_count", 0)),
            (a.get("created_at") or "")[:19].replace("T", " "),
        )
    console.print(t)
    console.print()
    console.print(Text("  row # to set current, enter to skip", style=INK_DIM))
    raw = Prompt.ask(Text("  >", style=ACCENT).markup, default="").strip()
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(items):
            session.config.last_aesona_id = items[idx]["id"]
            session.config.save()
            console.print(Text(f"  current → {items[idx]['id']}", style=OK))
    pause()


def action_get_aesona(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "get details"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    try:
        body = _request(session, "GET", f"/v1/aesonas/{aid}")
    except ApiError as exc:
        print_error(exc)
        pause()
        return

    status = body.get("status", "?")
    t = Table.grid(padding=(0, 2))
    t.add_column(style=INK_DIM, no_wrap=True, width=14)
    t.add_column()
    t.add_row("id", Text(body["id"], style=ACCENT))
    t.add_row("external_id", Text(body.get("external_id") or "—", style=INK))
    t.add_row("status", Text(status, style=f"bold {_status_style(status)}"))
    t.add_row("images", Text(str(body.get("image_count", 0)), style=INK))
    t.add_row("text", Text(str(body.get("text_count", 0)), style=INK))
    t.add_row("created", Text((body.get("created_at") or "")[:19].replace("T", " "), style=INK_DIM))
    t.add_row("updated", Text((body.get("updated_at") or "")[:19].replace("T", " "), style=INK_DIM))
    if body.get("error_message"):
        t.add_row("error", Text(body["error_message"], style=DANGER))
    warnings = body.get("warnings") or []
    if warnings:
        warn_lines: list[Text] = []
        for w in warnings:
            warn_lines.append(Text.assemble(
                ("· ", WARN),
                (w.get("url") or w.get("data_id"), INK),
                ("  ", ""),
                (w.get("reason", ""), INK_DIM),
            ))
        t.add_row("warnings", Group(*warn_lines))
    console.print(Panel(t, title=body["id"], title_align="left", border_style=ACCENT_DIM, box=ROUNDED, padding=(1, 2)))
    pause()


def ask_aesona_id(session: Session) -> Optional[str]:
    default = session.config.last_aesona_id or ""
    aid = Prompt.ask(Text("  aesona_id", style=ACCENT).markup, default=default).strip()
    if not aid:
        return None
    if not aid.startswith("aes_"):
        console.print(Text("  aesona_id must start with 'aes_'", style=DANGER))
        pause()
        return None
    session.config.last_aesona_id = aid
    session.config.save()
    return aid


def action_create(session: Session) -> None:
    if not require_key(session):
        return
    result = build_bundle(session, ["home", "aesonas", "create"], allow_external_id=True)
    if result is None:
        return
    bundle, external_id = result
    idem_key = uuid.uuid4().hex
    try:
        with console.status(Text("creating aesona…", style=ACCENT)):
            body = _request(
                session,
                "POST",
                "/v1/aesonas",
                json_body=bundle.to_payload(include_external_id=external_id),
                extra_headers={"Idempotency-Key": idem_key},
            )
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    aid = body["id"]
    session.config.last_aesona_id = aid
    session.config.save()

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=INK_DIM, no_wrap=True, width=10)
    grid.add_column()
    grid.add_row("id", Text(aid, style=ACCENT))
    grid.add_row("job", Text(str(body.get("job_id", "?")), style=INK))
    grid.add_row("status", Text(str(body.get("status", "?")), style=f"bold {_status_style(body.get('status', ''))}"))
    console.print(Panel(grid, title="created", title_align="left", border_style=OK, box=ROUNDED, padding=(1, 2)))
    if Confirm.ask(Text("  watch the build?", style=ACCENT).markup, default=True):
        watch_build(session, aid)
    else:
        pause()


def action_add_data(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "add data"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    result = build_bundle(session, ["home", "aesonas", "add data", aid], allow_external_id=False)
    if result is None:
        return
    bundle, _ = result
    idem_key = uuid.uuid4().hex
    try:
        with console.status(Text("adding data…", style=ACCENT)):
            body = _request(
                session,
                "POST",
                f"/v1/aesonas/{aid}/data",
                json_body=bundle.to_payload(),
                extra_headers={"Idempotency-Key": idem_key},
            )
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    console.print(Panel(
        Text.assemble(
            ("job  ", INK_DIM), (str(body.get("job_id", "?")), ACCENT), ("\n", ""),
            ("status  ", INK_DIM), (str(body.get("status", "?")), f"bold {_status_style(body.get('status', ''))}"),
        ),
        title="accepted",
        title_align="left",
        border_style=OK,
        box=ROUNDED,
        padding=(1, 2),
    ))
    if Confirm.ask(Text("  watch the build?", style=ACCENT).markup, default=True):
        watch_build(session, aid)
    else:
        pause()


def watch_build(session: Session, aid: str) -> None:
    header(session, ["home", "aesonas", aid, "watching"])
    start = time.time()
    spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def render(spin: str, body: dict[str, Any]) -> Panel:
        status = body.get("status", "?")
        elapsed = int(time.time() - start)
        line = Text()
        line.append(spin + "  ", style=ACCENT)
        line.append("status  ", style=INK_DIM)
        line.append(status, style=f"bold {_status_style(status)}")
        line.append("    images  ", style=INK_DIM)
        line.append(str(body.get("image_count", 0)), style=INK)
        line.append("    text  ", style=INK_DIM)
        line.append(str(body.get("text_count", 0)), style=INK)
        line.append("    ", style=INK_DIM)
        line.append(f"{elapsed}s", style=INK_DIM)
        return Panel(line, title=aid, title_align="left", border_style=ACCENT_DIM, box=ROUNDED, padding=(0, 2))

    last_body: dict[str, Any] = {}
    try:
        with Live(render("⠋", {}), console=console, refresh_per_second=10) as live:
            i = 0
            while True:
                try:
                    body = _request(session, "GET", f"/v1/aesonas/{aid}")
                    last_body = body
                except ApiError as exc:
                    live.stop()
                    print_error(exc)
                    pause()
                    return
                status = body.get("status", "?")
                live.update(render(spinner_frames[i % len(spinner_frames)], body))
                i += 1
                if status in ("ready", "failed"):
                    break
                # 10 micro-ticks of 200ms so the spinner stays smooth while we wait
                for _ in range(10):
                    time.sleep(0.2)
    except KeyboardInterrupt:
        console.print(Text("  stopped watching — build continues server-side", style=WARN))
        pause()
        return

    status = last_body.get("status", "?")
    if status == "ready":
        warnings = last_body.get("warnings") or []
        body_text = Text("aesona is ready", style=f"bold {OK}")
        if warnings:
            body_text.append(f"\n\n{len(warnings)} partial-failure warning(s):", style=WARN)
            for w in warnings:
                body_text.append(f"\n  · {w.get('url') or w.get('data_id')} — {w.get('reason')}", style=INK_DIM)
        console.print(Panel(body_text, title="✓ ready", title_align="left", border_style=OK, box=ROUNDED, padding=(1, 2)))
    else:
        msg = last_body.get("error_message") or "(no detail)"
        console.print(Panel(
            Text.assemble(("build failed\n\n", f"bold {DANGER}"), (msg, INK)),
            title="✗ failed",
            title_align="left",
            border_style=DANGER,
            box=ROUNDED,
            padding=(1, 2),
        ))
    pause()


def action_list_jobs(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "jobs"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    try:
        body = _request(session, "GET", f"/v1/aesonas/{aid}/jobs", params={"limit": 20})
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    items = body.get("data", [])
    if not items:
        empty_state(
            "No jobs for this aesona",
            f"{aid} hasn't run any build or add jobs yet.",
            "Jobs appear here once you create an aesona or add data to it.",
        )
        pause()
        return
    t = Table(box=ROUNDED, border_style=ACCENT_DIM, header_style=f"bold {ACCENT}", title=f"jobs · {aid}", title_style=ACCENT)
    t.add_column("job_id", style=INK)
    t.add_column("type", style=INK_DIM)
    t.add_column("status")
    t.add_column("imgs", justify="right", style=INK_DIM)
    t.add_column("text", justify="right", style=INK_DIM)
    t.add_column("created", style=INK_DIM)
    t.add_column("completed", style=INK_DIM)
    for j in items:
        status = j.get("status", "")
        t.add_row(
            j["id"],
            j.get("type", ""),
            Text(status, style=f"bold {_status_style(status)}"),
            str(j.get("image_count", 0)),
            str(j.get("text_count", 0)),
            (j.get("created_at") or "")[:19].replace("T", " "),
            (j.get("completed_at") or "")[:19].replace("T", " ") if j.get("completed_at") else "—",
        )
    console.print(t)
    pause()


def _render_message(role: str, msg: str) -> Panel:
    if role == "user":
        return Panel(
            Text(msg, style=INK),
            title=Text("you", style=f"bold {INK_DIM}"),
            title_align="right",
            border_style=ACCENT_DIM,
            box=ROUNDED,
            padding=(0, 2),
        )
    return Panel(
        Text(msg, style=INK),
        title=Text("aesona", style=f"bold {ACCENT}"),
        title_align="left",
        border_style=ACCENT,
        box=ROUNDED,
        padding=(0, 2),
    )


def action_infer(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "chat"])
    aid = ask_aesona_id(session)
    if not aid:
        return

    try:
        info = _request(session, "GET", f"/v1/aesonas/{aid}")
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    if info.get("status") != "ready":
        console.print(Panel(
            Text(f"aesona is {info.get('status')!r} — needs to be ready to chat", style=WARN),
            border_style=WARN,
            box=ROUNDED,
            padding=(0, 2),
        ))
        pause()
        return

    transcript = session.transcripts.setdefault(aid, [])

    def repaint() -> None:
        header(session, ["home", "chat", aid])
        console.print(Panel(
            Text.assemble(
                ("chatting with ", INK_DIM), (aid, f"bold {ACCENT}"), ("\n", ""),
                ("/back", ACCENT), (" leave   ", INK_DIM),
                ("/clear", ACCENT), (" wipe transcript", INK_DIM),
            ),
            border_style=ACCENT_DIM,
            box=ROUNDED,
            padding=(0, 2),
        ))
        console.print()
        for role, msg in transcript:
            console.print(_render_message(role, msg))
            console.print()

    repaint()
    while True:
        try:
            query = Prompt.ask(Text("  you", style=f"bold {ACCENT}").markup).strip()
        except (KeyboardInterrupt, EOFError):
            console.print()
            return
        if not query:
            continue
        if query in ("/back", "/exit", "/quit"):
            return
        if query == "/clear":
            transcript.clear()
            session.transcripts[aid] = transcript
            repaint()
            continue
        transcript.append(("user", query))
        try:
            with console.status(Text("thinking…", style=ACCENT)):
                body = _request(
                    session,
                    "POST",
                    f"/v1/aesonas/{aid}/infer",
                    json_body={"query": query},
                )
        except ApiError as exc:
            print_error(exc)
            continue
        answer = body.get("response", "")
        usage = body.get("usage", {})
        conf = body.get("confidence")
        transcript.append(("aesona", answer))
        console.print()
        console.print(_render_message("aesona", answer))
        meta = Text()
        meta.append("  tokens  ", style=INK_DIM)
        meta.append(f"{usage.get('input_tokens', 0)}→{usage.get('output_tokens', 0)}", style=INK)
        if isinstance(conf, (int, float)):
            meta.append("    confidence  ", style=INK_DIM)
            meta.append(f"{conf:.2f}", style=INK)
        console.print(meta)
        console.print()


def action_generate_image(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "images", "generate"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    prompt_text = Prompt.ask(Text("  prompt", style=ACCENT).markup).strip()
    if not prompt_text:
        return
    n = IntPrompt.ask(Text("  count (1-4)", style=ACCENT).markup, default=1)

    ratio_pick = arrow_pick(
        "aspect ratio",
        [
            PickOption("1:1", "1:1 square", "", "□"),
            PickOption("16:9", "16:9 landscape", "wide", "▭"),
            PickOption("9:16", "9:16 portrait", "tall", "▯"),
            PickOption("4:3", "4:3 classic", "", "▢"),
            PickOption("3:4", "3:4 classic portrait", "", "▢"),
        ],
    )
    if ratio_pick == "back":
        return

    try:
        with console.status(Text("generating image(s)…", style=ACCENT)):
            body = _request(
                session,
                "POST",
                "/v1/images/generate",
                json_body={
                    "aesona_id": aid,
                    "prompt": prompt_text,
                    "n": max(1, min(4, n)),
                    "aspect_ratio": ratio_pick,
                },
            )
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    images = body.get("images", [])
    header_text = Text()
    header_text.append(f"{len(images)} image(s)", style=f"bold {OK}")
    header_text.append(f"   seed={body.get('seed')}", style=INK_DIM)
    rows: list[Text] = []
    for i, img in enumerate(images, start=1):
        line = Text()
        line.append(f"[{i}]  ", style=INK_DIM)
        line.append(img.get("url", ""), style=ACCENT)
        line.append(f"   {img.get('width')}×{img.get('height')}", style=INK_DIM)
        rows.append(line)
    console.print(Panel(
        Group(header_text, Text(""), *rows),
        title="generated",
        title_align="left",
        border_style=OK,
        box=ROUNDED,
        padding=(1, 2),
    ))
    if images and Confirm.ask(Text("  open first image in browser?", style=ACCENT).markup, default=True):
        webbrowser.open(images[0]["url"])
    pause()


def action_clear_aesona(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "clear"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    if not Confirm.ask(Text(f"  clear all data from {aid}?", style=WARN).markup, default=False):
        return
    try:
        body = _request(session, "POST", f"/v1/aesonas/{aid}/clear")
        console.print(Panel(
            Text.assemble(("status  ", INK_DIM), (str(body.get("status", "?")), f"bold {_status_style(body.get('status', ''))}")),
            title="cleared",
            title_align="left",
            border_style=OK,
            box=ROUNDED,
            padding=(0, 2),
        ))
    except ApiError as exc:
        print_error(exc)
    pause()


def action_delete_aesona(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "aesonas", "delete"])
    aid = ask_aesona_id(session)
    if not aid:
        return
    if not Confirm.ask(Text(f"  permanently delete {aid}?", style=DANGER).markup, default=False):
        return
    console.print(Text(f"  type the ID to confirm:", style=INK_DIM))
    confirm_text = Prompt.ask(Text(f"  >", style=DANGER).markup)
    if confirm_text.strip() != aid:
        console.print(Text("  cancelled (id mismatch)", style=WARN))
        pause()
        return
    try:
        body = _request(session, "DELETE", f"/v1/aesonas/{aid}")
        console.print(Panel(
            Text(json.dumps(body, indent=2, default=str), style=INK),
            title="deleted",
            title_align="left",
            border_style=DANGER,
            box=ROUNDED,
            padding=(1, 2),
        ))
        if session.config.last_aesona_id == aid:
            session.config.last_aesona_id = None
            session.config.save()
    except ApiError as exc:
        print_error(exc)
    pause()


def action_usage(session: Session) -> None:
    if not require_key(session):
        return
    header(session, ["home", "usage"])
    try:
        body = _request(session, "GET", "/v1/usage")
    except ApiError as exc:
        print_error(exc)
        pause()
        return
    totals = body.get("totals", {})
    cards = Columns([
        _usage_card("build", totals.get("build_calls", 0)),
        _usage_card("add", totals.get("add_calls", 0)),
        _usage_card("infer", totals.get("infer_calls", 0)),
        _usage_card("total", totals.get("total_calls", 0), highlight=True),
    ], equal=True, expand=True)
    console.print(cards)
    console.print()
    days = body.get("data", [])
    if days:
        t = Table(box=ROUNDED, border_style=ACCENT_DIM, header_style=f"bold {ACCENT}")
        t.add_column("date", style=INK_DIM)
        t.add_column("build", justify="right", style=INK)
        t.add_column("add", justify="right", style=INK)
        t.add_column("infer", justify="right", style=INK)
        t.add_column("total", justify="right", style=f"bold {ACCENT}")
        for d in days:
            t.add_row(
                d.get("date", ""),
                str(d.get("build_calls", 0)),
                str(d.get("add_calls", 0)),
                str(d.get("infer_calls", 0)),
                str(d.get("total_calls", 0)),
            )
        console.print(t)
    pause()


def _usage_card(label: str, value: int, *, highlight: bool = False) -> Panel:
    big = Text(str(value), style=f"bold {ACCENT if highlight else INK}")
    big.stylize(f"on default", 0, len(big))
    body = Group(Align.center(big), Align.center(Text(label, style=INK_DIM)))
    return Panel(body, border_style=ACCENT if highlight else ACCENT_DIM, box=ROUNDED, padding=(1, 2))


def action_settings(session: Session) -> None:
    while True:
        header(session, ["home", "settings"])
        masked = "—"
        if session.config.api_key:
            k = session.config.api_key
            masked = (k[:7] + "…" + k[-4:]) if len(k) > 12 else k
        opts = [
            PickOption("key", "Set API key", masked, "⚿"),
            PickOption("url", "Set base URL", session.config.base_url, "⛓"),
            PickOption("health", "Health check", "ping /v1/health", "♥"),
            PickOption("forget", "Forget current aesona", session.config.last_aesona_id or "—", "⌫"),
            PickOption("show", "Show config path", str(CONFIG_PATH), "ⓘ"),
        ]
        action = arrow_pick("settings", opts)
        if action == "back":
            return
        if action == "key":
            console.print(Text("  paste your key — it will be visible.", style=INK_DIM))
            entered = Prompt.ask(Text("  API key (sk_live_…)", style=ACCENT).markup).strip()
            if entered:
                session.config.api_key = entered
                session.config.save()
                console.print(Text("  saved", style=OK))
            pause()
        elif action == "url":
            entered = Prompt.ask(Text("  base URL", style=ACCENT).markup, default=session.config.base_url).strip()
            if entered:
                session.config.base_url = entered.rstrip("/")
                session.config.save()
                session.close()
                console.print(Text(f"  base URL → {session.config.base_url}", style=OK))
            pause()
        elif action == "health":
            action_health(session)
        elif action == "forget":
            session.config.last_aesona_id = None
            session.config.save()
            console.print(Text("  forgot current aesona", style=OK))
            pause()
        elif action == "show":
            console.print(Text(f"  config  {CONFIG_PATH}", style=INK))
            pause()


# --------------------------------------------------------------------------- #
# Main menu
# --------------------------------------------------------------------------- #


def main_menu(session: Session) -> None:
    while True:
        header(session, ["home"])
        opts = [
            PickOption("create", "Create aesona", "images, text, files"),
            PickOption("add", "Add data", "extend an existing one"),
            PickOption("watch", "Watch a build", "poll until ready"),
            PickOption("chat", "Chat", "talk to the persona"),
            PickOption("image", "Generate image", "persona-grounded"),
            PickOption("list", "List aesonas", "browse all yours"),
            PickOption("get", "Get details", "id → full record"),
            PickOption("jobs", "List jobs", "build history"),
            PickOption("usage", "Usage", "call counts"),
            PickOption("clear_a", "Clear aesona", "reset to pending"),
            PickOption("delete", "Delete aesona", "permanent"),
            PickOption("settings", "Settings", "key, base URL"),
        ]
        action = arrow_pick("what would you like to do?", opts, allow_back=False)
        if action == "list":
            action_list_aesonas(session)
        elif action == "get":
            action_get_aesona(session)
        elif action == "create":
            action_create(session)
        elif action == "add":
            action_add_data(session)
        elif action == "watch":
            if not require_key(session):
                continue
            header(session, ["home", "watch"])
            aid = ask_aesona_id(session)
            if aid:
                watch_build(session, aid)
        elif action == "jobs":
            action_list_jobs(session)
        elif action == "chat":
            action_infer(session)
        elif action == "image":
            action_generate_image(session)
        elif action == "usage":
            action_usage(session)
        elif action == "clear_a":
            action_clear_aesona(session)
        elif action == "delete":
            action_delete_aesona(session)
        elif action == "settings":
            action_settings(session)


# --------------------------------------------------------------------------- #
# Update check
# --------------------------------------------------------------------------- #


_GITHUB_VERSION_URL = (
    "https://raw.githubusercontent.com/NoahWeiss123/Aesona_CLI/main/aesona/__init__.py"
)
_UPDATE_CHECK_TTL_SECONDS = 24 * 60 * 60


def _parse_version(text: str) -> tuple[int, ...]:
    """Tolerant version-tuple parser. Non-numeric segments coerce to 0 so we
    never raise on weird strings."""
    parts: list[int] = []
    for chunk in text.strip().lstrip("v").split("."):
        try:
            parts.append(int(chunk))
        except ValueError:
            digits = "".join(c for c in chunk if c.isdigit())
            parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _fetch_latest_version(timeout: float = 2.0) -> Optional[str]:
    """Pull the latest version string from the public GitHub repo. Silent
    failure on any error so the CLI never blocks on a network hiccup."""
    try:
        import re
        with httpx.Client(timeout=httpx.Timeout(timeout)) as c:
            r = c.get(_GITHUB_VERSION_URL)
        if r.status_code != 200:
            return None
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', r.text)
        return m.group(1) if m else None
    except Exception:
        return None


def check_for_updates(session: Session) -> Optional[str]:
    """Return the latest version string if a newer version is available,
    otherwise None. Cached for 24h via CliConfig."""
    now = time.time()
    cached = session.config.update_check_latest
    if now - session.config.update_check_at < _UPDATE_CHECK_TTL_SECONDS:
        if cached and _parse_version(cached) > _parse_version(__version__):
            return cached
        return None
    latest = _fetch_latest_version()
    if latest is None:
        return None
    session.config.update_check_at = now
    session.config.update_check_latest = latest
    try:
        session.config.save()
    except OSError:
        pass
    if _parse_version(latest) > _parse_version(__version__):
        return latest
    return None


def splash(session: Session) -> None:
    clear()
    console.print()
    console.print(banner_renderable())
    console.print()
    latest = check_for_updates(session)
    if latest:
        notice = Text()
        notice.append("  update available  ", style=ACCENT)
        notice.append(f"{__version__} → {latest}    ", style=INK_DIM)
        notice.append("pipx upgrade aesona", style=ACCENT)
        console.print(notice)
        console.print()


def first_run_setup(session: Session) -> None:
    splash(session)
    if session.config.api_key:
        return
    console.print(Text("  paste an API key (sk_live_…) or press enter to skip.", style=INK_DIM))
    entered = Prompt.ask(Text("  API key", style=ACCENT).markup, default="").strip()
    if entered:
        session.config.api_key = entered
    session.config.save()


def run(base_url: Optional[str] = None, key: Optional[str] = None) -> None:
    config = CliConfig.load()
    if base_url:
        config.base_url = base_url.rstrip("/")
    if key:
        config.api_key = key
    config.save()
    session = Session(config=config)
    try:
        first_run_setup(session)
        main_menu(session)
    except (KeyboardInterrupt, EOFError):
        console.print()
        console.print(Text("  bye.", style=INK_DIM))
    except SystemExit:
        console.print()
        console.print(Text("  bye.", style=INK_DIM))
    finally:
        session.close()


if __name__ == "__main__":
    run()
