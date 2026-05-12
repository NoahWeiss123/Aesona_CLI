# aesona

Interactive terminal client for the [Aesona](https://aesona.ai) persona API.

Create personas from images and text, chat with them, generate persona-grounded
images, and manage your fleet — all from your shell.

## Install

```bash
pipx install aesona
```

Or with `uv`:

```bash
uv tool install aesona
```

Or plain pip (use a venv):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install aesona
```

Requires Python 3.10+.

## Run

```bash
aesona
```

First launch will ask for your API key. Get one from the
[console](https://www.aesona.ai/api).

## Flags

```text
aesona                                  # launch the TUI
aesona --key sk_live_...                # set / override the API key
aesona --base-url https://aesona.ai     # point at a different deploy
aesona --version
```

Environment:

- `AESONA_BASE_URL` — overrides the default API base URL.

Config (api key + last-used aesona) is stored at `~/.aesona/config.json`,
mode `0600`. The key is plaintext — treat the file like you'd treat any
secret.

## What you can do

- **Create** an aesona from local files: images, text snippets, or text-blob
  files (txt / md / csv / log / json). Drag-and-drop into the prompt works.
- **Add data** to an existing aesona.
- **Watch a build** with a live status panel until it's ready.
- **Chat** with a ready aesona — multi-turn, transcript stays in-session.
- **Generate images** grounded in a specific aesona's tastes.
- **List / inspect / clear / delete** aesonas, list jobs, view usage.

## License

Copyright Thoughtform Inc.
