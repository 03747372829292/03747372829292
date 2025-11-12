# ChatGPT Desktop Chatbot

An easy-to-use Python desktop application that lets you chat with ChatGPT-compatible
models (including legacy releases) from a polished Tkinter interface. The client is
optimized for low latency by streaming partial responses as soon as they are generated,
keeping you in the loop while long completions are still in progress.

## Features

- **Low latency streaming** – watch answers appear token-by-token for rapid feedback.
- **Legacy model support** – quickly switch between historical ChatGPT models like
  `gpt-3.5-turbo-0301` or modern options such as `gpt-4`.
- **Configurable parameters** – adjust temperature, max tokens, request timeout, API base
  URL, and more without leaving the UI.
- **Conversation management** – preserves a rolling history so every reply keeps the full
  context while preventing runaway token usage.
- **Responsive UI** – all network calls run in a background thread so the interface stays
  fluid while requests are in flight.

## Prerequisites

1. Python 3.9 or later.
2. An OpenAI API key with access to the chat completion endpoint.
3. (Optional) Custom API base URL if you are targeting a compatible, self-hosted service.

Install the Python dependency:

```bash
pip install -r requirements.txt
```

Set the `OPENAI_API_KEY` environment variable, or paste your key directly into the
application.

## Running the application

```bash
python chatbot_gui.py
```

### Tips

- Use **Ctrl+Enter** (or **⌘+Enter** on macOS) to send messages without leaving the text
  field.
- Toggle *Stream responses* if you prefer receiving the reply only after completion.
- Provide an alternative *Base URL* to connect the client to earlier, compatible API
  deployments.
- The status bar displays the most recent event, including errors, with a timestamp for
  easier debugging.

## Troubleshooting

- If requests time out frequently, increase the *Timeout (s)* setting or reduce
  `max_tokens`.
- Receiving an authentication error usually means the API key is missing or invalid—double
  check the key and base URL.
- When targeting self-hosted or community endpoints, verify they implement the
  ChatCompletion protocol used by historical ChatGPT APIs.

## License

Distributed under the MIT License. See `LICENSE` (add one if required for your use case).
