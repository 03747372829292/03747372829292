"""Interactive Tkinter-based ChatGPT client with streaming support.

This module provides a desktop chatbot interface that is optimized for low-latency
responses by streaming assistant tokens as soon as they are available.  The UI is
configurable and works with legacy ChatGPT-compatible chat completion endpoints.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, scrolledtext, ttk
from typing import Dict, Iterable, List, Optional

import openai
from openai.error import OpenAIError


@dataclass
class ChatSettings:
    """Container for chat generation parameters."""

    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: Optional[int] = 512
    request_timeout: Optional[float] = 60.0
    stream: bool = True


@dataclass
class ChatMessage:
    """Represents a single message in the conversation history."""

    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


class ChatClient:
    """Thin wrapper around the OpenAI chat completion API."""

    def __init__(self, api_key: Optional[str] = None, *, base_url: Optional[str] = None,
                 organization: Optional[str] = None, settings: Optional[ChatSettings] = None) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_API_BASE")
        self.organization = organization or os.getenv("OPENAI_ORG")
        self.settings = settings or ChatSettings()

    def configure(self, api_key: Optional[str], base_url: Optional[str], organization: Optional[str]) -> None:
        if api_key:
            self.api_key = api_key
        elif "OPENAI_API_KEY" in os.environ:
            self.api_key = os.getenv("OPENAI_API_KEY")

        if base_url:
            self.base_url = base_url
        elif "OPENAI_API_BASE" in os.environ:
            self.base_url = os.getenv("OPENAI_API_BASE")

        if organization:
            self.organization = organization
        elif "OPENAI_ORG" in os.environ:
            self.organization = os.getenv("OPENAI_ORG")

    def _apply_global_configuration(self) -> None:
        if not self.api_key:
            raise RuntimeError("An OpenAI API key is required to send messages.")

        openai.api_key = self.api_key
        if self.organization:
            openai.organization = self.organization
        if self.base_url:
            openai.api_base = self.base_url

    def _build_payload(self, history: Iterable[ChatMessage]) -> Dict:
        payload: Dict = {
            "model": self.settings.model,
            "messages": [message.to_dict() for message in history],
            "temperature": self.settings.temperature,
            "stream": self.settings.stream,
        }

        if self.settings.max_tokens is not None:
            payload["max_tokens"] = self.settings.max_tokens
        if self.settings.request_timeout is not None:
            payload["request_timeout"] = self.settings.request_timeout

        return payload

    def generate(self, history: Iterable[ChatMessage]):
        """Yield streamed deltas or a full response depending on configuration."""

        self._apply_global_configuration()
        payload = self._build_payload(history)
        stream = payload.pop("stream")

        if stream:
            return openai.ChatCompletion.create(stream=True, **payload)

        response = openai.ChatCompletion.create(stream=False, **payload)
        return response


class ChatApplication:
    """Tkinter based desktop interface for chatting with ChatGPT compatible models."""

    HISTORY_MAX = 50

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("ChatGPT Desktop Client")
        self.root.geometry("860x640")
        self.root.minsize(720, 520)

        self.client = ChatClient()
        self.history: List[ChatMessage] = []
        self._assistant_buffer: List[str] = []
        self._request_in_flight = False
        self._event_queue: "queue.Queue[tuple[str, Optional[str]]]" = queue.Queue()

        self._build_ui()
        self.root.after(75, self._process_events)

    # --------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        control_frame = ttk.Frame(self.root, padding="12 12 12 0")
        control_frame.grid(row=0, column=0, sticky="nsew")
        control_frame.columnconfigure((0, 1, 2, 3), weight=1)

        ttk.Label(control_frame, text="API key:").grid(row=0, column=0, sticky="w")
        self.api_key_var = tk.StringVar(value=os.getenv("OPENAI_API_KEY", ""))
        self.api_key_entry = ttk.Entry(control_frame, textvariable=self.api_key_var, width=32, show="*")
        self.api_key_entry.grid(row=0, column=1, sticky="ew", padx=(4, 12))

        ttk.Label(control_frame, text="Model:").grid(row=0, column=2, sticky="w")
        self.model_var = tk.StringVar(value=self.client.settings.model)
        model_values = (
            "gpt-3.5-turbo",
            "gpt-3.5-turbo-1106",
            "gpt-3.5-turbo-0613",
            "gpt-3.5-turbo-16k",
            "gpt-3.5-turbo-0301",
            "gpt-4",
            "gpt-4-0613",
            "gpt-4-32k",
        )
        self.model_combo = ttk.Combobox(control_frame, textvariable=self.model_var, values=model_values)
        self.model_combo.grid(row=0, column=3, sticky="ew")

        ttk.Label(control_frame, text="Base URL:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.base_url_var = tk.StringVar(value=os.getenv("OPENAI_API_BASE", ""))
        self.base_url_entry = ttk.Entry(control_frame, textvariable=self.base_url_var, width=32)
        self.base_url_entry.grid(row=1, column=1, sticky="ew", padx=(4, 12), pady=(8, 0))

        ttk.Label(control_frame, text="Temperature:").grid(row=1, column=2, sticky="w", pady=(8, 0))
        self.temperature_var = tk.DoubleVar(value=self.client.settings.temperature)
        self.temperature_scale = ttk.Scale(
            control_frame,
            from_=0.0,
            to=1.5,
            orient=tk.HORIZONTAL,
            variable=self.temperature_var,
        )
        self.temperature_scale.grid(row=1, column=3, sticky="ew", pady=(8, 0))

        ttk.Label(control_frame, text="Max tokens:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.max_tokens_var = tk.StringVar(value=str(self.client.settings.max_tokens or ""))
        self.max_tokens_entry = ttk.Entry(control_frame, textvariable=self.max_tokens_var, width=10)
        self.max_tokens_entry.grid(row=2, column=1, sticky="w", padx=(4, 12), pady=(8, 0))

        self.stream_var = tk.BooleanVar(value=self.client.settings.stream)
        self.stream_check = ttk.Checkbutton(control_frame, text="Stream responses", variable=self.stream_var)
        self.stream_check.grid(row=2, column=2, sticky="w", pady=(8, 0))

        self.timeout_var = tk.StringVar(value=str(self.client.settings.request_timeout or ""))
        ttk.Label(control_frame, text="Timeout (s):").grid(row=2, column=3, sticky="w", pady=(8, 0))
        self.timeout_entry = ttk.Entry(control_frame, textvariable=self.timeout_var, width=10)
        self.timeout_entry.grid(row=2, column=3, sticky="e", pady=(8, 0))

        chat_frame = ttk.Frame(self.root, padding=12)
        chat_frame.grid(row=1, column=0, sticky="nsew")
        chat_frame.rowconfigure(0, weight=1)
        chat_frame.columnconfigure(0, weight=1)

        self.chat_display = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, state=tk.DISABLED)
        self.chat_display.grid(row=0, column=0, sticky="nsew")

        input_frame = ttk.Frame(self.root, padding="0 0 12 12")
        input_frame.grid(row=2, column=0, sticky="ew")
        input_frame.columnconfigure(0, weight=1)

        self.prompt_text = tk.Text(input_frame, height=4, wrap=tk.WORD)
        self.prompt_text.grid(row=0, column=0, sticky="nsew")
        self.prompt_text.bind("<Control-Return>", self._on_send)
        self.prompt_text.bind("<Command-Return>", self._on_send)  # macOS convenience

        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=0, column=1, sticky="ns", padx=(8, 0))

        self.send_button = ttk.Button(button_frame, text="Send", command=self._on_send)
        self.send_button.grid(row=0, column=0, sticky="ew")

        self.clear_button = ttk.Button(button_frame, text="Clear", command=self._on_clear_history)
        self.clear_button.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(self.root, textvariable=self.status_var, anchor=tk.W, padding="12 0 12 12")
        self.status_label.grid(row=3, column=0, sticky="ew")

    # --------------------------------------------------------------- UI helpers
    def _append_text(self, speaker: str, text: str) -> None:
        self.chat_display.configure(state=tk.NORMAL)
        if self.chat_display.index(tk.END) != "1.0":
            self.chat_display.insert(tk.END, "\n\n")
        self.chat_display.insert(tk.END, f"{speaker}: {text}")
        self.chat_display.see(tk.END)
        self.chat_display.configure(state=tk.DISABLED)

    def _start_assistant_response(self) -> None:
        self.chat_display.configure(state=tk.NORMAL)
        if self.chat_display.index(tk.END) != "1.0":
            self.chat_display.insert(tk.END, "\n\n")
        self.chat_display.insert(tk.END, "Assistant: ")
        self.chat_display.configure(state=tk.DISABLED)
        self._assistant_buffer.clear()

    def _extend_assistant_response(self, token: str) -> None:
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, token)
        self.chat_display.see(tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        self._assistant_buffer.append(token)

    def _finalize_assistant_response(self, final_text: Optional[str]) -> None:
        response_text = (final_text or "".join(self._assistant_buffer)).strip()
        if response_text:
            self.history.append(ChatMessage(role="assistant", content=response_text))
            self.history = self.history[-self.HISTORY_MAX :]
        self._assistant_buffer.clear()

    def _set_status(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.status_var.set(f"[{timestamp}] {message}")

    # ------------------------------------------------------------ event logic
    def _process_events(self) -> None:
        try:
            while True:
                event, payload = self._event_queue.get_nowait()
                if event == "start":
                    self._start_assistant_response()
                elif event == "token" and payload:
                    self._extend_assistant_response(payload)
                elif event == "done":
                    self._finalize_assistant_response(payload)
                    self._set_status("Response received")
                    self._request_in_flight = False
                    self._toggle_controls(state=tk.NORMAL)
                elif event == "error" and payload:
                    self._append_text("System", payload)
                    self._set_status("Error: see transcript")
                    self._request_in_flight = False
                    self._toggle_controls(state=tk.NORMAL)
        except queue.Empty:
            pass
        finally:
            self.root.after(75, self._process_events)

    def _toggle_controls(self, *, state: str) -> None:
        widgets = [
            self.send_button,
            self.clear_button,
            self.prompt_text,
            self.model_combo,
            self.temperature_scale,
            self.max_tokens_entry,
            self.stream_check,
            self.timeout_entry,
            self.api_key_entry,
            self.base_url_entry,
        ]
        for widget in widgets:
            widget.configure(state=state)

    def _on_send(self, event=None) -> Optional[str]:
        if event is not None:
            event.widget.master.focus_set()

        if self._request_in_flight:
            messagebox.showinfo("Please wait", "A response is already in progress.")
            return None

        content = self.prompt_text.get("1.0", tk.END).strip()
        if not content:
            return None

        try:
            self._synchronize_settings()
        except ValueError:
            return None

        self.prompt_text.delete("1.0", tk.END)
        self._append_text("You", content)
        self.history.append(ChatMessage(role="user", content=content))
        self.history = self.history[-self.HISTORY_MAX :]

        self._request_in_flight = True
        self._toggle_controls(state=tk.DISABLED)
        self._set_status("Waiting for response...")

        thread = threading.Thread(target=self._generate_response, daemon=True)
        thread.start()
        return None

    def _synchronize_settings(self) -> None:
        try:
            max_tokens_str = self.max_tokens_var.get().strip()
            max_tokens = int(max_tokens_str) if max_tokens_str else None
        except ValueError:
            messagebox.showerror("Invalid max tokens", "Please enter a valid integer for max tokens.")
            raise

        try:
            timeout_str = self.timeout_var.get().strip()
            timeout = float(timeout_str) if timeout_str else None
        except ValueError:
            messagebox.showerror("Invalid timeout", "Please enter a valid number for the timeout.")
            raise

        self.client.configure(
            api_key=self.api_key_var.get().strip(),
            base_url=self.base_url_var.get().strip() or None,
            organization=None,
        )
        self.client.settings.model = self.model_var.get().strip() or "gpt-3.5-turbo"
        self.client.settings.temperature = float(self.temperature_var.get())
        self.client.settings.max_tokens = max_tokens
        self.client.settings.request_timeout = timeout
        self.client.settings.stream = bool(self.stream_var.get())

    def _generate_response(self) -> None:
        history = list(self.history)
        try:
            result = self.client.generate(history)
            if self.client.settings.stream:
                self._event_queue.put(("start", None))
                full_response: List[str] = []
                for chunk in result:
                    if not chunk or "choices" not in chunk:
                        continue
                    delta = chunk["choices"][0].get("delta", {})
                    token = delta.get("content")
                    if token:
                        full_response.append(token)
                        self._event_queue.put(("token", token))
                    finish_reason = chunk["choices"][0].get("finish_reason")
                    if finish_reason:
                        break
                self._event_queue.put(("done", "".join(full_response)))
            else:
                if not result or "choices" not in result:
                    raise RuntimeError("No choices returned from model.")
                message = result["choices"][0]["message"]["content"]
                self._event_queue.put(("start", None))
                self._event_queue.put(("token", message))
                self._event_queue.put(("done", message))
        except (OpenAIError, RuntimeError) as exc:
            if self.history and self.history[-1].role == "user":
                self.history.pop()  # remove pending user message on error
            self._event_queue.put(("error", str(exc)))
        except Exception as exc:  # pragma: no cover - safety net for unexpected errors
            if self.history and self.history[-1].role == "user":
                self.history.pop()
            self._event_queue.put(("error", f"Unexpected error: {exc}"))

    def _on_clear_history(self) -> None:
        if self._request_in_flight:
            messagebox.showinfo("Hold on", "Please wait for the current response to finish before clearing.")
            return
        self.history.clear()
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        self._set_status("Conversation cleared")

    def run(self) -> None:
        self.prompt_text.focus_set()
        self.root.mainloop()


def main() -> None:
    app = ChatApplication()
    app.run()


if __name__ == "__main__":
    main()
