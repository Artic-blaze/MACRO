#!/usr/bin/env python3
"""Prompt-driven desktop click bot with GUI/CLI and optional LLM prompt interpretation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import threading
import time
import tkinter as tk
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Callable, Optional, Tuple

import cv2
import mss
import numpy as np
import pyautogui

try:
    import pytesseract
except Exception:
    pytesseract = None


MIN_SCAN_FPS = 15.0


@dataclass
class Action:
    kind: str  # click | double_click | move
    target_type: str  # image | text
    target: str
    confidence: float = 0.82


@dataclass
class LLMConfig:
    enabled: bool
    endpoint: str
    model: str
    api_key: str


def is_local_llm_endpoint(endpoint: str) -> bool:
    parsed = urllib.parse.urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1"}


def parse_prompt(prompt: str, default_confidence: float) -> Action:
    cleaned = prompt.strip()

    image_match = re.search(
        r"^(double click|click|move to)\s+image\s+(.+?)(?:\s+confidence\s+(0\.\d+|1(?:\.0+)?))?$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if image_match:
        action_word = image_match.group(1).lower().replace(" ", "_")
        image_path = shlex.split(image_match.group(2))[0]
        conf = float(image_match.group(3)) if image_match.group(3) else default_confidence
        kind = "move" if action_word == "move_to" else action_word
        return Action(kind=kind, target_type="image", target=image_path, confidence=conf)

    text_match = re.search(
        r'^(double click|click|move to)\s+text\s+"(.+?)"$',
        cleaned,
        flags=re.IGNORECASE,
    )
    if text_match:
        action_word = text_match.group(1).lower().replace(" ", "_")
        kind = "move" if action_word == "move_to" else action_word
        return Action(kind=kind, target_type="text", target=text_match.group(2), confidence=default_confidence)

    raise ValueError("Unsupported prompt. Example: click image ./btn.png or click text \"Submit\".")


def _extract_json_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    match = re.search(r"\{[\s\S]*\}", stripped)
    if not match:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(match.group(0))


def llm_interpret_prompt(raw_prompt: str, default_confidence: float, llm: LLMConfig) -> Action:
    needs_auth = not is_local_llm_endpoint(llm.endpoint)
    if needs_auth and not llm.api_key:
        raise ValueError("LLM is enabled for a remote endpoint but no API key was provided.")

    schema_hint = {
        "kind": "click|double_click|move",
        "target_type": "image|text",
        "target": "string",
        "confidence": f"number between 0 and 1 (default {default_confidence})",
    }

    payload = {
        "model": llm.model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Convert user requests into a single JSON object for UI automation. "
                    "Allowed kinds: click, double_click, move. Allowed target_type: image or text. "
                    "Return ONLY JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Request: {raw_prompt}\n"
                    f"JSON schema: {json.dumps(schema_hint)}\n"
                    "If user asks for confidence, include it. If no confidence provided, use default."
                ),
            },
        ],
    }

    headers = {"Content-Type": "application/json"}
    if llm.api_key:
        headers["Authorization"] = f"Bearer {llm.api_key}"

    request = urllib.request.Request(
        llm.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM request failed ({exc.code}): {details}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc

    try:
        content = body["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
    except Exception as exc:
        raise RuntimeError(f"Could not parse LLM response: {exc}") from exc

    kind = str(parsed.get("kind", "")).strip().lower()
    target_type = str(parsed.get("target_type", "")).strip().lower()
    target = str(parsed.get("target", "")).strip()
    confidence = float(parsed.get("confidence", default_confidence))

    if kind not in {"click", "double_click", "move"}:
        raise ValueError(f"LLM returned invalid kind: {kind}")
    if target_type not in {"image", "text"}:
        raise ValueError(f"LLM returned invalid target_type: {target_type}")
    if not target:
        raise ValueError("LLM returned empty target.")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError("LLM returned invalid confidence; must be between 0 and 1.")

    return Action(kind=kind, target_type=target_type, target=target, confidence=confidence)


def parse_prompt_or_llm(prompt: str, default_confidence: float, llm: LLMConfig) -> Action:
    if not llm.enabled:
        return parse_prompt(prompt, default_confidence)

    try:
        return parse_prompt(prompt, default_confidence)
    except ValueError:
        return llm_interpret_prompt(prompt, default_confidence, llm)


def get_monitor_count() -> int:
    with mss.mss() as sct:
        return max(0, len(sct.monitors) - 1)


def validate_monitor_index(monitor_index: int) -> None:
    count = get_monitor_count()
    if count == 0:
        raise RuntimeError("No monitors were detected by mss.")
    if monitor_index < 1 or monitor_index > count:
        raise ValueError(f"Monitor index must be between 1 and {count}. Got: {monitor_index}")


def capture_screen(monitor_index: int = 1) -> np.ndarray:
    with mss.mss() as sct:
        if monitor_index < 1 or monitor_index >= len(sct.monitors):
            raise ValueError(f"Invalid monitor index {monitor_index}. Available monitors: 1-{len(sct.monitors) - 1}")
        shot = sct.grab(sct.monitors[monitor_index])
    frame = np.array(shot)
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def locate_template(screen_bgr: np.ndarray, template_path: str, confidence: float) -> Optional[Tuple[int, int]]:
    template = cv2.imread(template_path, cv2.IMREAD_COLOR)
    if template is None:
        raise FileNotFoundError(f"Could not load image template: {template_path}")

    result = cv2.matchTemplate(screen_bgr, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if max_val < confidence:
        return None

    h, w = template.shape[:2]
    return max_loc[0] + w // 2, max_loc[1] + h // 2


def locate_text(screen_bgr: np.ndarray, target_text: str) -> Optional[Tuple[int, int]]:
    if pytesseract is None:
        raise RuntimeError("pytesseract is not installed. Install OCR dependencies first.")

    data = pytesseract.image_to_data(screen_bgr, output_type=pytesseract.Output.DICT)
    target_norm = target_text.strip().lower()

    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        if text and target_norm in text.lower():
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            return x + w // 2, y + h // 2
    return None


def execute_action(action: Action, point: Tuple[int, int], move_duration: float) -> None:
    x, y = point
    pyautogui.moveTo(x, y, duration=move_duration)
    if action.kind == "click":
        pyautogui.click()
    elif action.kind == "double_click":
        pyautogui.doubleClick()


def find_target(action: Action, screen: np.ndarray) -> Optional[Tuple[int, int]]:
    if action.target_type == "image":
        return locate_template(screen, str(Path(action.target).expanduser()), action.confidence)
    return locate_text(screen, action.target)


def validate_scan_fps(fps: float) -> None:
    if fps < MIN_SCAN_FPS:
        raise ValueError(f"Scan FPS must be at least {MIN_SCAN_FPS:.0f}.")


def run_prompt(
    prompt: str,
    confidence: float,
    wait: float,
    move_duration: float,
    dry_run: bool,
    monitor_index: int,
    llm: LLMConfig,
) -> str:
    validate_monitor_index(monitor_index)
    if wait > 0:
        time.sleep(wait)

    action = parse_prompt_or_llm(prompt, confidence, llm)
    point = find_target(action, capture_screen(monitor_index))

    if point is None:
        return "Target not found on screen."

    if not dry_run:
        execute_action(action, point, move_duration)
    return (
        f"Found target at {point}; action={action.kind}; target_type={action.target_type}; "
        f"monitor={monitor_index}{' (dry-run)' if dry_run else ''}"
    )


def run_continuous_scan(
    prompt: str,
    confidence: float,
    scan_fps: float,
    seconds: float,
    monitor_index: int,
    llm: LLMConfig,
    on_update: Optional[Callable[[str], None]] = None,
) -> Tuple[float, int, int]:
    validate_scan_fps(scan_fps)
    validate_monitor_index(monitor_index)
    action = parse_prompt_or_llm(prompt, confidence, llm)

    interval = 1.0 / scan_fps
    deadline = time.perf_counter() + seconds
    frames = 0
    hits = 0
    start = time.perf_counter()

    while time.perf_counter() < deadline:
        tick = time.perf_counter()
        point = find_target(action, capture_screen(monitor_index))
        frames += 1
        if point is not None:
            hits += 1

        if on_update and frames % 10 == 0:
            elapsed = max(time.perf_counter() - start, 1e-6)
            on_update(f"Scanning monitor {monitor_index}… {frames} frames, {hits} hits, {frames / elapsed:.1f} FPS")

        sleep_for = interval - (time.perf_counter() - tick)
        if sleep_for > 0:
            time.sleep(sleep_for)

    elapsed_total = max(time.perf_counter() - start, 1e-6)
    return frames / elapsed_total, frames, hits


class ClickBotGUI:
    BG = "#0b0f19"
    CARD = "#151b2b"
    CARD_2 = "#1b2338"
    FG = "#dbe7ff"
    MUTED = "#94a3c5"
    ACCENT = "#6ea8fe"

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Macro Prompt Click Bot")
        self.root.geometry("820x680")
        self.root.minsize(780, 640)
        self.root.configure(bg=self.BG)

        self._pulse_step = 0
        self._running = False

        self.prompt_var = tk.StringVar(value='click text "Submit"')
        self.confidence_var = tk.StringVar(value="0.82")
        self.wait_var = tk.StringVar(value="0")
        self.move_var = tk.StringVar(value="0.15")
        self.scan_fps_var = tk.StringVar(value="15")
        self.scan_seconds_var = tk.StringVar(value="5")
        self.monitor_var = tk.StringVar(value="1")
        self.use_llm_var = tk.BooleanVar(value=False)
        self.llm_endpoint_var = tk.StringVar(value="http://localhost:11434/v1/chat/completions")
        self.llm_model_var = tk.StringVar(value="llama3.2")
        self.llm_api_key_var = tk.StringVar(value=os.environ.get("OPENAI_API_KEY", ""))
        self.dry_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self._animate_button()
        self._refresh_monitor_hint()

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, bg=self.BG)
        outer.pack(fill="both", expand=True, padx=22, pady=22)

        tk.Label(outer, text="Prompt Click Bot", bg=self.BG, fg=self.FG, font=("Segoe UI", 24, "bold")).pack(anchor="w")
        tk.Label(
            outer,
            text="Dark UI • Animated controls • Local LLM support (Ollama) for free prompts",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 14))

        card = tk.Frame(outer, bg=self.CARD, highlightthickness=1, highlightbackground="#2a3655")
        card.pack(fill="both", expand=True)

        self._field(card, "Prompt", self.prompt_var, 0)
        self._field(card, "Confidence (0-1)", self.confidence_var, 1, width=10)
        self._field(card, "Wait before single scan (s)", self.wait_var, 2, width=10)
        self._field(card, "Mouse move duration (s)", self.move_var, 3, width=10)
        self._field(card, f"Scan FPS (min {int(MIN_SCAN_FPS)})", self.scan_fps_var, 4, width=10)
        self._field(card, "Scan duration benchmark (s)", self.scan_seconds_var, 5, width=10)
        self._field(card, "Monitor index to scan (1..N)", self.monitor_var, 6, width=10)

        tk.Checkbutton(
            card,
            text="Use LLM interpreter for natural language prompts",
            variable=self.use_llm_var,
            bg=self.CARD,
            fg=self.FG,
            selectcolor=self.CARD_2,
            activebackground=self.CARD,
            activeforeground=self.FG,
            font=("Segoe UI", 10),
        ).grid(row=7, column=0, columnspan=3, sticky="w", padx=20, pady=(10, 0))

        self._field(card, "LLM endpoint", self.llm_endpoint_var, 8)
        self._field(card, "LLM model", self.llm_model_var, 9, width=18)
        self._field(card, "LLM API key", self.llm_api_key_var, 10, width=28)

        controls = tk.Frame(card, bg=self.CARD)
        controls.grid(row=11, column=0, columnspan=3, sticky="w", padx=20, pady=(2, 10))

        tk.Checkbutton(
            controls,
            text="Dry run (don't click)",
            variable=self.dry_var,
            bg=self.CARD,
            fg=self.FG,
            selectcolor=self.CARD_2,
            activebackground=self.CARD,
            activeforeground=self.FG,
            font=("Segoe UI", 10),
        ).pack(side="left")

        tk.Button(
            controls,
            text="Use image…",
            command=self._pick_image,
            bg=self.CARD_2,
            fg=self.FG,
            relief="flat",
            activebackground="#283252",
            activeforeground=self.FG,
            padx=10,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=10)

        tk.Button(
            controls,
            text="Refresh monitors",
            command=self._refresh_monitor_hint,
            bg=self.CARD_2,
            fg=self.FG,
            relief="flat",
            activebackground="#283252",
            activeforeground=self.FG,
            padx=10,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=2)

        button_row = tk.Frame(card, bg=self.CARD)
        button_row.grid(row=12, column=0, columnspan=3, sticky="w", padx=20, pady=(6, 12))

        self.run_btn = tk.Button(
            button_row,
            text="Run Prompt",
            command=self._on_run,
            bg=self.ACCENT,
            fg="#061024",
            relief="flat",
            padx=14,
            pady=10,
            font=("Segoe UI", 12, "bold"),
            cursor="hand2",
        )
        self.run_btn.pack(side="left")

        tk.Button(
            button_row,
            text="Benchmark Scan FPS",
            command=self._on_benchmark,
            bg=self.CARD_2,
            fg=self.FG,
            relief="flat",
            padx=14,
            pady=10,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=10)

        tk.Label(
            card,
            textvariable=self.status_var,
            bg=self.CARD,
            fg=self.MUTED,
            font=("Consolas", 10),
            wraplength=740,
            justify="left",
        ).grid(row=13, column=0, columnspan=3, sticky="we", padx=20, pady=(0, 20))

        card.grid_columnconfigure(1, weight=1)

    def _field(self, parent: tk.Frame, label: str, variable: tk.StringVar, row: int, width: int = 46) -> None:
        tk.Label(parent, text=label, bg=self.CARD, fg=self.MUTED, font=("Segoe UI", 10, "bold")).grid(
            row=row, column=0, sticky="w", padx=(20, 12), pady=(16 if row == 0 else 7, 4)
        )
        tk.Entry(
            parent,
            textvariable=variable,
            width=width,
            bg=self.CARD_2,
            fg=self.FG,
            insertbackground=self.FG,
            relief="flat",
            font=("Consolas", 11),
            show="*" if "key" in label.lower() else "",
        ).grid(row=row, column=1, columnspan=2, sticky="we", padx=(0, 20), pady=(16 if row == 0 else 7, 4), ipady=8)

    def _llm_config(self) -> LLMConfig:
        return LLMConfig(
            enabled=self.use_llm_var.get(),
            endpoint=self.llm_endpoint_var.get().strip(),
            model=self.llm_model_var.get().strip(),
            api_key=self.llm_api_key_var.get().strip() or os.environ.get("OPENAI_API_KEY", ""),
        )

    def _pick_image(self) -> None:
        path = filedialog.askopenfilename(title="Pick template image")
        if path:
            self.prompt_var.set(f'click image "{path}"')

    def _refresh_monitor_hint(self) -> None:
        try:
            count = get_monitor_count()
            self.status_var.set(f"Detected {count} monitor(s). Set monitor index between 1 and {max(count, 1)}.")
        except Exception as exc:
            self.status_var.set(f"Could not detect monitors: {exc}")

    def _on_run(self) -> None:
        if self._running:
            return

        self._running = True
        self.status_var.set("Running...")
        self.run_btn.config(state="disabled")

        def worker() -> None:
            try:
                result = run_prompt(
                    self.prompt_var.get(),
                    float(self.confidence_var.get()),
                    float(self.wait_var.get()),
                    float(self.move_var.get()),
                    self.dry_var.get(),
                    int(self.monitor_var.get()),
                    self._llm_config(),
                )
                self.root.after(0, lambda: self.status_var.set(result))
            except Exception as exc:
                self.root.after(0, lambda: self.status_var.set(f"Error: {exc}"))
            finally:
                self.root.after(0, self._finish_run)

        threading.Thread(target=worker, daemon=True).start()

    def _on_benchmark(self) -> None:
        if self._running:
            return

        self._running = True
        self.status_var.set("Benchmarking scan FPS...")
        self.run_btn.config(state="disabled")

        def worker() -> None:
            try:
                actual_fps, frames, hits = run_continuous_scan(
                    self.prompt_var.get(),
                    float(self.confidence_var.get()),
                    float(self.scan_fps_var.get()),
                    float(self.scan_seconds_var.get()),
                    int(self.monitor_var.get()),
                    self._llm_config(),
                    on_update=lambda msg: self.root.after(0, lambda: self.status_var.set(msg)),
                )
                result = (
                    f"Benchmark done: {frames} frames, {hits} hits, avg {actual_fps:.2f} FPS. "
                    f"Configured minimum: {MIN_SCAN_FPS:.0f} FPS."
                )
                self.root.after(0, lambda: self.status_var.set(result))
            except Exception as exc:
                self.root.after(0, lambda: self.status_var.set(f"Error: {exc}"))
            finally:
                self.root.after(0, self._finish_run)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_run(self) -> None:
        self._running = False
        self.run_btn.config(state="normal")

    def _animate_button(self) -> None:
        if not self._running:
            phase = (self._pulse_step % 40) / 40
            strength = 0.6 + (0.4 * (1 - abs(phase * 2 - 1)))
            color = self._mix(self.ACCENT, "#9cc2ff", strength)
            self.run_btn.config(bg=color)
            self._pulse_step += 1
        self.root.after(50, self._animate_button)

    @staticmethod
    def _mix(hex1: str, hex2: str, t: float) -> str:
        def to_rgb(h: str) -> Tuple[int, int, int]:
            h = h.lstrip("#")
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

        a = to_rgb(hex1)
        b = to_rgb(hex2)
        m = tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))
        return f"#{m[0]:02x}{m[1]:02x}{m[2]:02x}"

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Prompt-driven screen clicker")
    parser.add_argument("--prompt", help="Action prompt. If omitted, GUI mode starts.")
    parser.add_argument("--confidence", type=float, default=0.82, help="Image match confidence (0-1)")
    parser.add_argument("--wait", type=float, default=0.0, help="Seconds to wait before single scan")
    parser.add_argument("--move-duration", type=float, default=0.15, help="Mouse move duration")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would happen")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index to scan (1-based)")
    parser.add_argument("--scan-fps", type=float, default=MIN_SCAN_FPS, help=f"Continuous scan FPS (min {int(MIN_SCAN_FPS)})")
    parser.add_argument("--scan-seconds", type=float, help="If provided, run scan benchmark for N seconds")
    parser.add_argument("--use-llm", action="store_true", help="Use LLM to interpret free-form prompts")
    parser.add_argument("--llm-endpoint", default="http://localhost:11434/v1/chat/completions", help="OpenAI-compatible chat endpoint (local default: Ollama)")
    parser.add_argument("--llm-model", default="llama3.2", help="LLM model name")
    parser.add_argument("--llm-api-key", default="", help="LLM API key (or set OPENAI_API_KEY)")
    args = parser.parse_args()

    llm = LLMConfig(
        enabled=args.use_llm,
        endpoint=args.llm_endpoint,
        model=args.llm_model,
        api_key=args.llm_api_key or os.environ.get("OPENAI_API_KEY", ""),
    )

    if args.prompt and args.scan_seconds:
        actual_fps, frames, hits = run_continuous_scan(
            args.prompt,
            args.confidence,
            args.scan_fps,
            args.scan_seconds,
            args.monitor,
            llm,
        )
        print(f"Scan benchmark: {frames} frames, {hits} hits, avg {actual_fps:.2f} FPS")
        return 0

    if args.prompt:
        print(run_prompt(args.prompt, args.confidence, args.wait, args.move_duration, args.dry_run, args.monitor, llm))
        return 0

    ClickBotGUI().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
