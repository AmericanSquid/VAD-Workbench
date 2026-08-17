from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    default_config,
    load_config,
    resolve_configured_path,
    save_config,
)
from .detectors import DETECTOR_NAMES
from .models import AnalysisResult, ProgressEvent
from .runner import (
    analysis_options_from_config,
    analyze_batch,
    discover_recordings,
)
from .util import KrakenVadError

try:
    import curses
except ImportError:  # pragma: no cover - Windows without windows-curses
    curses = None  # type: ignore[assignment]


@dataclass(slots=True)
class FormField:
    section: str
    label: str
    key: str
    value: Any
    kind: str = "text"
    help_text: str = ""
    choices: tuple[str, ...] = field(default_factory=tuple)


@dataclass(slots=True)
class RunViewState:
    recording_current: int = 0
    recording_total: int = 0
    detector_current: int = 0
    detector_total: int = 0
    phase_current: int = 0
    phase_total: int = 0
    phase_label: str = "Preparing"
    current_detector: str | None = None
    detector_status: dict[str, str] = field(default_factory=dict)
    pulse: int = 0

    def update(self, event: ProgressEvent) -> None:
        self.pulse += 1
        if event.kind == "recording" and event.current is not None and event.total:
            self.recording_current = event.current
            self.recording_total = event.total
            self.detector_current = 0
            self.detector_total = len(self.detector_status)
            self.current_detector = None
            self.phase_current = 0
            self.phase_total = 0
            self.phase_label = "Preparing recording"
            for name in self.detector_status:
                self.detector_status[name] = "pending"
        elif event.kind == "detector" and event.current is not None and event.total:
            for name, status in list(self.detector_status.items()):
                if status == "running":
                    self.detector_status[name] = "done"
            self.detector_current = event.current
            self.detector_total = event.total
            self.current_detector = event.detector
            if event.detector:
                self.detector_status[event.detector] = "running"
            self.phase_current = 0
            self.phase_total = 0
            self.phase_label = "Loading model"
        elif event.kind in {
            "decode_progress",
            "detector_progress",
            "review_progress",
            "transcription_progress",
        }:
            self.phase_current = event.current or 0
            self.phase_total = event.total or 0
            self.phase_label = {
                "decode_progress": "Decode / resample",
                "detector_progress": "Detector chunks",
                "review_progress": "Review clips",
                "transcription_progress": "Whisper regions",
            }[event.kind]
        elif event.kind == "alignment":
            self.phase_label = "Journal alignment"
            self.phase_current = 0
            self.phase_total = 0
        elif event.kind == "transcription":
            self.phase_label = "Preparing Whisper"
            self.phase_current = 0
            self.phase_total = 0
        elif event.kind == "error" and event.detector:
            self.detector_status[event.detector] = "error"
        elif event.kind == "status":
            if event.detector and " segments in " in event.message:
                self.detector_status[event.detector] = "done"
                self.phase_label = "Detector complete"
                self.phase_current = 1
                self.phase_total = 1
            elif "Audio metadata read" in event.message:
                self.phase_label = "Decode / resample"
            elif "Reused shared PCM cache" in event.message:
                self.phase_label = "PCM cache ready"
                self.phase_current = 1
                self.phase_total = 1
            elif "Loading journald" in event.message:
                self.phase_label = "Loading Kraken log"
                self.phase_current = 0
                self.phase_total = 0
            elif "Writing " in event.message and "timeline" in event.message:
                self.phase_label = "Comparison timeline"
                self.phase_current = 0
                self.phase_total = 0
            elif "Generating review clips" in event.message:
                self.phase_label = "Finding review regions"
                self.phase_current = 0
                self.phase_total = 0
            elif event.detector and "loading model" in event.message:
                self.phase_label = "Loading model"
            elif event.detector and "model ready" in event.message:
                self.phase_label = "Model ready"
        elif event.kind == "complete":
            for name, status in list(self.detector_status.items()):
                if status == "running":
                    self.detector_status[name] = "done"
            self.phase_label = "Recording complete"
            self.phase_current = 1
            self.phase_total = 1

    @property
    def batch_fraction(self) -> float:
        if not self.recording_total or not self.recording_current:
            return 0.0
        completed = self.recording_current - 1
        if self.phase_label == "Recording complete":
            completed += 1
        return min(1.0, completed / self.recording_total)

    @property
    def detector_fraction(self) -> float:
        if not self.detector_total:
            return 0.0
        completed = sum(
            status in {"done", "error"} for status in self.detector_status.values()
        )
        running = any(status == "running" for status in self.detector_status.values())
        return min(
            1.0,
            (completed + (0.35 if running else 0.0)) / self.detector_total,
        )


@dataclass(slots=True)
class SavedRun:
    recording: Path
    output_directory: Path
    review_clip_count: int
    partial: bool
    summary: dict[str, Any]


def build_default_fields(
    initial_input: Path | None = None,
    config: dict[str, Any] | None = None,
) -> list[FormField]:
    config = config or default_config()
    recordings = config["recordings"]
    output = config["output"]
    journal = config["journal"]
    enabled = set(config["detectors"].get("enabled", []))
    transcription = config["transcription"]
    analysis = config["analysis"]
    review = config["review"]
    return [
        FormField(
            "FILES",
            "Recording or directory",
            "input",
            str(initial_input or recordings.get("input") or Path.cwd()),
            "path",
            "Choose one MP3 or a directory containing MP3 recordings. Press b to browse.",
        ),
        FormField(
            "FILES",
            "Output directory",
            "output",
            str(output["directory"]),
            "path",
            "Every recording gets a results folder containing summary.txt, detector JSON, timeline data, and review clips.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Filename time format",
            "time_format",
            str(recordings["filename_time_format"]),
            "text",
            "For krakenrelay_2026-06-11_2003.mp3 use exactly: krakenrelay_%Y-%m-%d_%H%M",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Filename regex (optional)",
            "time_regex",
            str(recordings.get("filename_time_regex") or ""),
            "text",
            "Leave blank when the format describes the complete filename stem.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Timezone",
            "timezone",
            str(recordings["timezone"]),
            "text",
            "Timezone used for filename timestamps and plain-text log timestamps.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Journal export file",
            "journal_file",
            str(journal.get("file") or ""),
            "path",
            "Select kraken-fixed.log or a journalctl JSONL export. When set, the systemd unit is ignored.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "systemd unit",
            "unit",
            str(journal.get("unit") or ""),
            "text",
            "Used only when no journal export file is selected.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Pattern config (optional)",
            "journal_patterns",
            str(journal.get("patterns") or ""),
            "path",
            "Leave blank for the built-in Kraken Relay patterns. Supply a JSON file to override them.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Skip journal",
            "skip_journal",
            bool(journal["skip"]),
            "bool",
            "Analyze audio without loading a log file or querying journald.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Manual log shift (seconds)",
            "journal_offset",
            str(journal["manual_offset_seconds"]),
            "text",
            "Added to raw log offsets. Positive moves log events later in the audio; negative moves them earlier.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Auto-align journal",
            "auto_align",
            bool(journal["auto_align"]),
            "bool",
            "Compare Kraken transmission windows with audio activity. V3 applies only the configured confidence level, HIGH by default.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Alignment search (+/- sec)",
            "alignment_search",
            str(journal["alignment_search_seconds"]),
            "text",
            "Search this far before and after the filename-derived time. The raw and adjusted offsets are both preserved.",
        ),
        FormField(
            "RECORDING CLOCK & KRAKEN LOG",
            "Minimum align confidence",
            "alignment_confidence",
            str(journal["alignment_min_confidence"]),
            "choice",
            "HIGH is the safe default. MEDIUM and LOW are retained as suggestions unless you explicitly lower this setting.",
            ("LOW", "MEDIUM", "HIGH"),
        ),
        FormField(
            "VAD DETECTORS",
            "Silero VAD",
            "silero",
            "silero" in enabled,
            "bool",
            "Neural VAD. Fast on CPU and useful as a modern speech detector.",
        ),
        FormField(
            "VAD DETECTORS",
            "WebRTC VAD",
            "webrtc",
            "webrtc" in enabled,
            "bool",
            "Lightweight binary VAD. It responded strongly to your FM repeater recordings.",
        ),
        FormField(
            "VAD DETECTORS",
            "TEN VAD",
            "ten",
            "ten" in enabled,
            "bool",
            "Lightweight 16 ms probability VAD. Install its isolated worker before enabling it.",
        ),
        FormField(
            "VAD DETECTORS",
            "RNNoise VAD",
            "rnnoise",
            "rnnoise" in enabled,
            "bool",
            "RNNoise's 10 ms speech probability. Enabling it creates one shared 48 kHz PCM cache.",
        ),
        FormField(
            "VAD DETECTORS",
            "pyannote.audio (optional)",
            "pyannote",
            "pyannote" in enabled,
            "bool",
            "Optional experimental vote. It is off by default so dependency trouble cannot block normal runs.",
        ),
        FormField(
            "VAD DETECTORS",
            "NeMo MarbleNet",
            "nemo",
            "nemo" in enabled,
            "bool",
            "NVIDIA neural frame VAD. Kept for comparison but off by default after poor Kraken results.",
        ),
        FormField(
            "TRANSCRIPTION EVIDENCE",
            "OpenAI Whisper",
            "whisper",
            bool(transcription["enabled"]),
            "bool",
            "Transcribes bounded VAD activity regions. Text is evidence beside VAD/logs, never another VAD vote.",
        ),
        FormField(
            "TRANSCRIPTION EVIDENCE",
            "Whisper model",
            "whisper_model",
            str(transcription["model"]),
            "text",
            "turbo is the large-v3-derived fast model. small.en is lighter for CPU experiments.",
        ),
        FormField(
            "TRANSCRIPTION EVIDENCE",
            "Whisper language",
            "whisper_language",
            str(transcription.get("language") or ""),
            "text",
            "Use en for your nets, or clear it to let Whisper detect the language.",
        ),
        FormField(
            "ANALYSIS",
            "Chunk length (seconds)",
            "chunk",
            str(analysis["chunk_seconds"]),
            "text",
            "Each detector reads bounded chunks. Sixty seconds is a practical default for long recordings.",
        ),
        FormField(
            "ANALYSIS",
            "Chunk overlap (seconds)",
            "overlap",
            str(analysis["chunk_overlap_seconds"]),
            "text",
            "Overlap protects speech near chunk boundaries.",
        ),
        FormField(
            "ANALYSIS",
            "Candidate pause max (ms)",
            "pause",
            str(analysis["pause_max_ms"]),
            "text",
            "Short internal non-speech gaps below this duration can become CANDIDATE_PAUSE labels.",
        ),
        FormField(
            "ANALYSIS",
            "Review padding (seconds)",
            "padding",
            str(review["padding_seconds"]),
            "text",
            "Extra audio before and after each disagreement selected for review.",
        ),
        FormField(
            "ANALYSIS",
            "Recursive directory scan",
            "recursive",
            bool(recordings["recursive"]),
            "bool",
            "Search inside subdirectories for MP3 recordings.",
        ),
        FormField(
            "ANALYSIS",
            "Allow partial detector run",
            "allow_partial",
            bool(config.get("run", {}).get("allow_partial", True)),
            "bool",
            "Finish the batch when an optional detector fails, while marking its vote unavailable.",
        ),
        FormField(
            "ANALYSIS",
            "Skip completed recordings",
            "skip_existing",
            bool(output.get("skip_existing", True)),
            "bool",
            "Useful for cron: recordings with a completed matching output are not analyzed again.",
        ),
        FormField(
            "RUN",
            "VIEW SAVED RUNS",
            "view_runs",
            None,
            "action",
            "Browse every summary found in the configured output directory, newest first.",
        ),
        FormField(
            "RUN",
            "CHECK INSTALLATION",
            "doctor",
            None,
            "action",
            "Check selected worker dependencies and Pyannote Hugging Face authentication.",
        ),
        FormField(
            "RUN",
            "RUN ANALYSIS",
            "start",
            None,
            "action",
            "Start the batch with the settings shown above.",
        ),
    ]


class KrakenTui:
    PAIR_TITLE = 1
    PAIR_BORDER = 2
    PAIR_ACTIVE = 3
    PAIR_MUTED = 4
    PAIR_SELECTED = 5
    PAIR_WARNING = 6
    PAIR_ERROR = 7
    PAIR_ACCENT = 8

    def __init__(
        self,
        stdscr: Any,
        initial_input: Path | None,
        requested_config: Path | None,
    ) -> None:
        self.stdscr = stdscr
        self.config, self.config_path = load_config(requested_config)
        self.fields = build_default_fields(initial_input, self.config)
        self.selected = 0
        self.message = f"Settings: {self.config_path}"
        self.message_kind = "status"
        self.colors_enabled = False
        self.quit_requested = False
        self._startup_history_shown = False

    def run(self) -> int:
        self._initialize_screen()
        while True:
            if not self._startup_history_shown:
                self._startup_history_shown = True
                if self._load_saved_runs():
                    self.show_saved_runs()
            self.draw_form()
            key = self.stdscr.getch()
            if key in (ord("q"), 27):
                self._safe_persist_config()
                return 0
            if key in (curses.KEY_UP, ord("k")):
                self.selected = (self.selected - 1) % len(self.fields)
            elif key in (curses.KEY_DOWN, ord("j"), 9):
                self.selected = (self.selected + 1) % len(self.fields)
            elif key in (curses.KEY_PPAGE,):
                self.selected = max(0, self.selected - 8)
            elif key in (curses.KEY_NPAGE,):
                self.selected = min(len(self.fields) - 1, self.selected + 8)
            elif key in (ord(" "), curses.KEY_LEFT, curses.KEY_RIGHT):
                self._cycle_or_toggle(self.fields[self.selected], key)
                self._safe_persist_config()
            elif key == ord("b") and self.fields[self.selected].kind == "path":
                field = self.fields[self.selected]
                chosen = self.browse_path(
                    str(field.value), mp3_only=field.key == "input"
                )
                if chosen is not None:
                    field.value = str(chosen)
                    self._safe_persist_config()
            elif key == ord("?"):
                self.show_help()
            elif key == ord("v"):
                self.show_saved_runs()
            elif key == ord("d"):
                self.show_diagnostics()
            elif key == ord("r"):
                self.run_analysis()
                if self.quit_requested:
                    return 0
            elif key in (10, 13, curses.KEY_ENTER):
                field = self.fields[self.selected]
                if field.kind in {"bool", "choice"}:
                    self._cycle_or_toggle(field, curses.KEY_RIGHT)
                elif field.kind in {"text", "path"}:
                    field.value = self.edit_value(field)
                    self._safe_persist_config()
                elif field.kind == "action":
                    if field.key == "start":
                        self.run_analysis()
                    elif field.key == "view_runs":
                        self.show_saved_runs()
                    elif field.key == "doctor":
                        self.show_diagnostics()
                    if self.quit_requested:
                        return 0

    def _initialize_screen(self) -> None:
        curses.curs_set(0)
        self.stdscr.keypad(True)
        if curses.has_colors():
            try:
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(self.PAIR_TITLE, curses.COLOR_CYAN, -1)
                curses.init_pair(self.PAIR_BORDER, curses.COLOR_BLUE, -1)
                curses.init_pair(self.PAIR_ACTIVE, curses.COLOR_GREEN, -1)
                curses.init_pair(self.PAIR_MUTED, curses.COLOR_WHITE, -1)
                curses.init_pair(
                    self.PAIR_SELECTED, curses.COLOR_BLACK, curses.COLOR_CYAN
                )
                curses.init_pair(self.PAIR_WARNING, curses.COLOR_YELLOW, -1)
                curses.init_pair(self.PAIR_ERROR, curses.COLOR_RED, -1)
                curses.init_pair(self.PAIR_ACCENT, curses.COLOR_MAGENTA, -1)
                self.colors_enabled = True
            except curses.error:
                self.colors_enabled = False

    def draw_form(self) -> None:
        self.stdscr.erase()
        height, width = self.stdscr.getmaxyx()
        if height < 20 or width < 68:
            self._put(0, 0, "KRAKEN RELAY / VAD LAB", curses.A_BOLD)
            self._put(2, 0, "Terminal is too small.")
            self._put(3, 0, "Resize to at least 68 columns x 20 rows.")
            self.stdscr.refresh()
            return

        self._draw_header(width)
        body_top = 3
        body_height = height - 6
        wide = width >= 104
        form_width = min(76, width - 2) if not wide else min(76, width - 31)
        self._box(body_top, 1, body_height, form_width, " ANALYSIS SETUP ")
        content_height = body_height - 2
        rows = self._form_rows()
        selected_row = next(
            index
            for index, row in enumerate(rows)
            if row[0] == "field" and row[1] == self.selected
        )
        scroll = max(0, selected_row - content_height + 1)
        visible = rows[scroll : scroll + content_height]
        for offset, (kind, value) in enumerate(visible, start=body_top + 1):
            if kind == "section":
                title = str(value)
                self._put(
                    offset,
                    3,
                    f" {title} ",
                    curses.A_BOLD | self._color(self.PAIR_ACCENT),
                )
                remaining = max(0, form_width - len(title) - 7)
                self._put(
                    offset,
                    5 + len(title),
                    "─" * remaining,
                    self._color(self.PAIR_BORDER),
                )
            else:
                self._draw_field(offset, 3, form_width - 4, int(value))

        if wide:
            help_left = form_width + 2
            help_width = width - help_left - 1
            self._draw_help_panel(body_top, help_left, body_height, help_width)

        self._draw_footer(height, width)
        self.stdscr.refresh()

    def _draw_header(self, width: int) -> None:
        title = " KRAKEN RELAY / VAD LAB "
        self._put(0, 1, title, curses.A_BOLD | self._color(self.PAIR_TITLE))
        version = f"v{__version__}"
        self._put(
            0, max(1, width - len(version) - 2), version, self._color(self.PAIR_MUTED)
        )
        subtitle = "FM repeater speech-state evaluation and dataset workbench"
        self._put(1, 2, subtitle, self._color(self.PAIR_MUTED))
        self._put(2, 1, "─" * max(1, width - 2), self._color(self.PAIR_BORDER))

    def _form_rows(self) -> list[tuple[str, str | int]]:
        rows: list[tuple[str, str | int]] = []
        previous_section: str | None = None
        for index, form_field in enumerate(self.fields):
            if form_field.section != previous_section:
                rows.append(("section", form_field.section))
                previous_section = form_field.section
            rows.append(("field", index))
        return rows

    def _draw_field(self, row: int, column: int, width: int, index: int) -> None:
        field = self.fields[index]
        selected = index == self.selected
        marker = "›" if selected else " "
        label_width = min(31, max(20, width // 2))
        label = field.label[:label_width].ljust(label_width)
        value = self._display_value(field, max(8, width - label_width - 4))
        text = f"{marker} {label} {value}"
        attribute = self._color(self.PAIR_SELECTED) | curses.A_BOLD if selected else 0
        if not selected and field.kind == "bool":
            attribute = self._color(
                self.PAIR_ACTIVE if bool(field.value) else self.PAIR_MUTED
            )
        elif not selected and field.kind == "action":
            attribute = self._color(self.PAIR_TITLE) | curses.A_BOLD
        elif not selected and field.key == "pyannote":
            attribute = self._color(self.PAIR_WARNING)
        self._put(row, column, text[:width].ljust(width), attribute)

    def _display_value(self, field: FormField, maximum: int) -> str:
        if field.kind == "bool":
            return "[ ON ]" if field.value else "[ off]"
        if field.kind == "action":
            return "[ ENTER TO START ]"
        value = str(field.value) if str(field.value) else "—"
        if len(value) > maximum:
            value = "…" + value[-(maximum - 1) :]
        return value

    def _draw_help_panel(self, top: int, left: int, height: int, width: int) -> None:
        self._box(top, left, height, width, " FIELD GUIDE ")
        field = self.fields[self.selected]
        row = top + 2
        self._put(
            row,
            left + 2,
            field.label[: max(1, width - 4)],
            curses.A_BOLD | self._color(self.PAIR_TITLE),
        )
        row += 2
        for line in textwrap.wrap(field.help_text, max(12, width - 4)):
            if row >= top + height - 9:
                break
            self._put(row, left + 2, line, self._color(self.PAIR_MUTED))
            row += 1

        plan_top = max(row + 1, top + height - 8)
        self._put(
            plan_top,
            left + 2,
            "CURRENT RUN",
            curses.A_BOLD | self._color(self.PAIR_ACCENT),
        )
        selected_detectors = [
            name for name in DETECTOR_NAMES if bool(self._value(name))
        ]
        journal = (
            "skipped"
            if self._value("skip_journal")
            else Path(str(self._value("journal_file"))).name
            if str(self._value("journal_file")).strip()
            else str(self._value("unit")) or "all journald"
        )
        details = [
            f"Detectors: {', '.join(selected_detectors) or 'none'}",
            f"Whisper:   {'on' if self._value('whisper') else 'off'}",
            f"Journal:   {journal}",
            f"Auto-align: {'on' if self._value('auto_align') else 'off'}",
            f"Output:    {self._display_path(str(self._value('output')), width - 13)}",
        ]
        for index, line in enumerate(details, start=plan_top + 1):
            if index < top + height - 1:
                self._put(index, left + 2, line[: max(1, width - 4)])

    def _draw_footer(self, height: int, width: int) -> None:
        message_attribute = self._color(
            self.PAIR_ERROR
            if self.message_kind == "error"
            else self.PAIR_WARNING
            if self.message_kind == "warning"
            else self.PAIR_ACTIVE
        )
        self._put(
            height - 2,
            1,
            self.message[: max(1, width - 2)],
            message_attribute | curses.A_BOLD,
        )
        keys = "↑↓ navigate  Enter edit  Space toggle  b browse  v runs  d check  r run  q quit"
        self._put(
            height - 1, 1, keys[: max(1, width - 2)], self._color(self.PAIR_MUTED)
        )

    def edit_value(self, field: FormField) -> str:
        height, width = self.stdscr.getmaxyx()
        dialog_width = min(max(54, len(field.label) + 16), width - 4)
        left = max(1, (width - dialog_width) // 2)
        top = max(2, height // 2 - 3)
        self._box(top, left, 7, dialog_width, f" EDIT {field.label.upper()} ")
        current = str(field.value) or "(blank)"
        self._put(top + 2, left + 2, f"Current: {current}"[: dialog_width - 4])
        self._put(
            top + 3,
            left + 2,
            "Blank keeps current. Type !clear to clear it.",
            self._color(self.PAIR_MUTED),
        )
        prompt = "> "
        self._put(top + 5, left + 2, prompt)
        self.stdscr.move(top + 5, left + 4)
        self.stdscr.refresh()
        curses.curs_set(1)
        curses.echo()
        try:
            raw = self.stdscr.getstr(top + 5, left + 4, max(1, dialog_width - 7))
            updated = raw.decode("utf-8", errors="replace").strip()
            if updated == "!clear":
                return ""
            return updated if updated else str(field.value)
        finally:
            curses.noecho()
            curses.curs_set(0)

    def _cycle_or_toggle(self, field: FormField, key: int) -> None:
        if field.kind == "bool":
            field.value = not field.value
        elif field.kind == "choice" and field.choices:
            current = field.choices.index(str(field.value))
            direction = -1 if key == curses.KEY_LEFT else 1
            field.value = field.choices[(current + direction) % len(field.choices)]

    def run_analysis(self) -> None:
        detectors = [name for name in DETECTOR_NAMES if bool(self._value(name))]
        if not detectors:
            self._set_message("Select at least one detector.", "error")
            return
        try:
            self._persist_config()
            input_path = resolve_configured_path(
                self.config["recordings"]["input"], self.config_path
            )
            if input_path is None:
                raise KrakenVadError("Choose a recording or directory.")
            recordings = discover_recordings(
                input_path,
                str(self.config["recordings"].get("glob", "*.mp3")),
                bool(self.config["recordings"]["recursive"]),
            )
            options = analysis_options_from_config(self.config, self.config_path)
            if options.skip_journal and options.journal_file:
                raise KrakenVadError(
                    "Choose either Skip journal or a journal export file, not both."
                )
        except (ValueError, KrakenVadError) as exc:
            self._set_message(str(exc), "error")
            return

        log_lines: list[tuple[str, str]] = []
        view_state = RunViewState(
            detector_total=len(detectors),
            detector_status={name: "pending" for name in detectors},
        )

        def callback(event: ProgressEvent) -> None:
            view_state.update(event)
            if event.kind != "heartbeat":
                log_lines.append((event.kind, event.message))
                if len(log_lines) > 600:
                    del log_lines[:100]
            self.draw_progress(log_lines, event, detectors, view_state)

        results, errors = analyze_batch(recordings, options, callback)
        if results or errors:
            self.show_results(results, errors)
        else:
            self._set_message(
                "Everything in that folder already has a completed output.", "status"
            )
            self.show_saved_runs()
        if errors:
            self._set_message(
                f"Batch finished with {len(errors)} recording error(s).", "error"
            )
        elif any(result.partial for result in results):
            self._set_message(
                "Batch finished. One or more optional detector runs failed.",
                "warning",
            )
        else:
            self._set_message(
                f"Complete: {len(results)} recording(s) analyzed.", "status"
            )

    def draw_progress(
        self,
        lines: list[tuple[str, str]],
        event: ProgressEvent,
        detectors: list[str],
        view_state: RunViewState,
    ) -> None:
        self.stdscr.erase()
        height, width = self.stdscr.getmaxyx()
        if height < 20 or width < 68:
            self._put(0, 0, "KRAKEN RELAY / VAD LAB", curses.A_BOLD)
            self._put(2, 0, "Analysis is running, but this terminal is too small.")
            self._put(3, 0, "Resize to at least 68 columns x 20 rows.")
            self.stdscr.refresh()
            return
        self._draw_header(width)
        self._box(3, 1, 10, width - 2, " LIVE RUN ")
        spinner = ("◐", "◓", "◑", "◒")[view_state.pulse % 4]
        recording = event.recording or "Preparing batch"
        self._put(
            4,
            3,
            f"{spinner}  {recording}"[: width - 6],
            curses.A_BOLD | self._color(self.PAIR_TITLE),
        )

        batch_label = (
            f"Batch {view_state.recording_current}/{view_state.recording_total}"
            if view_state.recording_total
            else "Batch"
        )
        self._put(5, 3, batch_label, curses.A_BOLD)
        self._draw_progress_bar(5, 19, width - 23, view_state.batch_fraction)

        detector_label = (
            f"VAD {view_state.detector_current}/{view_state.detector_total}"
            if view_state.detector_total
            else "VAD"
        )
        self._put(7, 3, detector_label, curses.A_BOLD)
        self._draw_progress_bar(7, 19, width - 23, view_state.detector_fraction)

        self._put(9, 3, "Phase", curses.A_BOLD)
        phase_column = 10
        meter_column = max(31, width - 31)
        self._put(
            9,
            phase_column,
            view_state.phase_label[: max(1, meter_column - phase_column - 1)],
            self._color(self.PAIR_ACCENT),
        )
        if view_state.phase_total:
            phase_fraction = min(
                1.0,
                max(0.0, view_state.phase_current / view_state.phase_total),
            )
            self._draw_progress_bar(
                9, meter_column, width - meter_column - 4, phase_fraction
            )
        else:
            self._draw_activity_meter(
                9,
                max(35, width - 25),
                min(21, width - max(35, width - 25) - 4),
                view_state.pulse,
            )

        chip_row = 11
        column = 3
        for name in detectors:
            status = view_state.detector_status.get(name, "pending")
            symbol = {
                "pending": "·",
                "running": "●",
                "done": "✓",
                "error": "!",
            }.get(status, "·")
            chip = f" {symbol} {name.upper()} "
            pair = {
                "pending": self.PAIR_MUTED,
                "running": self.PAIR_SELECTED,
                "done": self.PAIR_ACTIVE,
                "error": self.PAIR_ERROR,
            }.get(status, self.PAIR_MUTED)
            attribute = self._color(pair)
            self._put(chip_row, column, chip, attribute | curses.A_BOLD)
            column += len(chip) + 1

        log_top = 13
        log_height = max(5, height - log_top - 2)
        self._box(log_top, 1, log_height, width - 2, " EVENT LOG ")
        available = max(1, log_height - 2)
        for row, (kind, message) in enumerate(lines[-available:], start=log_top + 1):
            attribute = self._color(
                self.PAIR_ERROR
                if kind == "error"
                else self.PAIR_ACTIVE
                if kind == "complete"
                else self.PAIR_WARNING
                if kind == "alignment"
                else self.PAIR_MUTED
            )
            self._put(row, 3, message[: max(1, width - 6)], attribute)
        self._put(height - 1, 2, "Ctrl+C stops the run", self._color(self.PAIR_MUTED))
        self.stdscr.refresh()

    def show_results(
        self,
        results: list[AnalysisResult] | list[SavedRun],
        errors: list[tuple[Path, str]],
        heading: str = "COMPLETE",
        quit_on_q: bool = True,
    ) -> None:
        selected = 0
        while True:
            self.stdscr.erase()
            height, width = self.stdscr.getmaxyx()
            self._draw_header(width)
            status = heading if not errors else "COMPLETED WITH ERRORS"
            status_pair = self.PAIR_ACTIVE if not errors else self.PAIR_ERROR
            self._put(3, 2, status, curses.A_BOLD | self._color(status_pair))
            clips = sum(result.review_clip_count for result in results)
            self._put(
                4,
                2,
                f"{len(results)} recording(s) analyzed  •  {clips} review clip(s)  •  {len(errors)} error(s)",
            )

            list_width = min(48, max(30, width // 3))
            self._box(6, 1, height - 9, list_width, " RECORDINGS / RUNS ")
            for row, result_index in enumerate(
                range(
                    max(0, selected - (height - 13)),
                    min(len(results), selected + height - 12),
                ),
                start=7,
            ):
                result = results[result_index]
                marker = "›" if result_index == selected else " "
                state = "PARTIAL" if result.partial else "COMPLETED"
                text = f"{marker} {result.recording.stem} [{state}]"
                attribute = (
                    self._color(self.PAIR_SELECTED) | curses.A_BOLD
                    if result_index == selected
                    else self._color(
                        self.PAIR_WARNING if result.partial else self.PAIR_ACTIVE
                    )
                )
                self._put(
                    row, 3, text[: list_width - 4].ljust(list_width - 4), attribute
                )

            detail_left = list_width + 2
            detail_width = width - detail_left - 1
            self._box(
                6, detail_left, height - 9, detail_width, " PLAIN-ENGLISH SUMMARY "
            )
            if results:
                self._draw_result_detail(
                    results[selected], 7, detail_left + 2, height - 12, detail_width - 4
                )
            elif errors:
                self._put(
                    8,
                    detail_left + 2,
                    errors[0][1][: detail_width - 4],
                    self._color(self.PAIR_ERROR),
                )

            self._put(
                height - 2,
                2,
                "↑↓ choose run   o open output folder   Enter/q return to setup",
                self._color(self.PAIR_MUTED),
            )
            self.stdscr.refresh()
            key = self.stdscr.getch()
            if key in (ord("q"), 27):
                if quit_on_q:
                    self.quit_requested = True
                return
            if key in (10, 13, curses.KEY_ENTER):
                return
            if results and key in (curses.KEY_UP, ord("k")):
                selected = (selected - 1) % len(results)
            elif results and key in (curses.KEY_DOWN, ord("j")):
                selected = (selected + 1) % len(results)
            elif results and key == ord("o"):
                self._open_path(results[selected].output_directory)

    def _draw_result_detail(
        self, result: AnalysisResult, top: int, left: int, height: int, width: int
    ) -> None:
        summary = result.summary
        row = top
        duration = self._format_duration(float(summary.get("duration_seconds", 0)))
        self._put(
            row,
            left,
            result.recording.name[:width],
            curses.A_BOLD | self._color(self.PAIR_TITLE),
        )
        row += 1
        self._put(
            row,
            left,
            f"Duration: {duration}   Review clips: {result.review_clip_count}",
        )
        row += 2
        alignment = summary.get("journal_alignment", {})
        if alignment.get("status") == "skipped":
            self._put(row, left, "Journal: skipped", self._color(self.PAIR_MUTED))
        else:
            applied = "applied" if alignment.get("auto_applied") else "not applied"
            self._put(
                row,
                left,
                f"Journal shift: {float(alignment.get('total_offset_seconds', 0)):+.2f}s  "
                f"Auto-align: {alignment.get('confidence', 'LOW')} ({applied})"[:width],
                self._color(
                    self.PAIR_WARNING
                    if not alignment.get("comparison_enabled")
                    else self.PAIR_ACTIVE
                ),
            )
        row += 1
        kraken = summary.get("kraken_transmissions", {})
        self._put(
            row,
            left,
            f"Kraken: {kraken.get('interval_count', 0)} transmission window(s), "
            f"{float(kraken.get('active_percent', 0)):.1f}% active"[:width],
        )
        row += 2
        self._put(
            row,
            left,
            "DETECTOR          SEGMENTS    SPEECH      STATUS",
            curses.A_BOLD | self._color(self.PAIR_ACCENT),
        )
        row += 1
        for name, detector in summary.get("detectors", {}).items():
            if row >= top + height - 4:
                break
            status = str(detector.get("status", "?"))
            speech = self._format_duration(float(detector.get("speech_seconds", 0)))
            status_label = "COMPLETED" if status == "ok" else status.upper()
            line = f"{name:<17} {int(detector.get('segment_count', 0)):>6}      {speech:>7}      {status_label}"
            self._put(
                row,
                left,
                line[:width],
                self._color(self.PAIR_ACTIVE if status == "ok" else self.PAIR_ERROR),
            )
            row += 1
        transcription = summary.get("transcription", {})
        if row < top + height - 4:
            row += 1
            self._put(
                row,
                left,
                f"Whisper: {str(transcription.get('status', 'disabled')).upper()}  "
                f"model={transcription.get('model') or '—'}  "
                f"word evidence={int(transcription.get('evidence_segment_count', 0))}"[
                    :width
                ],
                self._color(
                    self.PAIR_ACTIVE
                    if transcription.get("status") == "ok"
                    else self.PAIR_MUTED
                    if transcription.get("status") == "disabled"
                    else self.PAIR_WARNING
                ),
            )
            row += 1
            preview = str(transcription.get("text_preview", "")).strip()
            if preview and row < top + height - 3:
                self._put(
                    row, left, f"Text: {preview}"[:width], self._color(self.PAIR_MUTED)
                )
                row += 1
        warnings = summary.get("warnings", [])
        if warnings and row < top + height - 2:
            row += 1
            self._put(
                row, left, "NOTES", curses.A_BOLD | self._color(self.PAIR_WARNING)
            )
            row += 1
            for warning in warnings:
                for line in textwrap.wrap(str(warning), max(12, width - 2)):
                    if row >= top + height:
                        return
                    self._put(
                        row,
                        left,
                        "• " + line[: max(1, width - 2)],
                        self._color(self.PAIR_WARNING),
                    )
                    row += 1

    def browse_path(self, initial: str, mp3_only: bool) -> Path | None:
        candidate = Path(initial).expanduser()
        current = candidate if candidate.is_dir() else candidate.parent
        if not current.is_dir():
            current = Path.cwd()
        selected = 0
        while True:
            try:
                directories = sorted(
                    (path for path in current.iterdir() if path.is_dir()),
                    key=lambda path: path.name.lower(),
                )
                files = sorted(
                    (
                        path
                        for path in current.iterdir()
                        if path.is_file()
                        and (not mp3_only or path.suffix.lower() == ".mp3")
                    ),
                    key=lambda path: path.name.lower(),
                )
            except OSError as exc:
                self._set_message(f"Cannot browse {current}: {exc}", "error")
                return None
            entries = [current.parent] + directories + files
            selected = min(selected, max(0, len(entries) - 1))
            self.stdscr.erase()
            height, width = self.stdscr.getmaxyx()
            self._draw_header(width)
            self._box(3, 1, height - 6, width - 2, " FILE BROWSER ")
            self._put(
                5,
                3,
                str(current)[: width - 6],
                curses.A_BOLD | self._color(self.PAIR_TITLE),
            )
            available = max(1, height - 10)
            scroll = max(0, selected - available + 1)
            for row, index in enumerate(
                range(scroll, min(len(entries), scroll + available)), start=7
            ):
                path = entries[index]
                name = (
                    "../" if index == 0 else path.name + ("/" if path.is_dir() else "")
                )
                attribute = (
                    self._color(self.PAIR_SELECTED) | curses.A_BOLD
                    if index == selected
                    else 0
                )
                self._put(
                    row,
                    4,
                    name[: max(1, width - 8)].ljust(max(1, width - 8)),
                    attribute,
                )
            self._put(
                height - 2,
                3,
                "Enter open/select file   s select this directory   q cancel",
                self._color(self.PAIR_MUTED),
            )
            self.stdscr.refresh()
            key = self.stdscr.getch()
            if key in (ord("q"), 27):
                return None
            if key in (curses.KEY_UP, ord("k")):
                selected = (selected - 1) % len(entries)
            elif key in (curses.KEY_DOWN, ord("j")):
                selected = (selected + 1) % len(entries)
            elif key == ord("s"):
                return current
            elif key in (10, 13, curses.KEY_ENTER):
                chosen = entries[selected]
                if chosen.is_dir():
                    current = chosen.resolve()
                    selected = 0
                else:
                    return chosen

    def show_help(self) -> None:
        self.stdscr.erase()
        height, width = self.stdscr.getmaxyx()
        self._draw_header(width)
        self._box(3, 2, height - 6, width - 4, " QUICK GUIDE ")
        lines = [
            "1. Pick one MP3 or a directory of recordings.",
            "2. Pick kraken-fixed.log, or enable Skip journal for audio-only analysis.",
            "3. Enable only worker environments you installed; use d to check them.",
            "4. HIGH-confidence auto-alignment is applied; weaker matches are suggestions.",
            "5. Whisper text is evidence and never becomes a VAD vote.",
            "6. Use v to browse every prior run in the output folder.",
            "",
            "The filename format for your recordings is:",
            "    krakenrelay_%Y-%m-%d_%H%M",
            "",
            "Press any key to return.",
        ]
        row = 5
        for paragraph in lines:
            wrapped = textwrap.wrap(paragraph, max(20, width - 10)) or [""]
            for line in wrapped:
                if row >= height - 3:
                    break
                self._put(row, 5, line)
                row += 1
        self.stdscr.refresh()
        self.stdscr.getch()

    def show_saved_runs(self) -> None:
        runs = self._load_saved_runs()
        if not runs:
            self._set_message(
                "No completed summary.json files were found in the output folder.",
                "warning",
            )
            return
        self.show_results(
            runs,
            [],
            heading=f"SAVED RUNS ({len(runs)})",
            quit_on_q=False,
        )

    def _load_saved_runs(self) -> list[SavedRun]:
        try:
            self._persist_config(show_message=False)
            options = analysis_options_from_config(self.config, self.config_path)
        except (KrakenVadError, TypeError, ValueError):
            return []
        root = options.output_root
        if not root.is_dir():
            return []
        found: list[tuple[int, SavedRun]] = []
        for summary_path in root.rglob("summary.json"):
            if "_pcm_cache" in summary_path.parts:
                continue
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                recording = Path(str(summary.get("source_recording", "unknown.mp3")))
                run = SavedRun(
                    recording=recording,
                    output_directory=summary_path.parent,
                    review_clip_count=int(summary.get("review_clip_count", 0)),
                    partial=bool(summary.get("partial", False)),
                    summary=summary,
                )
                found.append((summary_path.stat().st_mtime_ns, run))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        found.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in found]

    def show_diagnostics(self) -> None:
        from .diagnostics import check_components

        try:
            self._persist_config(show_message=False)
            options = analysis_options_from_config(self.config, self.config_path)
            names = list(options.detectors)
            if options.transcription_enabled:
                names.append("whisper")
            if not names:
                raise KrakenVadError("Select at least one detector or Whisper.")
            self.stdscr.erase()
            height, width = self.stdscr.getmaxyx()
            self._draw_header(width)
            self._box(3, 2, height - 6, width - 4, " INSTALLATION CHECK ")
            self._put(
                6,
                5,
                "Checking isolated workers…",
                curses.A_BOLD | self._color(self.PAIR_ACCENT),
            )
            self._draw_activity_meter(8, 5, max(8, width - 12), 3)
            self.stdscr.refresh()
            results = check_components(options, names, load_models=False)
        except (KrakenVadError, TypeError, ValueError) as exc:
            self._set_message(str(exc), "error")
            return

        while True:
            self.stdscr.erase()
            height, width = self.stdscr.getmaxyx()
            self._draw_header(width)
            self._box(3, 2, height - 6, width - 4, " INSTALLATION CHECK ")
            row = 5
            for result in results:
                status = result["status"]
                attribute = self._color(
                    self.PAIR_ACTIVE if status == "OK" else self.PAIR_ERROR
                )
                self._put(
                    row,
                    5,
                    f"{result['component']:<10} {status}"[: max(1, width - 10)],
                    curses.A_BOLD | attribute,
                )
                row += 1
                for line in textwrap.wrap(
                    str(result.get("message", "")), max(20, width - 14)
                ):
                    if row >= height - 6:
                        break
                    self._put(row, 9, line, self._color(self.PAIR_MUTED))
                    row += 1
                row += 1
            if (
                any(
                    item["component"] == "pyannote" and item["status"] != "OK"
                    for item in results
                )
                and row < height - 5
            ):
                self._put(
                    row,
                    5,
                    "Pyannote: accept both gated models, then run .venv-pyannote/bin/hf auth login",
                    self._color(self.PAIR_WARNING),
                )
            self._put(
                height - 2,
                4,
                "Press any key to return. CLI full test: kraken-vad doctor --load-models",
                self._color(self.PAIR_MUTED),
            )
            self.stdscr.refresh()
            self.stdscr.getch()
            return

    def _persist_config(self, show_message: bool = True) -> None:
        recordings = self.config["recordings"]
        recordings.update(
            {
                "input": str(self._value("input")),
                "timezone": str(self._value("timezone")),
                "filename_time_format": str(self._value("time_format")),
                "filename_time_regex": str(self._value("time_regex")).strip() or None,
                "recursive": bool(self._value("recursive")),
            }
        )
        output = self.config["output"]
        output["directory"] = str(self._value("output"))
        output["skip_existing"] = bool(self._value("skip_existing"))
        journal = self.config["journal"]
        journal.update(
            {
                "file": str(self._value("journal_file")).strip() or None,
                "unit": str(self._value("unit")).strip() or None,
                "patterns": str(self._value("journal_patterns")).strip() or None,
                "skip": bool(self._value("skip_journal")),
                "manual_offset_seconds": float(self._value("journal_offset")),
                "auto_align": bool(self._value("auto_align")),
                "alignment_search_seconds": float(self._value("alignment_search")),
                "alignment_min_confidence": str(self._value("alignment_confidence")),
            }
        )
        self.config["detectors"]["enabled"] = [
            name for name in DETECTOR_NAMES if bool(self._value(name))
        ]
        transcription = self.config["transcription"]
        transcription.update(
            {
                "enabled": bool(self._value("whisper")),
                "model": str(self._value("whisper_model")),
                "language": str(self._value("whisper_language")).strip() or None,
            }
        )
        analysis = self.config["analysis"]
        analysis.update(
            {
                "chunk_seconds": float(self._value("chunk")),
                "chunk_overlap_seconds": float(self._value("overlap")),
                "pause_max_ms": int(self._value("pause")),
            }
        )
        self.config["review"]["padding_seconds"] = float(self._value("padding"))
        self.config.setdefault("run", {})["allow_partial"] = bool(
            self._value("allow_partial")
        )
        save_config(self.config_path, self.config)
        if show_message:
            self._set_message(f"Settings saved to {self.config_path}", "status")

    def _safe_persist_config(self) -> bool:
        """Save an interactive edit without letting one typo crash curses."""
        try:
            self._persist_config()
        except (KrakenVadError, TypeError, ValueError) as exc:
            self._set_message(f"Setting not saved: {exc}", "error")
            return False
        return True

    def _draw_progress_bar(
        self, row: int, column: int, width: int, fraction: float
    ) -> None:
        usable = max(10, width - 9)
        filled = round(usable * fraction)
        bar = "█" * filled + "░" * (usable - filled)
        self._put(row, column, bar, self._color(self.PAIR_ACTIVE))
        self._put(row, column + usable + 1, f"{fraction * 100:5.1f}%")

    def _draw_activity_meter(
        self, row: int, column: int, width: int, pulse: int
    ) -> None:
        usable = max(3, width - 2)
        cycle = max(1, (usable - 1) * 2)
        position = pulse % cycle
        if position >= usable:
            position = cycle - position
        meter = ["·"] * usable
        meter[position] = "◆"
        self._put(
            row,
            column,
            "[" + "".join(meter) + "]",
            self._color(self.PAIR_ACCENT),
        )

    def _box(
        self, top: int, left: int, height: int, width: int, title: str = ""
    ) -> None:
        if height < 2 or width < 4:
            return
        attribute = self._color(self.PAIR_BORDER)
        self._put(top, left, "╭" + "─" * (width - 2) + "╮", attribute)
        for row in range(top + 1, top + height - 1):
            self._put(row, left, "│", attribute)
            self._put(row, left + width - 1, "│", attribute)
        self._put(top + height - 1, left, "╰" + "─" * (width - 2) + "╯", attribute)
        if title:
            self._put(
                top,
                left + 2,
                title[: max(0, width - 4)],
                curses.A_BOLD | self._color(self.PAIR_TITLE),
            )

    def _value(self, key: str) -> Any:
        return next(field.value for field in self.fields if field.key == key)

    def _set_message(self, message: str, kind: str) -> None:
        self.message = message
        self.message_kind = kind

    def _color(self, pair: int) -> int:
        return curses.color_pair(pair) if self.colors_enabled else 0

    def _put(self, row: int, column: int, text: str, attribute: int = 0) -> None:
        height, width = self.stdscr.getmaxyx()
        if 0 <= row < height and 0 <= column < width:
            try:
                self.stdscr.addstr(
                    row, column, text[: max(0, width - column - 1)], attribute
                )
            except curses.error:
                pass

    @staticmethod
    def _display_path(value: str, maximum: int) -> str:
        if len(value) <= maximum:
            return value
        return "…" + value[-max(1, maximum - 1) :]

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total = max(0, round(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"

    @staticmethod
    def _open_path(path: Path) -> None:
        opener = shutil.which("open") or shutil.which("xdg-open")
        if opener:
            subprocess.Popen(
                [opener, str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def launch_tui(
    initial_input: Path | None = None,
    config_path: Path | None = None,
) -> int:
    if curses is None:
        raise KrakenVadError(
            "curses is unavailable. On Windows, install the 'tui-win' optional extra."
        )
    return int(
        curses.wrapper(
            lambda stdscr: KrakenTui(stdscr, initial_input, config_path).run()
        )
    )
