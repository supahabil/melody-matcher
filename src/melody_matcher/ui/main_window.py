"""Main PySide6 desktop window for Melody Matcher."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from melody_matcher.alignment.scorer import format_timestamp
from melody_matcher.config import EngineConfig
from melody_matcher.engine import MelodySearchEngine
from melody_matcher.indexing.builder import IndexStats
from melody_matcher.ingestion.audio_loader import AudioData, load_audio, strip_ansi
from melody_matcher.ingestion.mic_capture import MicRecorder
from melody_matcher.models import AlignmentMode, MatchResult, MelodySequence
from melody_matcher.ui.audio_player import AudioSegmentPlayer
from melody_matcher.ui.note_transfer_widget import MatchVisualizerWidget
from melody_matcher.ui.waveform_widget import WaveformWidget
from melody_matcher.ui.workers import BatchIndexWorker, LoadAudioWorker, SearchWorker


def _default_index_dir() -> Path:
    """Prefer an existing local real_index if present, else `./melody_index`."""
    candidates = [
        Path.cwd() / "data" / "real_index",
        Path(__file__).resolve().parents[3] / "data" / "real_index",
        Path.cwd() / "melody_index",
    ]
    for path in candidates:
        if (path / "melody_store.sqlite3").exists():
            return path
    return Path.cwd() / "melody_index"


class MainWindow(QMainWindow):
    """Melody Matcher Studio Desktop Application."""

    def __init__(self, *, index_dir: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Melody Matcher — MIR Subsequence Studio")
        self.resize(1360, 860)

        self._config = EngineConfig()
        self._index_dir = (index_dir or _default_index_dir()).resolve()
        self._current_audio: AudioData | None = None
        self._current_is_mic = False
        self._matches: list[MatchResult] = []
        self._syncing_region = False

        self._player = AudioSegmentPlayer(self)
        self._player.position_changed.connect(self._on_playhead_moved)
        self._player.clip_progress_changed.connect(self._on_clip_progress)
        self._player.playback_finished.connect(self._on_playback_finished)

        # Active A/B pattern comparison state + cached matched clip for instant switching
        self._playing_lane: str | None = None  # "query" | "match" | "query_region" | None
        self._ab_queue_next_match = False
        self._cached_match_audio: tuple[tuple[str, float, float], AudioData] | None = None

        self._mic = MicRecorder(sample_rate=self._config.extraction.audio_sample_rate)
        self._mic_level = 0.0
        self._mic_elapsed = 0.0
        self._mic_timer = QTimer(self)
        self._mic_timer.setInterval(80)
        self._mic_timer.timeout.connect(self._on_mic_tick)

        self._load_worker: LoadAudioWorker | None = None
        self._search_worker: SearchWorker | None = None
        self._index_worker: BatchIndexWorker | None = None

        self._build_ui()
        self._refresh_index_stats()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(14, 12, 14, 10)
        main_layout.setSpacing(10)

        # 1. Top Source & Corpus Bar
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(12, 10, 12, 10)
        top_layout.setSpacing(8)

        row_source = QHBoxLayout()
        row_source.setSpacing(8)
        row_source.addWidget(QLabel("Query Audio / URL:"))

        self.input_source = QLineEdit()
        self.input_source.setPlaceholderText("Drop/browse an MP3/WAV file or paste a YouTube URL...")
        row_source.addWidget(self.input_source, stretch=1)

        self.btn_browse = QPushButton("Browse File...")
        self.btn_browse.clicked.connect(self._on_browse_audio)
        row_source.addWidget(self.btn_browse)

        self.btn_load = QPushButton("Load")
        self.btn_load.clicked.connect(self._on_load_source)
        row_source.addWidget(self.btn_load)

        self.btn_record = QPushButton("🎤 Sing / Hum")
        self.btn_record.setObjectName("RecordButton")
        self.btn_record.setProperty("recording", "false")
        self.btn_record.clicked.connect(self._on_toggle_record)
        row_source.addWidget(self.btn_record)

        self.mic_bar = QProgressBar()
        self.mic_bar.setRange(0, 100)
        self.mic_bar.setFixedWidth(90)
        self.mic_bar.setFormat("Mic")
        self.mic_bar.hide()
        row_source.addWidget(self.mic_bar)

        top_layout.addLayout(row_source)

        row_corpus = QHBoxLayout()
        row_corpus.setSpacing(8)
        row_corpus.addWidget(QLabel("Reference Index:"))

        self.input_index_dir = QLineEdit(str(self._index_dir))
        self.input_index_dir.setReadOnly(True)
        row_corpus.addWidget(self.input_index_dir, stretch=1)

        self.lbl_index_stats = QLabel("0 tracks")
        self.lbl_index_stats.setObjectName("MutedLabel")
        row_corpus.addWidget(self.lbl_index_stats)

        btn_choose_idx = QPushButton("Change Index...")
        btn_choose_idx.clicked.connect(self._on_choose_index_dir)
        row_corpus.addWidget(btn_choose_idx)

        self.btn_index_audio = QPushButton("+ Index Audio Folder")
        self.btn_index_audio.clicked.connect(lambda: self._on_batch_index("audio"))
        row_corpus.addWidget(self.btn_index_audio)

        self.btn_index_midi = QPushButton("+ Index MIDI Folder")
        self.btn_index_midi.clicked.connect(lambda: self._on_batch_index("midi"))
        row_corpus.addWidget(self.btn_index_midi)

        top_layout.addLayout(row_corpus)
        main_layout.addWidget(top_card)

        # 2. Waveform & Search Controls Card
        wave_card = QFrame()
        wave_card.setObjectName("Card")
        wave_layout = QVBoxLayout(wave_card)
        wave_layout.setContentsMargins(12, 10, 12, 10)
        wave_layout.setSpacing(8)

        wave_header = QHBoxLayout()
        self.lbl_query_title = QLabel("No query audio loaded — load a file, paste a URL, or sing into your mic")
        self.lbl_query_title.setObjectName("SectionTitle")
        wave_header.addWidget(self.lbl_query_title, stretch=1)

        self.btn_play_query = QPushButton("▶ Play Query Selection")
        self.btn_play_query.setEnabled(False)
        self.btn_play_query.clicked.connect(self._on_play_query)
        wave_header.addWidget(self.btn_play_query)

        self.btn_stop_audio = QPushButton("■ Stop")
        self.btn_stop_audio.setEnabled(False)
        self.btn_stop_audio.clicked.connect(self._stop_all_playback)
        wave_header.addWidget(self.btn_stop_audio)

        wave_layout.addLayout(wave_header)

        self.waveform = WaveformWidget()
        self.waveform.region_changed.connect(self._on_waveform_region_changed)
        wave_layout.addWidget(self.waveform)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        self.chk_use_range = QCheckBox("Focus on Selected Range:")
        self.chk_use_range.setChecked(True)
        self.chk_use_range.toggled.connect(self._on_use_range_toggled)
        ctrl_row.addWidget(self.chk_use_range)

        self.spin_start = QDoubleSpinBox()
        self.spin_start.setSuffix(" s")
        self.spin_start.setDecimals(1)
        self.spin_start.setRange(0.0, 3600.0)
        self.spin_start.valueChanged.connect(self._on_spin_changed)
        ctrl_row.addWidget(self.spin_start)

        ctrl_row.addWidget(QLabel("to"))

        self.spin_end = QDoubleSpinBox()
        self.spin_end.setSuffix(" s")
        self.spin_end.setDecimals(1)
        self.spin_end.setRange(0.0, 3600.0)
        self.spin_end.valueChanged.connect(self._on_spin_changed)
        ctrl_row.addWidget(self.spin_end)

        ctrl_row.addSpacing(12)

        self.chk_exclude_covers = QCheckBox("Exclude Covers of Same Song")
        self.chk_exclude_covers.setChecked(True)
        self.chk_exclude_covers.setToolTip(
            "Filters out remasters, piano/acoustic covers, and alternate versions of the query song."
        )
        ctrl_row.addWidget(self.chk_exclude_covers)

        ctrl_row.addWidget(QLabel("Mode:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Auto", AlignmentMode.AUTO)
        self.combo_mode.addItem("Subsequence DTW (Clip / Riff)", AlignmentMode.SUBSEQUENCE_DTW)
        self.combo_mode.addItem("Local Smith-Waterman (Full Song)", AlignmentMode.LOCAL_SMITH_WATERMAN)
        ctrl_row.addWidget(self.combo_mode)

        ctrl_row.addStretch(1)

        self.btn_search = QPushButton("🔍 Find Matching Melodies")
        self.btn_search.setObjectName("PrimaryButton")
        self.btn_search.setEnabled(False)
        self.btn_search.clicked.connect(self._on_run_search)
        ctrl_row.addWidget(self.btn_search)

        wave_layout.addLayout(ctrl_row)
        main_layout.addWidget(wave_card)

        # 3. Lower Split Deck: Matches Table (Left) + Note-Transfer Visualizer (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel: Ranked Matches
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        left_header = QHBoxLayout()
        lbl_res = QLabel("Ranked Melodic Matches")
        lbl_res.setObjectName("SectionTitle")
        left_header.addWidget(lbl_res, stretch=1)

        self.btn_play_match = QPushButton("▶ Play Matched Segment")
        self.btn_play_match.setEnabled(False)
        self.btn_play_match.clicked.connect(self._on_play_selected_match)
        left_header.addWidget(self.btn_play_match)
        left_layout.addLayout(left_header)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["#", "Match", "Song", "Query Span", "Matched Span", "Key Offset", "Tempo"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_match_selected)
        left_layout.addWidget(self.table, stretch=1)

        splitter.addWidget(left_card)

        # Right panel: Note-Transfer Animation & Contour Overlay
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(10, 10, 10, 10)
        self.visualizer = MatchVisualizerWidget()
        self.visualizer.play_lane_requested.connect(self._on_play_pattern_lane)
        self.visualizer.alternate_ab_requested.connect(self._on_play_ab_alternate)
        self.visualizer.stop_audio_requested.connect(self._stop_all_playback)
        right_layout.addWidget(self.visualizer, stretch=1)
        splitter.addWidget(right_card)

        splitter.setSizes([560, 760])
        main_layout.addWidget(splitter, stretch=1)

        # 4. Status Bar + Progress Bar
        status = QStatusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.hide()
        status.addPermanentWidget(self.progress_bar)
        self.setStatusBar(status)
        self.statusBar().showMessage("Ready.")

    # ------------------------------------------------------------------
    # Source Loading & Mic Recording
    # ------------------------------------------------------------------

    def _on_browse_audio(self) -> None:
        start_dir = str(Path.cwd() / "data" / "real_test") if (Path.cwd() / "data" / "real_test").exists() else str(Path.home())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            start_dir,
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg);;All Files (*)",
        )
        if file_path:
            self.input_source.setText(file_path)
            self._on_load_source()

    def _on_load_source(self) -> None:
        source = self.input_source.text().strip()
        if not source:
            return
        self._player.stop()
        self.btn_load.setEnabled(False)
        self.btn_search.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.statusBar().showMessage(f"Loading audio: {source} ...")

        self._load_worker = LoadAudioWorker(
            source, target_sr=self._config.extraction.audio_sample_rate
        )
        self._load_worker.loaded.connect(self._on_audio_loaded)
        self._load_worker.failed.connect(self._on_worker_error)
        self._load_worker.start()

    def _on_audio_loaded(self, audio: AudioData, *, is_mic: bool = False) -> None:
        self._current_audio = audio
        self._current_is_mic = is_mic
        self.btn_load.setEnabled(True)
        self.btn_search.setEnabled(True)
        self.btn_play_query.setEnabled(True)
        self.progress_bar.hide()

        self.lbl_query_title.setText(
            f"{audio.title}  ({format_timestamp(audio.duration)})"
            + ("  [Mic / Query-by-Humming]" if is_mic else "")
        )
        self.waveform.set_waveform(audio.samples, audio.sample_rate)

        s, e = self.waveform.get_region()
        self._sync_spinboxes(s, e, max_dur=audio.duration)
        self.chk_use_range.setChecked(not is_mic and audio.duration > 25.0)
        self.waveform.set_region_visible(self.chk_use_range.isChecked())
        self.statusBar().showMessage(
            f"Loaded '{audio.title}' ({audio.duration:.1f}s). Drag the shaded region or click Find Matching Melodies."
        )

    def _on_toggle_record(self) -> None:
        if not self._mic.is_recording:
            self._player.stop()
            try:
                self._mic.start(level_callback=self._set_mic_level)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Microphone Unavailable", str(exc))
                return
            self._mic_elapsed = 0.0
            self.btn_record.setText("⏹ Stop & Match (0.0s)")
            self.btn_record.setProperty("recording", "true")
            self.btn_record.style().unpolish(self.btn_record)
            self.btn_record.style().polish(self.btn_record)
            self.mic_bar.show()
            self._mic_timer.start()
            self.statusBar().showMessage("Recording from microphone... sing or hum 5–15 seconds of melody.")
        else:
            self._mic_timer.stop()
            self.mic_bar.hide()
            self.btn_record.setText("🎤 Sing / Hum")
            self.btn_record.setProperty("recording", "false")
            self.btn_record.style().unpolish(self.btn_record)
            self.btn_record.style().polish(self.btn_record)
            audio = self._mic.stop()
            if audio.duration < 1.5:
                self.statusBar().showMessage("Recording too short (< 1.5 s). Try humming a longer phrase.")
                return
            self._on_audio_loaded(audio, is_mic=True)
            self._on_run_search()

    def _set_mic_level(self, level: float) -> None:
        self._mic_level = level

    def _on_mic_tick(self) -> None:
        self._mic_elapsed += 0.08
        self.btn_record.setText(f"⏹ Stop & Match ({self._mic_elapsed:.1f}s)")
        self.mic_bar.setValue(round(self._mic_level * 100))
        if self._mic_elapsed >= self._mic.max_duration_sec:
            self._on_toggle_record()

    # ------------------------------------------------------------------
    # Region & Playback Sync
    # ------------------------------------------------------------------

    def _sync_spinboxes(self, s: float, e: float, *, max_dur: float | None = None) -> None:
        self._syncing_region = True
        try:
            if max_dur is not None:
                self.spin_start.setMaximum(max_dur)
                self.spin_end.setMaximum(max_dur)
            self.spin_start.setValue(s)
            self.spin_end.setValue(e)
        finally:
            self._syncing_region = False

    def _on_waveform_region_changed(self, s: float, e: float) -> None:
        if self._syncing_region:
            return
        self._sync_spinboxes(s, e)

    def _on_spin_changed(self) -> None:
        if self._syncing_region or self._current_audio is None:
            return
        s = self.spin_start.value()
        e = max(s + 0.5, self.spin_end.value())
        self.waveform.set_region(s, e, visible=self.chk_use_range.isChecked())

    def _on_use_range_toggled(self, checked: bool) -> None:
        self.spin_start.setEnabled(checked)
        self.spin_end.setEnabled(checked)
        self.waveform.set_region_visible(checked)

    def _stop_all_playback(self) -> None:
        self._ab_queue_next_match = False
        self._playing_lane = None
        self._player.stop(natural=False)
        self.visualizer.set_audio_state(None, None)

    def _on_play_query(self) -> None:
        if self._current_audio is None:
            return
        self._ab_queue_next_match = False
        if self.chk_use_range.isChecked():
            s, e = self.waveform.get_region()
        else:
            s, e = 0.0, self._current_audio.duration
        self._playing_lane = "query_region"
        if self._player.play_samples(
            self._current_audio.samples,
            self._current_audio.sample_rate,
            start_sec=s,
            end_sec=e,
        ):
            self.btn_stop_audio.setEnabled(True)
            self.statusBar().showMessage(
                f"Playing query {format_timestamp(s)}–{format_timestamp(e)}..."
            )
        else:
            self._playing_lane = None

    def _on_play_selected_match(self) -> None:
        self._on_play_pattern_lane("match", 0.0)

    def _load_cached_match_clip(self, match: MatchResult) -> AudioData | None:
        """Load and cache the matched song's segment so A <-> B switching is instantaneous."""
        cache_key = (
            match.source_path,
            round(match.match_start_sec, 2),
            round(match.match_end_sec, 2),
        )
        if self._cached_match_audio is not None and self._cached_match_audio[0] == cache_key:
            return self._cached_match_audio[1]

        src = Path(match.source_path)
        if not src.exists():
            QMessageBox.information(
                self,
                "Audio File Not Local",
                f"Cannot play '{match.title}': source file not found at {match.source_path}.",
            )
            return None

        clip_audio = load_audio(
            src,
            target_sr=self._config.extraction.audio_sample_rate,
            start_sec=match.match_start_sec,
            end_sec=match.match_end_sec,
        )
        self._cached_match_audio = (cache_key, clip_audio)
        return clip_audio

    def _on_play_pattern_lane(self, lane: str, start_fraction: float) -> None:
        """Play Query ('query') or Matched ('match') pattern, with live mid-phrase A <-> B switch."""
        match = self._selected_match()
        if match is None:
            return

        # `start_fraction < 0` means A/B toggle button: if opposite lane is currently playing,
        # seamlessly jump to the exact same proportional position inside the other song's pattern!
        if start_fraction < 0.0:
            if (
                self._player.is_playing
                and self._playing_lane in {"query", "match"}
                and self._playing_lane != lane
                and self._player.current_progress < 0.92
            ):
                frac = self._player.current_progress
            else:
                frac = 0.0
        else:
            frac = max(0.0, min(0.95, float(start_fraction)))

        # Any manual lane click cancels pending A->B auto-chain
        self._ab_queue_next_match = False

        if lane == "query":
            if self._current_audio is None:
                return
            self._playing_lane = "query"
            ok = self._player.play_samples(
                self._current_audio.samples,
                self._current_audio.sample_rate,
                start_sec=match.query_start_sec,
                end_sec=match.query_end_sec,
                emit_playhead=True,
                start_fraction=frac,
            )
            if ok:
                self.btn_stop_audio.setEnabled(True)
                self.visualizer.set_audio_state("query", frac)
                self.statusBar().showMessage(
                    f"▶ A (Query): '{self._current_audio.title}' "
                    f"{format_timestamp(match.query_start_sec)}–{format_timestamp(match.query_end_sec)}"
                )
            else:
                self._playing_lane = None
                self.visualizer.set_audio_state(None, None)
            return

        # lane == "match"
        clip_audio = self._load_cached_match_clip(match)
        if clip_audio is None:
            return
        self._playing_lane = "match"
        ok = self._player.play_samples(
            clip_audio.samples,
            clip_audio.sample_rate,
            start_sec=0.0,
            end_sec=clip_audio.duration,
            emit_playhead=False,
            start_fraction=frac,
        )
        if ok:
            self.btn_stop_audio.setEnabled(True)
            self.visualizer.set_audio_state("match", frac)
            self.statusBar().showMessage(
                f"▶ B (Match): '{match.title}' "
                f"{format_timestamp(match.match_start_sec)}–{format_timestamp(match.match_end_sec)}"
            )
        else:
            self._playing_lane = None
            self.visualizer.set_audio_state(None, None)

    def _on_play_ab_alternate(self) -> None:
        """Play Query's matched pattern (A) followed automatically by Matched Song's pattern (B)."""
        match = self._selected_match()
        if match is None or self._current_audio is None:
            return
        # Pre-warm matched audio cache before starting A so transition A -> B is crisp
        if self._load_cached_match_clip(match) is None:
            return
        self._on_play_pattern_lane("query", 0.0)
        if self._playing_lane == "query":
            self._ab_queue_next_match = True
            self.statusBar().showMessage(
                f"⇄ A → B Compare: Playing A ('{self._current_audio.title}'), "
                f"then B ('{match.title}')..."
            )

    def _on_clip_progress(self, frac: float) -> None:
        if self._playing_lane in {"query", "match"}:
            self.visualizer.set_audio_state(self._playing_lane, frac)

    def _on_playhead_moved(self, sec: float) -> None:
        self.waveform.set_playhead(sec)

    def _on_playback_finished(self, natural: bool) -> None:
        self.waveform.set_playhead(None)
        finished_lane = self._playing_lane
        self._playing_lane = None
        self.btn_stop_audio.setEnabled(False)
        self.visualizer.set_audio_state(None, None)

        if natural and self._ab_queue_next_match and finished_lane == "query":
            self._ab_queue_next_match = False
            QTimer.singleShot(350, self._play_queued_match_b)

    def _play_queued_match_b(self) -> None:
        if self._selected_match() is not None and not self._player.is_playing:
            self._on_play_pattern_lane("match", 0.0)

    # ------------------------------------------------------------------
    # Search & Results
    # ------------------------------------------------------------------

    def _on_run_search(self) -> None:
        if self._current_audio is None:
            return
        self._player.stop()

        start_sec: float | None = None
        end_sec: float | None = None
        if self.chk_use_range.isChecked():
            start_sec, end_sec = self.waveform.get_region()

        mode = self.combo_mode.currentData()
        if self._current_is_mic:
            mode = AlignmentMode.SUBSEQUENCE_DTW

        self.btn_search.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.statusBar().showMessage("Running melodic search...")

        self._search_worker = SearchWorker(
            index_dir=self._index_dir,
            audio=self._current_audio,
            start_sec=start_sec,
            end_sec=end_sec,
            alignment_mode=mode,
            exclude_covers=self.chk_exclude_covers.isChecked(),
            is_mic_query=self._current_is_mic,
            config=self._config,
        )
        self._search_worker.status_changed.connect(self.statusBar().showMessage)
        self._search_worker.finished_search.connect(self._on_search_finished)
        self._search_worker.failed.connect(self._on_worker_error)
        self._search_worker.start()

    def _on_search_finished(self, _seq: MelodySequence, matches: list[MatchResult]) -> None:
        self.btn_search.setEnabled(True)
        self.progress_bar.hide()
        self.populate_matches(matches)

    def populate_matches(self, matches: list[MatchResult]) -> None:
        """Render ranked matches in the table and auto-select the #1 match to launch animation."""
        self._matches = list(matches)
        self.table.setRowCount(len(self._matches))

        for row, m in enumerate(self._matches):
            key_txt = "0 st" if abs(m.key_offset_semitones) < 0.35 else f"{m.key_offset_semitones:+.1f} st"
            items = [
                QTableWidgetItem(f"#{row + 1}"),
                QTableWidgetItem(f"{m.similarity_score * 100:.1f}%"),
                QTableWidgetItem(m.title),
                QTableWidgetItem(
                    f"{format_timestamp(m.query_start_sec)}–{format_timestamp(m.query_end_sec)}"
                ),
                QTableWidgetItem(
                    f"{format_timestamp(m.match_start_sec)}–{format_timestamp(m.match_end_sec)}"
                ),
                QTableWidgetItem(key_txt),
                QTableWidgetItem(f"{m.tempo_ratio:.2f}x"),
            ]
            for col in (0, 1, 5, 6):
                items[col].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            for col, item in enumerate(items):
                self.table.setItem(row, col, item)

        if self._matches:
            self.table.selectRow(0)
            self.statusBar().showMessage(
                f"Found {len(self._matches)} matching songs. Top match: {self._matches[0].title} "
                f"({self._matches[0].similarity_score * 100:.1f}%)."
            )
        else:
            self.visualizer.show_match(
                self._current_audio.title if self._current_audio else "Query", None
            )
            self.btn_play_match.setEnabled(False)
            self.statusBar().showMessage("No matches found above threshold. Try another range or index more songs.")

    def _selected_match(self) -> MatchResult | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._matches):
            return self._matches[idx]
        return None

    def _on_match_selected(self) -> None:
        self._stop_all_playback()
        match = self._selected_match()
        self.btn_play_match.setEnabled(match is not None and bool(match.source_path))
        q_title = self._current_audio.title if self._current_audio else "Query Song"
        self.visualizer.show_match(q_title, match)

    # ------------------------------------------------------------------
    # Index Management & Batch Indexing
    # ------------------------------------------------------------------

    def _on_choose_index_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Choose or Create Index Directory", str(self._index_dir.parent)
        )
        if chosen:
            self._index_dir = Path(chosen).resolve()
            self.input_index_dir.setText(str(self._index_dir))
            self._refresh_index_stats()

    def _refresh_index_stats(self) -> None:
        try:
            with MelodySearchEngine(self._index_dir, config=self._config) as engine:
                n_tracks = engine.store.count_tracks()
                n_win = engine.store.count_windows()
                n_cwin = engine.store.count_chroma_windows()
                backend = engine.vector_index.backend_name
            self.lbl_index_stats.setText(
                f"{n_tracks} tracks · {n_win} contour / {n_cwin} chroma windows ({backend})"
            )
        except Exception as exc:  # noqa: BLE001
            self.lbl_index_stats.setText(f"Index error: {exc}")

    def _on_batch_index(self, kind: str) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            f"Select Folder of {kind.upper()} Files to Index",
            str(Path.cwd()),
        )
        if not folder:
            return
        self.btn_index_audio.setEnabled(False)
        self.btn_index_midi.setEnabled(False)
        self.btn_search.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.show()

        self._index_worker = BatchIndexWorker(
            index_dir=self._index_dir,
            source_dir=Path(folder),
            kind=kind,
            config=self._config,
        )
        self._index_worker.progress.connect(self._on_index_progress)
        self._index_worker.finished_indexing.connect(self._on_index_finished)
        self._index_worker.failed.connect(self._on_worker_error)
        self._index_worker.start()

    def _on_index_progress(self, current: int, total: int, filename: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(current)
        self.statusBar().showMessage(f"Indexing [{current}/{total}] {filename}...")

    def _on_index_finished(self, stats: IndexStats) -> None:
        self.btn_index_audio.setEnabled(True)
        self.btn_index_midi.setEnabled(True)
        self.btn_search.setEnabled(self._current_audio is not None)
        self.progress_bar.hide()
        self._refresh_index_stats()
        self.statusBar().showMessage(
            f"Indexing complete: {stats.indexed_tracks} added, {stats.skipped_tracks} skipped, "
            f"{stats.failed_files} failed."
        )

    def _on_worker_error(self, message: str) -> None:
        clean_msg = strip_ansi(message)
        self.btn_load.setEnabled(True)
        self.btn_index_audio.setEnabled(True)
        self.btn_index_midi.setEnabled(True)
        self.btn_search.setEnabled(self._current_audio is not None)
        self.progress_bar.hide()
        self.statusBar().showMessage(f"Error: {clean_msg.splitlines()[0] if clean_msg else 'Failed'}")
        QMessageBox.critical(self, "Operation Failed", clean_msg)

    def closeEvent(self, event: object) -> None:
        """Ensure background audio playback and mic streams stop cleanly on window close."""
        self._player.stop()
        if self._mic.is_recording:
            self._mic_timer.stop()
            self._mic.stop()
        super().closeEvent(event)  # type: ignore[arg-type]
