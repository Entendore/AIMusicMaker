import sys
import os
import logging
from datetime import datetime
from typing import Optional, Dict, List

from PyQt6.QtCore import QThread, Qt, pyqtSignal, QUrl
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QComboBox, QProgressBar,
    QGroupBox, QFormLayout, QDoubleSpinBox, QMessageBox, QSpinBox,
    QSlider, QListWidget, QAbstractItemView, QListWidgetItem
)

from core import AppConfig
from plugins import PluginManager

logger = logging.getLogger(__name__)

DARK_STYLE = """
QWidget { background-color: #1e1e1e; color: #ddd; font-size: 12px; }
QPushButton { background-color: #3c3c3c; border: 1px solid #555; padding: 5px 10px; border-radius: 3px; }
QPushButton:hover { background-color: #505050; }
QPushButton:disabled { background-color: #2a2a2a; color: #666; }
QComboBox, QTextEdit, QSpinBox, QDoubleSpinBox { background-color: #2d2d2d; border: 1px solid #444; border-radius: 3px; padding: 3px; }
QGroupBox { border: 1px solid #444; border-radius: 5px; margin-top: 10px; font-weight: bold; }
QProgressBar { border: 1px solid #444; border-radius: 3px; text-align: center; }
QProgressBar::chunk { background-color: #0f9d58; }
QSlider::groove:horizontal { border: 1px solid #444; height: 8px; background: #2d2d2d; border-radius: 4px; }
QSlider::handle:horizontal { background: #0f9d58; width: 14px; margin: -3px 0; border-radius: 7px; }
"""

class Worker(QThread):
    progress = pyqtSignal(str, int, int, str)
    finished = pyqtSignal(bool, list, str)

    def __init__(self, backend, settings, tags, path, lyrics):
        super().__init__()
        self.backend = backend
        self.settings = settings
        self.tags = tags
        self.path = path
        self.lyrics = lyrics

    def run(self):
        try:
            self.backend.set_progress_callback(lambda s,c,t,m: self.progress.emit(s,c,t,m))
            self.backend.update_settings(self.settings)
            dur = self.settings.get('duration', 30.0)
            success, errors = self.backend.generate_batch(
                [self.tags], [self.path], [dur], [self.lyrics]
            )
            self.finished.emit(success, errors, self.path)
        except Exception as e:
            self.finished.emit(False, [str(e)], "")

    def stop(self):
        self.backend.request_stop()

class MusicGenApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = AppConfig()
        self.manager = PluginManager()
        self.current_backend = None
        self.worker = None
        
        # Media Player
        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        
        self.setWindowTitle("AI Music Studio Pro")
        self.setMinimumSize(800, 850)
        self.setStyleSheet(DARK_STYLE)
        self.init_ui()
        self.load_plugins()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Backend Selection
        grp_backend = QGroupBox("Backend Engine")
        lay_backend = QHBoxLayout(grp_backend)
        self.combo_backends = QComboBox()
        btn_init = QPushButton("Load Engine")
        btn_init.clicked.connect(self.initialize_backend)
        lay_backend.addWidget(self.combo_backends)
        lay_backend.addWidget(btn_init)
        layout.addWidget(grp_backend)

        # Middle Split
        middle_layout = QHBoxLayout()
        left_panel = QVBoxLayout()
        
        # Inputs
        grp_input = QGroupBox("Composition")
        lay_input = QVBoxLayout(grp_input)
        lay_input.addWidget(QLabel("Style Tags:"))
        self.txt_tags = QTextEdit("cinematic, electronic")
        self.txt_tags.setMaximumHeight(50)
        lay_input.addWidget(self.txt_tags)
        lay_input.addWidget(QLabel("Lyrics:"))
        self.txt_lyrics = QTextEdit()
        self.txt_lyrics.setMaximumHeight(100)
        lay_input.addWidget(self.txt_lyrics)
        left_panel.addWidget(grp_input)

        # Dynamic Settings
        self.grp_settings = QGroupBox("Settings")
        self.lay_settings = QFormLayout(self.grp_settings)
        left_panel.addWidget(self.grp_settings)
        middle_layout.addLayout(left_panel, 60)

        # History
        grp_history = QGroupBox("History")
        lay_history = QVBoxLayout(grp_history)
        self.list_history = QListWidget()
        self.list_history.itemDoubleClicked.connect(self.play_history_item)
        lay_history.addWidget(self.list_history)
        btn_open = QPushButton("Open Folder")
        btn_open.clicked.connect(lambda: os.startfile(self.config.output_dir))
        lay_history.addWidget(btn_open)
        middle_layout.addWidget(grp_history, 40)
        layout.addLayout(middle_layout)

        # Audio Player
        grp_player = QGroupBox("Player")
        lay_player = QHBoxLayout(grp_player)
        self.btn_play = QPushButton("Play")
        self.btn_play.setFixedWidth(80)
        self.btn_play.clicked.connect(self.toggle_playback)
        lay_player.addWidget(self.btn_play)
        self.slider_pos = QSlider(Qt.Orientation.Horizontal)
        lay_player.addWidget(self.slider_pos)
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFixedWidth(100)
        lay_player.addWidget(self.lbl_time)
        layout.addWidget(grp_player)

        self.player.positionChanged.connect(self.update_position)
        self.player.durationChanged.connect(self.update_duration)
        self.slider_pos.sliderMoved.connect(self.set_position)

        # Actions
        lay_actions = QHBoxLayout()
        self.btn_gen = QPushButton("Generate")
        self.btn_gen.clicked.connect(self.start_generation)
        self.btn_gen.setEnabled(False)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop_generation)
        self.btn_stop.setEnabled(False)
        lay_actions.addWidget(self.btn_gen)
        lay_actions.addWidget(self.btn_stop)
        layout.addLayout(lay_actions)

        self.progress = QProgressBar()
        self.status_lbl = QLabel("Ready")
        layout.addWidget(self.progress)
        layout.addWidget(self.status_lbl)

    def load_plugins(self):
        self.combo_backends.clear()
        for name in self.manager.list_backends():
            self.combo_backends.addItem(name)

    def initialize_backend(self):
        name = self.combo_backends.currentText()
        self.status_lbl.setText(f"Loading {name}...")
        try:
            cls = self.manager.get_backend(name)
            self.current_backend = cls(self.config.to_dict())
            self.build_settings_ui()
            self.current_backend.initialize()
            self.btn_gen.setEnabled(True)
            self.status_lbl.setText(f"{name} Ready.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.status_lbl.setText("Error loading backend.")

    def build_settings_ui(self):
        # Clear old
        while self.lay_settings.count():
            item = self.lay_settings.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        
        if not self.current_backend: return
        schema = self.current_backend.get_settings_schema()
        for s in schema:
            if s['type'] == 'float':
                w = QDoubleSpinBox()
                w.setRange(s.get('min',0), s.get('max',999))
                w.setValue(s.get('default',0))
                w.setSingleStep(s.get('step',1))
            elif s['type'] == 'int':
                w = QSpinBox()
                w.setRange(s.get('min',0), s.get('max',999))
                w.setValue(s.get('default',0))
            else: continue
            w.setObjectName(s['key'])
            self.lay_settings.addRow(s['label'], w)

    def start_generation(self):
        if not self.current_backend: return
        self.btn_gen.setEnabled(False)
        self.btn_stop.setEnabled(True)
        
        settings = {}
        for i in range(self.lay_settings.count()):
            item = self.lay_settings.itemAt(i)
            if item and item.widget():
                w = item.widget()
                if isinstance(w, (QSpinBox, QDoubleSpinBox)):
                    settings[w.objectName()] = w.value()

        tags = self.txt_tags.toPlainText()
        lyrics = self.txt_lyrics.toPlainText()
        ts = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(self.config.output_dir, f"gen_{ts}.wav")
        
        self.worker = Worker(self.current_backend, settings, tags, output_path, lyrics)
        self.worker.progress.connect(lambda s,c,t,m: self.status_lbl.setText(m))
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def on_finished(self, success, errors, path):
        self.btn_gen.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if success:
            self.status_lbl.setText("Done!")
            item = QListWidgetItem(os.path.basename(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.list_history.addItem(item)
            self.play_file(path)
        else:
            QMessageBox.warning(self, "Failed", "\n".join(errors))

    def toggle_playback(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.btn_play.setText("Play")
        else:
            self.player.play()
            self.btn_play.setText("Pause")

    def play_file(self, path):
        if os.path.exists(path):
            self.player.setSource(QUrl.fromLocalFile(path))
            self.player.play()
            self.btn_play.setText("Pause")

    def play_history_item(self, item):
        self.play_file(item.data(Qt.ItemDataRole.UserRole))

    def update_position(self, pos):
        self.slider_pos.setValue(pos)
        self.lbl_time.setText(f"{self.format_time(pos)} / {self.format_time(self.player.duration())}")

    def update_duration(self, dur):
        self.slider_pos.setRange(0, dur)
        
    def set_position(self, pos):
        self.player.setPosition(pos)
        
    def format_time(self, ms):
        s = max(0, ms // 1000)
        return f"{s//60:02d}:{s%60:02d}"

    def stop_generation(self):
        if self.worker: self.worker.stop()
