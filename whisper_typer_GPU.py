import os
import torch

# ==========================================
# 🛡️ 環境修復：解決 RTX 50 系列 DLL 載入問題
# ==========================================
# 必須在載入任何 ASR 模型前引導 Python 找到正確的 CUDA 工具箱
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.exists(torch_lib_path):
    os.add_dll_directory(torch_lib_path)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import numpy as np
import sounddevice as sd
import keyboard
import threading
import math
import time
from PyQt6.QtWidgets import QApplication, QWidget, QLabel
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen
from faster_whisper import WhisperModel

# ==========================================
# ⚙️ 核心調教參數
# ==========================================
class TyperConfig:
    # --- 模型設定 ---
    MODEL_NAME = "large-v3-turbo"   # 可換成 "medium", "small", "base" 等
    BEAM_SIZE = 1                    # 1=最速, 5=最準
    VAD_FILTER = True                # 開啟可減少靜音時的幻覺字
    VAD_THRESHOLD = 0.5              # VAD 靈敏度 (0.1~1.0)，越小越靈敏
    
    # --- 語音設定 ---
    SAMPLE_RATE = 16000
    HOTKEY = "ctrl+alt"              # 按住錄音，放開辨識
    LANGUAGE = "zh"                  # 辨識語言，zh=中文，en=英文，None=自動偵測
    PROMPT = "這是一個繁體中文及英文語音助手，請自動處理標點符號。"
    
    # --- 視覺尺寸 ---
    IDLE_WIDTH = 70    
    IDLE_HEIGHT = 6    
    ACTIVE_WIDTH = 180  
    ACTIVE_HEIGHT = 35  
    OFFSET_Y = 4        
    
    # --- 動力學參數 ---
    LERP_SPEED_W = 0.18
    LERP_SPEED_H = 0.18
    LERP_SPEED_Y = 0.22
    LERP_SPEED_OP = 0.12
    DEBOUNCE_SEC = 0.15
    
    # --- 配色 ---
    COLOR_BG = QColor(10, 10, 10, 245)
    COLOR_WAVE = QColor(0, 255, 220)
    COLOR_BORDER = QColor(255, 255, 255, 60)


class WhisperFinalBar(QWidget):
    finished = pyqtSignal(str)

    def __init__(self, model):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        self.model = model
        self.finished.connect(self._on_transcribe_done)

        self.recording = False
        self.processing = False
        self.release_buffer_start = 0 
        
        self.cur_w = float(TyperConfig.IDLE_WIDTH)
        self.cur_h = float(TyperConfig.IDLE_HEIGHT)
        self.cur_y_up = 0.0      
        self.wave_op = 0.0     
        self.wave_phase = 0.0
        self.rms = 0.0         

        screen = QApplication.primaryScreen().availableGeometry()
        self.screen_cx = screen.width() // 2
        self.screen_bottom = screen.height()
        
        self.label = QLabel("", self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("color: rgba(255,255,255,200); font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;")

        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    def _tick(self):
        active = self.recording or self.processing
        tw = TyperConfig.ACTIVE_WIDTH if active else TyperConfig.IDLE_WIDTH
        th = TyperConfig.ACTIVE_HEIGHT if active else TyperConfig.IDLE_HEIGHT
        ty = 45.0 if active else 0.0
        top = 1.0 if self.recording else 0.0

        self.cur_w += (tw - self.cur_w) * TyperConfig.LERP_SPEED_W
        self.cur_h += (th - self.cur_h) * TyperConfig.LERP_SPEED_H
        self.cur_y_up += (ty - self.cur_y_up) * TyperConfig.LERP_SPEED_Y
        self.wave_op += (top - self.wave_op) * TyperConfig.LERP_SPEED_OP
        
        self._apply_geo()
        self._check_hotkey()
        self.update()

    def _apply_geo(self):
        w, h = int(self.cur_w), int(self.cur_h)
        x = self.screen_cx - w // 2
        y = self.screen_bottom - h - TyperConfig.OFFSET_Y - int(self.cur_y_up)
        self.setGeometry(x, y, w, h)
        self.label.setGeometry(0, 0, w, h)

    def _check_hotkey(self):
        if self.processing: return
        is_pressed = keyboard.is_pressed(TyperConfig.HOTKEY)
        now = time.time()

        if is_pressed:
            self.release_buffer_start = 0
            if not self.recording: self._start()
        else:
            if self.recording:
                if self.release_buffer_start == 0: self.release_buffer_start = now
                if now - self.release_buffer_start > TyperConfig.DEBOUNCE_SEC: self._stop()

    def _start(self):
        self.recording = True
        self.audio_data = []
        self.label.setText("")
        try:
            self.stream = sd.InputStream(samplerate=TyperConfig.SAMPLE_RATE, channels=1, callback=self._audio_cb)
            self.stream.start()
        except: self.recording = False

    def _audio_cb(self, indata, frames, time, status):
        if self.recording:
            self.audio_data.append(indata.copy())
            self.rms = np.sqrt(np.mean(indata**2)) * 4.0

    def _stop(self):
        self.recording = False
        self.processing = True
        self.release_buffer_start = 0
        try:
            self.stream.stop()
            self.stream.close()
            self.label.setText("TRANScribing")
            threading.Thread(target=self._proc, daemon=True).start()
        except: self.processing = False

    def _proc(self):
        try:
            if not self.audio_data:
                self.finished.emit("")
                return
            audio_np = np.concatenate(self.audio_data, axis=0).flatten()
            
            segments, _ = self.model.transcribe(
                audio_np, 
                beam_size=TyperConfig.BEAM_SIZE,
                vad_filter=TyperConfig.VAD_FILTER,
                vad_parameters=dict(threshold=TyperConfig.VAD_THRESHOLD),
                language=TyperConfig.LANGUAGE,
                initial_prompt=TyperConfig.PROMPT
            )
            
            text = "".join([s.text for s in segments]).strip()
            self.finished.emit(text)
        except: self.finished.emit("")

    def _on_transcribe_done(self, text):
        if text: keyboard.write(text)
        self.processing = False
        self.label.setText("")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        r = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(TyperConfig.COLOR_BG)
        
        bc = TyperConfig.COLOR_WAVE if self.recording else TyperConfig.COLOR_BORDER
        if self.processing: bc = QColor(255, 180, 0)
        
        painter.setPen(QPen(bc, 1.2))
        painter.drawRoundedRect(r, self.height()//2, self.height()//2)

        if self.recording and self.wave_op > 0.1:
            self._draw_fluid_waves(painter)

    def _draw_fluid_waves(self, painter):
        self.wave_phase += 0.35
        mid_y = self.height() / 2
        w_limit = self.width() - 50
        start_x = 25
        
        for i in range(2): 
            c = QColor(TyperConfig.COLOR_WAVE)
            c.setAlpha(int(200 / (i + 1) * self.wave_op))
            painter.setPen(QPen(c, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            
            amp = (self.rms * 100 + 1.5) * (1.0 - i * 0.4)
            amp = min(amp, self.height() * 0.4) 
            
            for x in range(0, w_limit, 4):
                rel_x = x / w_limit
                env = math.sin(rel_x * math.pi)
                y_off = math.sin(rel_x * 8 + self.wave_phase + i*1.5) * amp * env
                painter.drawLine(int(start_x + x), int(mid_y - y_off), int(start_x + x), int(mid_y + y_off))


if __name__ == "__main__":
    print("🚀 Whisper-Flow GPU 版啟動中...")
    print(f"   模型: {TyperConfig.MODEL_NAME} | 快捷鍵: {TyperConfig.HOTKEY}")
    try:
        shared_model = WhisperModel(TyperConfig.MODEL_NAME, device="cuda", compute_type="float16")
        print("✅ 模型載入成功")
    except Exception as e:
        print(f"❌ 啟動錯誤: {e}")
        print("請確認已安裝 CUDA 及 faster-whisper，並且有 NVIDIA GPU")
        sys.exit(1)

    app = QApplication(sys.argv)
    ui = WhisperFinalBar(shared_model)
    ui.show()
    sys.exit(app.exec())
