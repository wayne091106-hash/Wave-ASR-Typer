import sys
import torch
import numpy as np
import sounddevice as sd
import keyboard
import threading
import math
import time
from PyQt6.QtWidgets import QApplication, QWidget, QLabel
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen

from qwen_asr import Qwen3ASRModel

# ==========================================
# ⚙️ 核心調教參數 (Qwen3-ASR)
# ==========================================
class TyperConfig:
    # --- Qwen3 模型設定 ---
    # 可換成 "Qwen/Qwen3-ASR-2B" 獲得更高準確率（需更多 VRAM）
    MODEL_ID = "Qwen/Qwen3-ASR-0.6B"
    
    # --- 語音設定 ---
    SAMPLE_RATE = 16000
    HOTKEY = "ctrl+alt"              # 按住錄音，放開辨識
    LANGUAGE = "Chinese"             # 辨識語言："Chinese" 或 "English"
    CONTEXT_PROMPT = "這是一個繁體中文及英文語音助手，請自動處理標點符號。"
    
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


class QwenASRBar(QWidget):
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
            self.label.setText("QWEN THINKING")
            threading.Thread(target=self._proc, daemon=True).start()
        except: self.processing = False

    def _proc(self):
        try:
            if not self.audio_data:
                self.finished.emit("")
                return
            
            audio_np = np.concatenate(self.audio_data, axis=0).flatten().astype(np.float32)

            # 簡易 VAD：裁切掉首尾靜音
            threshold = np.max(np.abs(audio_np)) * 0.05
            active_idx = np.where(np.abs(audio_np) > threshold)[0]
            
            if len(active_idx) > 0:
                start, end = active_idx[0], active_idx[-1]
                start = max(0, start - 1600)
                end = min(len(audio_np), end + 1600)
                audio_np = audio_np[start:end]

            results = self.model.transcribe(
                audio=(audio_np, TyperConfig.SAMPLE_RATE), 
                language=TyperConfig.LANGUAGE,
                context=TyperConfig.CONTEXT_PROMPT
            )
            
            text = "".join([r.text for r in results]).strip()
            self.finished.emit(text)
            
        except Exception as e:
            print(f"辨識出錯: {e}")
            self.finished.emit("")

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
    print("🚀 Whisper-Flow Qwen3-ASR 版啟動中...")
    print(f"   模型: {TyperConfig.MODEL_ID} | 快捷鍵: {TyperConfig.HOTKEY}")
    try:
        shared_model = Qwen3ASRModel.from_pretrained(
            TyperConfig.MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0"
        )
        print("✅ 模型載入成功")
    except Exception as e:
        print(f"❌ 模型載入錯誤: {e}")
        print("請確認已安裝 qwen_asr 套件及 CUDA 環境")
        sys.exit(1)

    app = QApplication(sys.argv)
    ui = QwenASRBar(shared_model)
    ui.show()
    sys.exit(app.exec())
