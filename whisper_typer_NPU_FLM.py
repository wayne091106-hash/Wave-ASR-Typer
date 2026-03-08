import sys
import os
import threading
import subprocess
import time
import math
import numpy as np
import sounddevice as sd
import keyboard
import requests
import scipy.io.wavfile as wav
from openai import OpenAI
from PyQt6.QtWidgets import QApplication, QWidget, QLabel
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen

# ==========================================
# ⚙️ 核心配置 (AMD NPU via FastFlowLM)
# ==========================================
class TyperConfig:
    # --- FastFlowLM 設定 ---
    # 需先安裝 FastFlowLM：https://github.com/FastFlowLM/FastFlowLM
    # 安裝後執行 `flm pull whisper-v3` 下載模型
    MODEL_NAME = "whisper-v3"
    API_BASE_URL = "http://127.0.0.1:52625/v1"
    API_KEY = "flm"                          # FastFlowLM 本地服務不需真實 API Key
    SERVE_COMMAND = "flm serve --asr 1"      # 啟動 FLM ASR 服務的指令
    
    # --- 前端 VAD 設定 ---
    # 音量低於此值時直接略過，不送 NPU（避免靜音也呼叫 NPU）
    VAD_AMPLITUDE_THRESHOLD = 0.01
    
    # --- 語音與快捷鍵 ---
    SAMPLE_RATE = 16000
    HOTKEY = "ctrl+alt"                      # 按住錄音，放開辨識
    
    # --- 視覺尺寸 ---
    IDLE_WIDTH = 70    
    IDLE_HEIGHT = 6    
    ACTIVE_WIDTH = 180  
    ACTIVE_HEIGHT = 35  
    OFFSET_Y = 4        
    LERP_SPEED_W = 0.18
    LERP_SPEED_H = 0.18
    LERP_SPEED_Y = 0.22
    LERP_SPEED_OP = 0.12
    DEBOUNCE_SEC = 0.15
    
    # --- 配色 ---
    COLOR_BG = QColor(10, 10, 10, 245)
    COLOR_WAVE = QColor(0, 255, 220)
    COLOR_NPU = QColor(255, 180, 0)
    COLOR_BORDER = QColor(255, 255, 255, 60)


class WhisperNPULight(QWidget):
    finished = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        self.client = OpenAI(base_url=TyperConfig.API_BASE_URL, api_key=TyperConfig.API_KEY)
        self.finished.connect(self._on_transcribe_done)

        self.recording = False
        self.processing = False
        self.service_ready = False
        self.release_buffer_start = 0
        self.audio_data = []
        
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
        self.label.setStyleSheet("color: white; font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;")

        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

        # 背景啟動 NPU 服務
        threading.Thread(target=self._boot_npu, daemon=True).start()

    def _boot_npu(self):
        print("⏳ 正在啟動 FastFlowLM NPU 服務...")
        subprocess.Popen(TyperConfig.SERVE_COMMAND, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            try:
                requests.get(f"{TyperConfig.API_BASE_URL}/models", timeout=1)
                self.service_ready = True
                print("✅ NPU 服務就緒")
                return
            except:
                time.sleep(1)
        print("❌ NPU 服務啟動超時，請手動執行：flm serve --asr 1")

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
        if self.processing or not self.service_ready: return
        is_pressed = keyboard.is_pressed(TyperConfig.HOTKEY)
        now = time.time()

        if is_pressed:
            self.release_buffer_start = 0
            if not self.recording: self._start_recording()
        else:
            if self.recording:
                if self.release_buffer_start == 0: self.release_buffer_start = now
                if now - self.release_buffer_start > TyperConfig.DEBOUNCE_SEC: self._stop_and_process()

    def _start_recording(self):
        self.recording = True
        self.audio_data = []
        try:
            self.stream = sd.InputStream(samplerate=TyperConfig.SAMPLE_RATE, channels=1, callback=self._audio_cb)
            self.stream.start()
        except: self.recording = False

    def _audio_cb(self, indata, frames, time, status):
        if self.recording:
            self.audio_data.append(indata.copy())
            self.rms = np.sqrt(np.mean(indata**2)) * 4.0

    def _stop_and_process(self):
        self.recording = False
        self.processing = True
        self.release_buffer_start = 0
        try:
            self.stream.stop()
            self.stream.close()
            threading.Thread(target=self._npu_inference, daemon=True).start()
        except: self.processing = False

    def _npu_inference(self):
        if not self.audio_data:
            self.finished.emit("")
            return
        
        audio_np = np.concatenate(self.audio_data, axis=0).flatten()
        max_amplitude = np.max(np.abs(audio_np))
        
        if max_amplitude < TyperConfig.VAD_AMPLITUDE_THRESHOLD:
            print(f"🔇 偵測為靜音 (Amp: {max_amplitude:.5f}), 跳過 NPU")
            self.finished.emit("")
            return

        self.label.setText("THINKING")
        temp_path = os.path.join(os.getenv("TEMP", "/tmp"), f"npu_asr_{int(time.time())}.wav")
        try:
            wav.write(temp_path, TyperConfig.SAMPLE_RATE, audio_np)
            with open(temp_path, "rb") as f:
                response = self.client.audio.transcriptions.create(
                    model=TyperConfig.MODEL_NAME, file=f
                )
            self.finished.emit(response.text.strip())
        except Exception as e:
            print(f"NPU 辨識錯誤: {e}")
            self.finished.emit("")
        finally:
            if os.path.exists(temp_path): os.remove(temp_path)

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
        if self.processing and self.label.text() == "THINKING": bc = TyperConfig.COLOR_NPU
        
        painter.setPen(QPen(bc, 1.2))
        painter.drawRoundedRect(r, self.height()//2, self.height()//2)

        if self.recording and self.wave_op > 0.1:
            self._draw_waves(painter)

    def _draw_waves(self, painter):
        self.wave_phase += 0.35
        mid_y, w_limit, start_x = self.height()/2, self.width()-50, 25
        for i in range(2): 
            c = QColor(TyperConfig.COLOR_WAVE)
            c.setAlpha(int(200/(i+1)*self.wave_op))
            painter.setPen(QPen(c, 2.2))
            amp = min((self.rms*100+1.5)*(1.0-i*0.4), self.height()*0.4)
            for x in range(0, w_limit, 4):
                rel_x = x/w_limit
                y_off = math.sin(rel_x*8 + self.wave_phase + i*1.5) * amp * math.sin(rel_x*math.pi)
                painter.drawLine(int(start_x+x), int(mid_y-y_off), int(start_x+x), int(mid_y+y_off))


if __name__ == "__main__":
    print("🚀 Whisper-Flow NPU 版 (AMD FastFlowLM) 啟動中...")
    print(f"   快捷鍵: {TyperConfig.HOTKEY} | NPU 服務: {TyperConfig.API_BASE_URL}")
    app = QApplication(sys.argv)
    ui = WhisperNPULight()
    ui.show()
    sys.exit(app.exec())
