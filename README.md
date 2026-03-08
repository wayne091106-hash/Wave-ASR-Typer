# Wave ASR Typer (Speech-to-Text Typer)

按住快捷鍵說話，放開自動輸入文字。浮動在螢幕底部的極簡語音輸入工具，支援三種後端。

## 版本選擇

| 檔案 | 模型 | 後端 | 適合對象 |
|------|------|------|----------|
| `whisper_typer_GPU.py` | Whisper (faster-whisper) | NVIDIA GPU | 有 NVIDIA 顯卡的用戶 |
| `whisper_typer_NPU_FLM.py` | Whisper (FastFlowLM) | AMD NPU | 有 AMD Ryzen AI 300系列的筆電的用戶 |
| `qwen3asr_typer.py` | Qwen3-ASR | NVIDIA GPU | 想試 Qwen 獨立 ASR 模型的用戶 |

---

## 安裝步驟

### 🟢 GPU 版（NVIDIA）

**需求：** NVIDIA GPU + CUDA 12.x

```bash
pip install -r requirements_GPU.txt
python whisper_typer_GPU.py
```

> **RTX 40/50 系列遇到 DLL 錯誤？** 程式已內建修復，直接執行即可。

---

### 🔴 NPU 版（AMD FastFlowLM）

**需求：** AMD Ryzen AI 300系列 CPU

**步驟一：安裝 FastFlowLM**

前往 [FastFlowLM GitHub](https://github.com/FastFlowLM/FastFlowLM) 下載 `flm-setup.exe` 並安裝。

> Powered by [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM)

**步驟二：下載 Whisper 模型**

```powershell
flm pull whisper-v3
```

**步驟三：安裝 Python 套件並啟動**

```bash
pip install -r requirements_NPU_FLM.txt
python whisper_typer_NPU_FLM.py
```

> 程式啟動時會自動呼叫 `flm serve --asr 1`，不需要手動開服務。

**確認 NPU 驅動版本（需 >= 32.0.203.304）：**
工作管理員 → 效能 → NPU

---

### 🟡 Qwen3-ASR 版（NVIDIA GPU）

**需求：** NVIDIA GPU + CUDA 12.x + 至少 2GB VRAM

Qwen3-ASR 是 Qwen 團隊獨立開發的語音辨識模型，與 Whisper 架構不同，透過 `qwen_asr` 套件驅動。

```bash
pip install -r requirements_Qwen3ASR.txt
python qwen3asr_typer.py
```

模型會從 HuggingFace 自動下載（首次啟動需要網路）。

---

## 使用方式

1. 執行對應版本的 `.py` 檔
2. 螢幕底部中央會出現一條細長的深色浮動條
3. **按住 `Ctrl+Alt`** 開始錄音（浮動條會展開並顯示音波）
4. **放開** 即開始辨識，文字會自動輸入到目前焦點的視窗

---

## 調整設定

開啟 `.py` 檔，找到 `TyperConfig` 區塊修改：

```python
HOTKEY = "ctrl+alt"   # 改成你喜歡的快捷鍵

# Whisper GPU 版專屬
MODEL_NAME = "large-v3-turbo"  # 可換成 medium、small 等模型加快速度
LANGUAGE = "zh"                # zh / en / None（自動偵測）

# Qwen3-ASR 版專屬
MODEL_ID = "Qwen/Qwen3-ASR-0.6B"  # 可換成 Qwen3-ASR-1.7B 提升準確率
LANGUAGE = "Chinese"               # "Chinese" 或 "English"等支援多語言支持，甚至支援閩南語(台語)辨識
```

---

## 常見問題

**Q：按快捷鍵沒反應？**
Windows 可嘗試以**系統管理員身分**執行 Python，`keyboard` 套件才能攔截全域熱鍵。

**Q：GPU 版載入失敗？**
確認已安裝 CUDA Toolkit 且版本與 torch 相符，執行 `python -c "import torch; print(torch.cuda.is_available())"` 應顯示 `True`。

**Q：NPU 版服務沒啟動？**
可手動在 PowerShell 執行 `flm serve --asr 1`，確認服務正常後再啟動程式。

---

## 系統需求

- Windows 10/11（`keyboard` 套件目前僅支援 Windows/Linux）
- Python 3.10+
- 麥克風

---

## 致謝

- [OpenAI Whisper](https://github.com/openai/whisper) — 語音辨識基礎模型
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — GPU 版使用的高效推理框架
- [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) — AMD NPU 版的本地推理服務
- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) — Qwen 團隊開發的獨立語音辨識模型

---

## License

MIT License — 自由使用、修改、散佈，保留原作者聲明即可。
