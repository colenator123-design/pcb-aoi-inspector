# PCB AOI Inspector

一套以 C++17 與 OpenCV 實作的 PCB 自動光學檢測（Automated Optical Inspection）MVP。系統使用無瑕疵 PCB 作為 golden reference，將待測影像對位後定位瑕疵，再以 HOG + SVM 判斷六種瑕疵類型，最後輸出 PASS / FAIL、標記影像及 JSON 報告。

**文件導覽：** [完整實驗報告](docs/EXPERIMENT_REPORT.md) · [原始定位結果](docs/evaluation_full.json) · [原始分類結果](docs/classification_holdout.json) · [面試講解筆記](docs/INTERVIEW_NOTES.md)

| 定位 Precision | 定位 Recall | 定位 F1 | 分類 Accuracy | 平均定位時間 |
| ---: | ---: | ---: | ---: | ---: |
| **89.83%** | **97.80%** | **93.64%** | **71.29%** | **14.54 ms/image** |

> 分類成績來自依 PCB board ID 分組的 606-object holdout test；完整評估條件、混淆矩陣與限制請見[實驗報告](docs/EXPERIMENT_REPORT.md)。

這個專案使用 Kaggle [PCB Defects](https://www.kaggle.com/datasets/akhatova/pcb-defects) 的 693 張原始瑕疵影像、10 張基準板與 2,953 個 Pascal VOC 標註物件，涵蓋六種 PCB 瑕疵：

- Missing hole（缺孔）
- Mouse bite（板邊缺口）
- Open circuit（斷路）
- Short（短路）
- Spur（毛刺）
- Spurious copper（多餘銅箔）

![PCB AOI detection result](docs/sample_result.jpg)

## 為什麼做這個專案

一般影像分類只能回答「這張圖有沒有問題」，但 AOI 軟體還需要回答：

1. 瑕疵出現在哪裡？
2. 如何處理拍攝位置的微小偏移？
3. 如何控制漏檢（false negative）與誤報（false positive）？
4. 單張處理時間能否符合產線需求？
5. 結果能否被其他系統讀取、批次評估及留下紀錄？

因此本專案不是單一 Notebook，而是包含 C++ 演算法核心、CLI、Web UI、資料整理、量化評估和自動測試的完整小型系統。

## 檢測流程

```mermaid
flowchart LR
    A[Golden reference] --> C[ECC image alignment]
    B[Inspected PCB] --> C
    C --> D[Gaussian denoise]
    D --> E[RGB max-channel difference]
    E --> F[Thresholding]
    F --> G[Morphological closing]
    G --> H[Contour extraction]
    H --> I[Nearby region merging]
    I --> J[HOG feature extraction]
    J --> K[Six-class SVM]
    K --> L[PASS / FAIL + boxes + types]
    L --> M[Annotated image]
    L --> N[JSON report]
```

### 主要設計

- **Golden-template comparison**：同板型的基準板與待測板逐像素比較。
- **ECC 對位**：先將影像縮小估計旋轉與平移，再把轉換套回原始解析度。
- **快速路徑**：縮圖平均差異很低時，判定影像已對齊並跳過昂貴的 ECC 迭代。
- **RGB 最大通道差異**：保留只在特定色彩通道明顯的細小線路缺陷，效果優於單純灰階差。
- **形態學 closing**：連接同一瑕疵內被切斷的小區域，同時保留細線。
- **區域合併**：將重疊的 padded bounding boxes 合併，避免一個實際瑕疵被重複計數。
- **兩階段辨識**：classical vision 負責找出候選位置，HOG + linear SVM 負責判斷六種瑕疵，不必對整張高解析度影像執行大型模型。
- **結構化輸出**：JSON 包含狀態、瑕疵數、座標、面積、差異強度與核心處理時間。

## 完整資料集評估

使用所有 693 張影像與 2,953 個 ground-truth boxes 評估；prediction 與標註的 IoU 大於等於 `0.25` 時計為 true positive。

| 指標 | 結果 |
| --- | ---: |
| Precision | **89.83%** |
| Recall | **97.80%** |
| F1 score | **93.64%** |
| True positives | 2,888 |
| False positives | 327 |
| False negatives | 65 |
| 平均核心處理時間 | **14.54 ms / image** |

> 處理時間由 C++ 核心內部量測，不包含 JPEG 讀寫與 Python subprocess 啟動時間。測試機器為 Apple Silicon Mac；不同硬體會有不同結果。

各類結果可在 [docs/evaluation_full.json](docs/evaluation_full.json) 查看，或用評估腳本重新產生。Short 是目前主要漏檢來源；Mouse bite 則是主要誤報來源，這些都列入後續改善方向，而非隱藏失敗案例。

### 瑕疵種類分類

分類資料依 `board_id` 分組，而不是隨機切圖片：board 11、12 的 606 個物件只作測試，其餘 2,347 個物件作訓練，避免同一 PCB 的相似紋理洩漏到兩邊。

| 指標 | 結果 |
| --- | ---: |
| Holdout accuracy | **71.29%** |
| Missing hole F1 | **91.54%** |
| Open circuit F1 | **70.18%** |
| Short F1 | **72.46%** |
| Spurious copper F1 | **71.96%** |

完整 per-class precision、recall、F1 與 confusion matrix 位於 [docs/classification_holdout.json](docs/classification_holdout.json)。正式推論模型再使用全部 2,953 個物件重訓；holdout 成績仍來自未參與該次訓練的模型。

## 專案結構

```text
pcb_aoi_inspector/
├── include/aoi/               # 檢測器與分類器 C++ API
├── src/
│   ├── classifier.cpp         # HOG 特徵與 SVM 推論
│   ├── inspector.cpp          # AOI 演算法核心
│   ├── main.cpp               # CLI 與 JSON 報告
│   └── train_classifier.cpp   # 分組切分、訓練與分類評估
├── models/
│   ├── pcb_defect_svm.yml     # 使用全資料重訓的正式模型
│   └── README.md              # 模型規格、來源與 checksum
├── web/
│   ├── app.py                 # FastAPI wrapper
│   └── index.html             # 上傳與結果介面
├── scripts/
│   ├── download_dataset.py    # Kaggle 資料下載與選擇性解壓
│   ├── prepare_dataset.py     # VOC XML → manifest.csv
│   └── evaluate.py            # IoU、Precision、Recall、F1 評估
├── tests/
│   ├── synthetic_test.cpp     # C++ PASS / FAIL 合成測試
│   └── test_evaluate.py       # Python IoU 與配對測試
├── docs/
│   ├── EXPERIMENT_REPORT.md   # 方法、結果、混淆矩陣與誤差分析
│   ├── evaluation_full.json   # 定位原始結果
│   ├── classification_holdout.json
│   ├── sample_result.jpg
│   └── INTERVIEW_NOTES.md
├── CMakeLists.txt
└── pyproject.toml
```

## 環境需求

- CMake 3.20+
- 支援 C++17 的編譯器
- OpenCV 4 或 OpenCV 5
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)（Web UI 與 Python 測試）

macOS：

```bash
brew install cmake opencv uv
```

Ubuntu：

```bash
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev
```

## 快速開始

### 1. 編譯 C++ 核心

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. 下載與整理 Kaggle 資料

完整 Kaggle 壓縮檔約 1.9 GB。腳本只解壓原始影像、基準板及 XML 標註，不解壓 rotation augmentation。

```bash
python3 scripts/download_dataset.py
python3 scripts/prepare_dataset.py
```

整理後會產生：

```text
data/processed/manifest.csv
data/processed/manifest.summary.json
```

大型資料、編譯結果與執行輸出均已加入 `.gitignore`。

### 3. 執行單張檢測

```bash
./build/pcb_aoi \
  --reference data/raw/PCB_DATASET/PCB_USED/01.JPG \
  --inspected data/raw/PCB_DATASET/images/Missing_hole/01_missing_hole_01.jpg \
  --output output/result.png \
  --json output/result.json
```

CLI 輸出：

```text
FAIL | defects=3 | time_ms=21.73 | classify_ms=217.87 | alignment=ok
```

此範例的 `classify_ms` 包含從磁碟載入約 48 MB SVM 模型；常駐程序可將模型只載入一次以降低後續請求延遲。

exit code：

| Code | 意義 |
| --- | --- |
| `0` | PASS，未偵測到瑕疵 |
| `1` | 輸入、讀檔或執行錯誤 |
| `2` | FAIL，偵測到至少一個瑕疵 |

可調參數：

```text
--threshold N   像素差異門檻，預設 20
--min-area N    最小 contour 面積，預設 10
--no-align      已知影像完全對齊時略過 ECC
--no-image      批次評估時不輸出標記圖片
--model PATH    指定 OpenCV SVM 模型
--no-classify   只定位，不判斷種類
```

JSON 範例：

```json
{
  "status": "FAIL",
  "alignment_succeeded": true,
  "classification_performed": true,
  "processing_time_ms": 12.34,
  "classification_time_ms": 18.20,
  "defect_count": 1,
  "defects": [
    {
      "id": 1,
      "x": 1600,
      "y": 320,
      "width": 70,
      "height": 60,
      "area": 453.5,
      "mean_difference": 79.7,
      "class_id": 0,
      "type": "missing_hole"
    }
  ]
}
```

### 4. 啟動 Web UI

```bash
uv sync
uv run uvicorn web.app:app --reload --port 8000
```

打開 <http://127.0.0.1:8000>，上傳 golden reference 與待測影像即可檢測。

### 5. 執行量化評估

六類各取 10 張快速驗證：

```bash
python3 scripts/evaluate.py --per-class 10
```

完整 693 張評估：

```bash
python3 scripts/evaluate.py --limit 0 --output output/evaluation_full.json
```

Python 測試：

```bash
uv run pytest
```

### 6. 重新訓練瑕疵分類器

先用獨立 board 測試，產生可信的 holdout 報告：

```bash
./build/train_defect_classifier \
  --holdout 11,12 \
  --model output/pcb_defect_svm_holdout.yml \
  --report docs/classification_holdout.json
```

確認結果後，使用全部標註物件訓練正式模型：

```bash
./build/train_defect_classifier --train-all --model models/pcb_defect_svm.yml
```

如果使用 VS Code，可以從 **Terminal → Run Task** 選擇 `AOI: Build`、`AOI: Test`、`AOI: Run Kaggle sample` 或 `AOI: Start Web UI`。

## 測試策略

- 合成一張無瑕疵 PCB 圖，確認 identical pair 必須 PASS。
- 人工加入一個區塊瑕疵，確認系統必須 FAIL 且 bounding box 與瑕疵重疊。
- 測試 IoU 計算與一對一 greedy matching，避免同一標註被重複配對。
- 測試偵測 ROI 能產生非空的 HOG feature vector。
- 使用完整資料集計算各類 TP、FP、FN，不只展示挑選過的範例。

## 已知限制

這是一個面試作品等級的 MVP，不是可直接上線的量產 AOI：

- 方法依賴同板型 golden reference；無法直接跨板型檢測。
- Kaggle 影像的光源、倍率與背景相對固定，真實產線需加入光照校正及相機標定。
- 六分類 holdout accuracy 為 71.29%，`mouse_bite` 與 `spur` 仍容易混淆；不可把預測種類當成百分之百可靠的量產判定。
- IoU `0.25` 低於通用物件偵測常用的 `0.5`，因為差異區域通常只涵蓋瑕疵核心，而資料標註框包含較多周圍背景。
- ECC 目前處理旋轉與平移；若有透視變形，需升級為 homography 或先做相機校正。
- 門檻為全域固定值；實際產品應依板型建立 recipe，或使用 validation set 自動調參。

## 下一步

1. 收集更多不同光源、板型與相機條件的資料，建立真正跨 domain 的 test set。
2. 以目前的 HOG + SVM 作 baseline，再比較小型 CNN 或 transfer learning 的六分類結果。
3. 將模型匯出 ONNX，使用 OpenCV DNN 或 ONNX Runtime 在 C++ 推論。
4. 加入相機校正、illumination normalization 與每板型 recipe。
5. 記錄 false call images，建立人工覆判與 active-learning 流程。
6. 增加批次 CSV 報告、良率 dashboard 與設備 log。

## 資料來源與聲明

- Dataset: [PCB Defects by Alfiia Akhatova on Kaggle](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- 本專案為學習與求職作品集用途，不代表 Kaggle、資料作者或任何 AOI 設備公司的官方產品。
- 使用資料前請自行確認並遵守 Kaggle 頁面所列的授權與服務條款。

