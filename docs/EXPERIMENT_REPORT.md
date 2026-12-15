# PCB AOI Inspector 實驗報告

> 實驗日期：2026-12-15  
> 專案版本：0.1.0  
> 任務：PCB 瑕疵定位與六種類型分類

## 1. 摘要

本專案實作一套以 C++17 與 OpenCV 為核心的 PCB 自動光學檢測（AOI）原型。系統採兩階段架構：先以 golden reference comparison 定位候選瑕疵，再以 HOG 特徵與 linear SVM 判斷瑕疵種類。

在 Kaggle PCB Defects 資料集的 693 張瑕疵影像、2,953 個標註物件上：

| 實驗 | 主要結果 |
| --- | ---: |
| 瑕疵定位 | Precision **89.83%**、Recall **97.80%**、F1 **93.64%** |
| 定位速度 | C++ 核心平均 **14.54 ms/image** |
| 六種類型分類 | Holdout accuracy **71.29%**、Macro F1 **71.60%** |

定位模型的優勢是高召回率，適合 AOI 優先降低漏檢的需求；主要問題是 mouse bite 的誤報，以及 short 的漏檢。分類器對 missing hole 最穩定，mouse bite 與 spur 則較容易互相混淆。

## 2. 研究問題

本實驗希望回答以下問題：

1. 使用無瑕疵基準板做影像差異，能否可靠地找出 PCB 瑕疵位置？
2. 演算法是否能維持適合互動式展示的處理速度？
3. 候選區域能否以輕量的 HOG + SVM 分成六種瑕疵？
4. 哪些類型最容易漏檢、誤報或被錯分？

## 3. 資料集

資料來源為 Kaggle `PCB Defects`。專案使用原始影像、golden reference 與 Pascal VOC XML 標註，不使用資料集中預先產生的 rotation augmentation。

### 3.1 資料規模

| 類型 | 影像數 | 標註物件數 |
| --- | ---: | ---: |
| Missing hole | 115 | 497 |
| Mouse bite | 115 | 492 |
| Open circuit | 116 | 482 |
| Short | 116 | 491 |
| Spur | 115 | 488 |
| Spurious copper | 116 | 503 |
| **合計** | **693** | **2,953** |

資料涵蓋 10 個 PCB board ID。每張瑕疵影像都能對應到相同板型的無瑕疵 reference image。

### 3.2 資料前處理

`scripts/prepare_dataset.py` 會：

1. 解析 Pascal VOC XML。
2. 確認瑕疵影像與 reference image 均存在。
3. 擷取 board ID、class 與 bounding boxes。
4. 產生可重現的 `manifest.csv` 與統計摘要。

整理結果沒有缺檔：`missing_files = []`。

## 4. 系統方法

```mermaid
flowchart LR
    A[Golden reference] --> C[ECC alignment]
    B[Inspected PCB] --> C
    C --> D[Gaussian blur]
    D --> E[Max-channel absolute difference]
    E --> F[Threshold + morphology]
    F --> G[Contour extraction]
    G --> H[Box padding and merging]
    H --> I[Candidate ROI]
    I --> J[HOG descriptor]
    J --> K[Linear SVM]
    K --> L[Position + defect type]
```

### 4.1 瑕疵定位

- **ECC alignment**：處理小幅旋轉和平移。若縮圖平均差異已很小，使用快速路徑略過 ECC 迭代。
- **Gaussian blur**：降低 JPEG 壓縮與感測雜訊。
- **最大通道差異**：對 B、G、R 三通道分別計算 absolute difference，再取每像素最大值，避免灰階轉換抹除細微色差。
- **Binary threshold**：實驗使用 difference threshold `20`。
- **Morphological closing**：連接同一瑕疵內的破碎區域。
- **Contour filtering**：最小 contour area 設為 `10`。
- **Box merging**：合併重疊的 padded boxes，減少同一瑕疵被重複計數。

### 4.2 瑕疵分類

1. 從差異影像擷取標註或偵測出的 ROI。
2. ROI 外加 5 pixels context，縮放至 `64 × 64`。
3. 執行 histogram equalization。
4. 抽取 HOG descriptor：block `16 × 16`、stride `8 × 8`、cell `8 × 8`、9 bins。
5. 使用 OpenCV `C_SVC`、linear kernel、`C = 2.5` 做六分類。

選擇 HOG + SVM 是為了建立運算量低、可解釋、可直接在 C++ 內部署的 baseline。正式模型使用全部 2,953 個物件訓練，模型大小約 48 MB。

## 5. 實驗設計

### 5.1 實驗 A：瑕疵定位

- 測試範圍：全部 693 張影像。
- Ground truth：2,953 個 Pascal VOC bounding boxes。
- Matching：prediction 與 ground truth 做一對一 greedy matching。
- 判定條件：IoU ≥ `0.25` 為 true positive。
- 推論參數：threshold `20`、minimum area `10`。
- 資料已由官方 reference 對齊，因此批次評估使用 `--no-align`；互動式 CLI/Web 仍保留 ECC alignment。
- 速度統計：只計 C++ 檢測核心，不含 JPEG I/O、Python subprocess 與分類模型載入。

IoU 使用 0.25 的原因是差異演算法找出的是實際變化核心，通常比資料集人工標註框更緊。這個門檻適合本資料集的定位特性，但不能直接與使用 IoU 0.5 的物件偵測論文橫向比較。

### 5.2 實驗 B：瑕疵分類

- 切分單位：PCB `board_id`，不是隨機物件切分。
- Training：其餘 8 塊 board，共 2,347 個物件。
- Holdout test：board 11、12，共 606 個物件。
- Holdout board 的任何 ROI 都不參與訓練。
- 評估輸入：ground-truth ROI 對應的差異影像 crop。
- 指標：Accuracy、per-class Precision/Recall/F1、Macro F1、confusion matrix。

以 board ID 分組可降低資料洩漏風險，因為同一板型上的線路、背景與光照非常相似。必須注意：本分類實驗測量的是「已知 ROI 的分類能力」，不是定位與分類串接後的端到端 accuracy。

### 5.3 實驗環境

| 項目 | 版本 |
| --- | --- |
| Architecture | Apple Silicon arm64 |
| OS | macOS 15.5 |
| Compiler | Apple Clang 17.0.0 |
| CMake | 4.1.1 |
| OpenCV | 5.1.0 |
| Python environment | 3.12.14 |
| Dependency manager | uv 0.12.9 |

## 6. 實驗結果

### 6.1 定位整體結果

| Metric | Value |
| --- | ---: |
| Images | 693 |
| Ground-truth objects | 2,953 |
| True positives | 2,888 |
| False positives | 327 |
| False negatives | 65 |
| Precision | **89.83%** |
| Recall | **97.80%** |
| F1 | **93.64%** |
| Mean core time | **14.54 ms/image** |
| Evaluation failures | **0** |

理論上以平均核心時間換算約為 68.8 images/s，但這不包含影像讀取、模型載入與設備通訊，因此不能直接宣稱為實際產線 throughput。

### 6.2 定位分種類結果

| Class | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing hole | 496 | 22 | 1 | 95.75% | 99.80% | 97.73% |
| Mouse bite | 490 | 181 | 2 | 73.03% | 99.59% | 84.26% |
| Open circuit | 482 | 7 | 0 | 98.57% | **100.00%** | **99.28%** |
| Short | 448 | 53 | 43 | 89.42% | 91.24% | 90.32% |
| Spur | 481 | 34 | 7 | 93.40% | 98.57% | 95.91% |
| Spurious copper | 491 | 30 | 12 | 94.24% | 97.61% | 95.90% |

觀察：

- Open circuit 定位最佳，沒有漏檢。
- Mouse bite 只有 2 個漏檢，但產生 181 個 false positives，是 precision 降低的主要來源。
- Short 有 43 個 false negatives，占全部 65 個漏檢的 66.2%，是召回率改善的第一優先。

### 6.3 分類整體結果

| Metric | Value |
| --- | ---: |
| Training objects | 2,347 |
| Holdout objects | 606 |
| Accuracy | **71.29%** |
| Macro F1 | **71.60%** |

### 6.4 分類分種類結果

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Missing hole | **92.93%** | **90.20%** | **91.54%** |
| Mouse bite | 54.26% | 70.00% | 61.14% |
| Open circuit | 85.71% | 59.41% | 70.18% |
| Short | 70.75% | 74.26% | 72.46% |
| Spur | 58.77% | 66.34% | 62.33% |
| Spurious copper | 77.27% | 67.33% | 71.96% |

### 6.5 Confusion matrix

列為實際類別，欄為預測類別，順序皆為 `missing_hole`、`mouse_bite`、`open_circuit`、`short`、`spur`、`spurious_copper`。

| Actual \ Predicted | Missing hole | Mouse bite | Open circuit | Short | Spur | Spurious copper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing hole | **92** | 3 | 1 | 6 | 0 | 0 |
| Mouse bite | 4 | **70** | 5 | 5 | 15 | 1 |
| Open circuit | 1 | 27 | **60** | 5 | 8 | 0 |
| Short | 2 | 15 | 4 | **75** | 4 | 1 |
| Spur | 0 | 8 | 0 | 8 | **67** | 18 |
| Spurious copper | 0 | 6 | 0 | 7 | 20 | **68** |

主要混淆方向：

- 27 個 open circuit 被判為 mouse bite。
- 20 個 spurious copper 被判為 spur，另有 18 個 spur 被判為 spurious copper。
- 15 個 mouse bite 被判為 spur。

這些類別的局部輪廓相似，而目前特徵只使用 absolute difference，缺少「銅箔是增加或減少」的方向資訊與更大的線路上下文。

## 7. 定性結果

![AOI detection example](sample_result.jpg)

輸出影像會標示 PASS/FAIL、瑕疵框與預測種類；JSON 同時提供 box、contour area、mean difference、`class_id` 與 `type`，可供 Web UI、MES 或後續人工覆判介面使用。

## 8. 誤差分析

### 8.1 False positives

Mouse bite 的 false positives 最多。可能原因：

- 板邊與孔洞附近本來就有高對比結構。
- reference 與 inspected image 的微小位置或光照差異會形成破碎 contour。
- 固定 threshold 無法同時適應板中心與邊界區域。

可行改善：加入 board-edge mask、局部 illumination normalization、依板型儲存 threshold/min-area recipe，或以 classifier 二次過濾候選框。

### 8.2 False negatives

Short 占多數漏檢。可能原因：

- 短路區域細且面積小，經 blur 或 threshold 後消失。
- 與鄰近銅箔亮度相似，max-channel difference 仍不明顯。
- morphology 參數可能對細線過度抑制。

可行改善：加入 multi-scale difference、line/edge feature、較小 blur kernel，並在 validation board 上針對 Short 做 threshold sweep。

### 8.3 Classification errors

HOG 擅長局部形狀，但不直接描述顏色變化方向，也沒有 PCB 線路拓樸資訊。下一版可以比較：

1. signed reference-minus-inspected channels，而非只有 absolute difference。
2. 將 reference、inspected、difference 三張 ROI 一起輸入。
3. 小型 CNN 或 transfer learning。
4. 加大 ROI context，捕捉線路是否真正斷開或相連。

## 9. 威脅與限制

- 資料集光源、背景、倍率相對固定，結果不能直接代表真實產線表現。
- 定位實驗使用 IoU 0.25，與常見 IoU 0.5 的模型不可直接比較。
- 批次定位評估使用已對齊資料，沒有單獨量化 ECC 在不同偏移量下的成功率。
- 分類測試使用 ground-truth ROI，不包含 detector box 誤差。
- Holdout 只有兩個 board ID，雖能降低 leakage，仍不足以代表所有新板型。
- 正式 SVM 使用所有資料重訓，因此正式模型本身不可再拿同一 holdout 宣稱 71.29%；該數字來自獨立的 holdout 實驗模型。
- 平均時間只測核心演算法，不包含 I/O、IPC、Web 與設備整合。

## 10. 可重現步驟

### 10.1 建置與測試

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
uv sync
uv run pytest
```

### 10.2 準備資料

```bash
python3 scripts/download_dataset.py
python3 scripts/prepare_dataset.py
```

### 10.3 完整定位評估

```bash
python3 scripts/evaluate.py \
  --limit 0 \
  --iou 0.25 \
  --threshold 20 \
  --min-area 10 \
  --output output/evaluation_full.json
```

### 10.4 分類 holdout 實驗

```bash
./build/train_defect_classifier \
  --holdout 11,12 \
  --model output/pcb_defect_svm_holdout.yml \
  --report output/classification_holdout.json
```

### 10.5 訓練正式模型

```bash
./build/train_defect_classifier \
  --train-all \
  --model models/pcb_defect_svm.yml
```

## 11. 結論

實驗證明 classical computer vision 能在固定板型與 golden reference 場景中建立高召回、速度快且可解釋的 AOI baseline。定位 F1 達 93.64%，足以作為候選區域產生器；HOG + SVM 的 holdout accuracy 為 71.29%，能展示完整分類管線，但仍有明確改善空間。

下一階段不應只追求更大的模型，而應優先建立跨光照、跨相機與跨板型測試集，再比較 signed-difference feature、小型 CNN 與現有 baseline，並加入人工覆判及 false-call 回流機制。

## 12. 原始結果檔

- [完整定位結果](evaluation_full.json)
- [分類 holdout 結果](classification_holdout.json)
- [面試口頭講解](INTERVIEW_NOTES.md)

