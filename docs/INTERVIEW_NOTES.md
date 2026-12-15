# 面試講解筆記

## 30 秒版本

我用 C++17 和 OpenCV 做了一套 PCB AOI MVP。它先用 golden reference、ECC 對位與影像差異定位瑕疵，再以 HOG + SVM 判斷六種瑕疵，最後輸出 PASS/FAIL、bounding boxes、種類和 JSON。定位在 693 張影像上的 Recall 97.8%、Precision 89.8%、F1 93.6%；分類依 board ID 分組測試的 accuracy 是 71.3%，所以我也保留 confusion matrix 說明目前限制。

## 三分鐘版本

### 1. 問題

AOI 不能只回答一張圖有沒有瑕疵，還必須定位、控制誤報和漏檢、量測速度，並提供能讓設備或 MES 使用的結果。

### 2. 架構

- C++17/OpenCV 負責即時影像處理。
- FastAPI 只作為展示層，透過 subprocess 呼叫相同的 C++ binary，因此 CLI 與 Web 不會有兩套演算法。
- Python 負責資料 manifest、VOC XML 解析與評估，不放在即時推論路徑。

### 3. 演算法

1. 使用 ECC 處理旋轉與平移；若縮圖已近似對齊就走快速路徑。
2. Gaussian blur 降低 JPEG 與感測器雜訊。
3. 不使用單純灰階差，而取 BGR 三個通道的最大差異，保留顏色細微但結構重要的線路缺陷。
4. Threshold、morphological closing、contour extraction。
5. 對 bounding boxes 加 padding 並合併重疊區域，避免一個缺陷被切成多個 false positives。
6. 對候選 ROI 抽 HOG 特徵，再交給 linear SVM 做六分類。

### 4. 驗證

- 使用 693 張完整資料，不只挑成功圖。
- 用 XML bounding boxes 做一對一 IoU matching。
- 最初版本 Recall 很高但 Precision 只有約 60%；分析後發現同一 defect 會產生多個 contour。
- 加入 region merging 後，Precision 提升至約 90%，F1 提升到約 94%。
- 仍保留 Short 的 43 個 false negatives 和 Mouse bite 的 181 個 false positives，作為下一步改善依據。
- 分類不能隨機切圖，否則相同 PCB 紋理會造成 data leakage；因此保留 board 11、12 作測試，得到 71.29% accuracy。

### 5. 工程考量

- 參數驗證與清楚的 exit codes。
- PASS、FAIL、error 分開處理。
- JSON 結果供上層系統整合。
- CMake 支援 OpenCV 4/5。
- C++ 和 Python 都有測試。
- 大型資料與輸出不進 Git。

## 可能追問

### 為什麼不用 YOLO？

先建立可解釋的 classical baseline，符合固定板型 golden-template AOI 的場景。現在的版本已採兩階段設計：classical detector 找 ROI，HOG + SVM 分類；下一步才會用小型 CNN 和這個 baseline 公平比較，而不是直接假設深度學習一定更好。

### 為什麼 IoU 用 0.25？

演算法定位的是實際像素差異核心，但資料集的標註框包含較多背景。若用 0.5，會把位置正確但框較緊的結果判成錯誤。我會同時說明這個選擇，並在量產專案由規格決定定位容許度。

### 怎麼降低 false positive？

- 依板型建立 threshold/min-area recipe。
- 做 illumination normalization。
- 排除板邊與固定反光區域。
- 使用 validation set 選參數。
- 加入 ROI classifier 對候選區域二次確認。

### 怎麼避免 data leakage？

不能隨機以影像切分，因為相同 board ID 的圖非常相似。模型版本應以 board ID 分組切 train/validation/test；目前 classical baseline 沒有用資料訓練，但調參時仍應使用獨立 validation board。

### 如果相機角度變化更大？

先做相機標定與畸變校正，再使用 feature matching + homography。若是 3D 高低差，需要加入多光源、結構光或 3D 量測，而不是只靠 2D warp。

