# Defect classification model

`pcb_defect_svm.yml` 是供 C++ 推論使用的 OpenCV SVM 模型。

## 規格

- Task：六類 PCB defect classification
- Classes：`missing_hole`、`mouse_bite`、`open_circuit`、`short`、`spur`、`spurious_copper`
- Input：difference-image ROI，外加 5 pixels context 後縮放至 64 × 64
- Feature：HOG，16 × 16 block、8 × 8 stride、8 × 8 cell、9 bins
- Classifier：OpenCV C-SVC，linear kernel，C = 2.5
- Training set：全部 2,953 個標註物件
- Size：約 48 MB
- SHA-256：`1a28f8e3899e2467b3e90933218bee0ef3b0e80c19761ee377eb4f0dfbbeb10d`

## 評估說明

正式模型使用全部資料訓練。README 中的 71.29% holdout accuracy 不是在此正式模型上重新測試，而是先將 board 11、12 完整保留、只用其餘 board 訓練的獨立實驗結果。這可避免拿訓練資料評估正式模型。

完整方法、per-class metrics 與 confusion matrix 請見 [`docs/EXPERIMENT_REPORT.md`](../docs/EXPERIMENT_REPORT.md)。

## 重新訓練

```bash
./build/train_defect_classifier --train-all --model models/pcb_defect_svm.yml
```

重新訓練後 checksum 會改變，提交前應同步更新本文件。
