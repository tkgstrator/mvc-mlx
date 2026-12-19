# MVC-MLX Technical Specification & Benchmarks

> エンドユーザー向けのクイックスタートはルート [`README.md`](../README.md) を参照してください。
> これまでに試して失敗・採用見送りになったアーキテクチャや教師データ・最適化の教訓は [**`docs/EXPERIMENTS.md`**](EXPERIMENTS.md) にまとめています。
> 本ドキュメントでは、最終採用された因果蒸留フロントエンド・MVC v6 合成エンジン・オンデバイス MLX LoRA 学習・客観ベンチマーク・ベースモデル事前学習（PyTorch）の技術詳細をまとめています。

---

## 1. 技術仕様（箇条書きサマリ）

### 1.1 因果蒸留フロントエンド（Zero Future Leakage）
- **共有 `CausalLogMelMLX`**: 16 kHz PCM → 128-bin trailing log-mel（ホップ `160 samples = 10 ms`、先読み 0 ms）を 2 つのフロントエンドで共有。
- **`ContentStudent-v3`（10.43M パラメータ）**:
  - 因果 Conv2d メルステム + 10 層 Pre-LN Causal Transformer + スライディングウィンドウ注意（60 フレーム KV キャッシュ）。
  - 20 ms / 40 ms のマルチヘッド因果先読み出力（日本語大規模マルチ話者コーパスで ContentVec / HuBERT L9 768 次元表現を蒸留）。
  - 厳密因果性検証済み（未来フレーム摂動時の最大絶対誤差 `0.0`）、ストリーミング `step()` とバッチ `forward()` の一致誤差 `< 1e-4`。
- **`RMVPEStudent`（3.16M パラメータ）+ `OnlinePitchTracker`**:
  - 因果 20 ms 先読みのピッチ・有声/無声推定（日本語大規模マルチ話者コーパスで蒸留）。
  - 厳密因果の P2 ピッチ追従（3 秒移動中央値 + オクターブ外れ値棄却 + ライブ半音シフト）。

### 1.2 MVC v6 48 kHz 合成エンジン（`MVCV6Vits48MLX`）
- **モデル構造（MIT `f0G48k` 互換、推論パラメータ 28.72M / FP16 約 55–77 MB `.safetensors`）**:
  - `enc_p`: 6 層 Relative-Position Self-Attention `TextEncoder`（768 → 192 ch, window=10）。
  - `flow`: 4 段 Mean-Only `ResidualCouplingBlock`（3 層 `k=5` WaveNet + Flip 畳み込み）。
  - `dec`: 512 ch `HiFiGANNSFGenerator`（`ups=[12, 10, 2, 2]`, `k=[24, 20, 4, 4]`, `hop=480` → **48 kHz**、全層 `LeakyReLU(0.1)`）。
- **`ContPhase` 連続位相ストリーミング（再学習ゼロで UTMOS +0.234 改善）**:
  - **float64 厳密因果位相アキュムレータ** + **グローバルフレーム番号ベースの決定論的潜在ノイズ**（SplitMix64 + Box-Muller）+ **5 ms 線形シームクロスフェード**により、チャンク境界の 50 Hz コムノイズを最小化（`+0.99 dB`）。
- **Apple Silicon Metal カーネル最適化（`mlx-swift`）**:
  - `ConvTranspose1d` の Polyphase Overlap-Add 行列積化、MRF ステージ別カーネル切替（`i2c / grouped / sep`）、高レートステージの受容野厳密クロップ、`MLX.compile()` グラフ融合。

### 1.3 オンデバイス MLX LoRA 学習（`MVCLoRATrainer` · Pure Swift）
- 対象テンソル: `enc_p` (`emb_w`, `qkv_w`, `o_w`, `f1_w`, `f2_w`, `proj_w`)、`flow` (`pre_w`, `in_w`, `rs_w`, `post_w`)、`dec` (`pre_w`, `up_w`) の全 2D 重みへ低ランク LoRA (`W + (alpha / r) * A @ B`) を注入。
- 損失関数: 4 解像度 Real-DFT Multi-Resolution STFT（`nFFT = 256, 512, 1024, 2048`、ブロック連結微分パス）+ 48 kHz 波形 L1 損失。
- 最適化: FP32 AdamW + Cosine LR スケジュール + グローバル勾配ノルムクリッピング。
- 書き出し: マージ済み `.safetensors` と軽量 LoRA アダプタ（`~3–6 MB`）の両対応。軽量アダプタはロード時にベース重みへ `< 5 ms` で自動マージされ、推論速度オーバーヘッドゼロ（マージ版との誤差 `MAE = 3.01e-06`）。

### 1.4 `oQ4e` 混合精度量子化
- 活性化重み付き重要度行列（**imatrix**）+ グループ単位の最小二乗スケール/ゼロ点再適合（**LSQ refit**）+ 感度ベースの **4 / 6 / 8-bit 混合精度割当**。
- Naive Q4 とほぼ同サイズ（4.5–5.4× 圧縮）のまま、量子化誤差を **0.46–0.59×** へ削減。

---

## 2. 変換速度・数値パリティ（Apple M1 Ultra · Pure Swift `mlx-swift`）

### 変換速度一覧

| 処理モード / 操作 | 条件 | 実測速度 `↓` | `RTF` / 倍速 |
|---|---|---:|---:|
| **Online 48 kHz フル変換** | 20 ms chunk (120 ms mode) | **`16.51 ms p50` / `18.95 ms p95`** | **`0.825` (1.21× RT)** |
| **Online 24 kHz 軽量版 (Small)** | 20 ms chunk (100 ms mode) | **`8.80 ms p50`** | **`0.440` (2.27× RT)** |
| **Offline 48 kHz ファイル変換 (長尺)** | 6.84 s 発話 → 48 kHz | **`363.3 ms`** | **`0.053` (18.8× RT)** |
| **Offline 48 kHz ファイル変換 (短尺)** | 1.00 s 発話 → 48 kHz | **`86.0 ms`** | **`0.086` (11.6× RT)** |
| **ボイスモデル切替** | プリロード済み `.safetensors` | **`< 1 ms`** | Zero-Copy |
| **オンデバイス MLX LoRA 学習** | 48 kHz (`r=8–16`) | **`~0.6 s / step`** | Apple Silicon GPU |

### リアルタイム変換のレイテンシプリセット

アルゴリズム遅延 = チャンク（`10 ms × F`）+ 特徴先読み（`max(ContentStudent ヘッド, RMVPE ヘッド)`）+ 生成先読み（`10 ms × L`）。実際の体感遅延にはさらに推論時間と CoreAudio 入出力バッファ（目安 30〜50 ms）が加わります。RMVPE ヘッドは v6 / LoRA の学習条件に合わせ全プリセットで 20 ms 固定です。

| プリセット | チャンク F | ContentStudent ヘッド | 生成先読み L | アルゴリズム遅延 | 備考 |
|---|---:|---:|---:|---:|---|
| 80 ms | 2（20 ms） | 20 ms | 4（40 ms） | 80 ms | |
| 100 ms | 2（20 ms） | 40 ms | 4（40 ms） | 100 ms | |
| **120 ms** | 2（20 ms） | 40 ms | 6（60 ms） | 120 ms | 既定値（従来と同一出力） |
| 200 ms | 4（40 ms） | 40 ms | 12（120 ms） | 200 ms | |
| 300 ms | 6（60 ms） | 40 ms | 20（200 ms） | 300 ms | **実験的** |

- 200 / 300 ms は、同一特徴量で生成したオフライン変換に対する対数スペクトル距離が縮まる（F2L6 `3.079` → F4L12 `2.836` → F6L20 `2.767`）ことのみを確認しています。**聴感評価（リスニングテスト）は未実施**であり、音質向上を主張するものではありません。
- 1 ステップの計算時間はチャンク長にほぼ依存しないため、F が大きいほど RTF は下がります。
- 200 ms 以上では自分の声のモニタリングに違和感が出やすくなります。

### Pure Swift 数値パリティ（参照実装との実重み 1.0 s 比較）

| ステージ | 誤差 |
|---|---|
| `CausalLogMelMLX` (128-bin trailing log-mel) | `MAE = 0.000e+00` |
| `RMVPEStudentMLX` (3.16M 因果ピッチ + 有声判定) | `hz MAE = 0.000 Hz`, `uv 100/100` |
| `ContentStudentMLX` (v3 10.4M 因果 Transformer) | `MAE = 1.792e-04`, `cosine = 0.999999` |
| `MVCV6Vits48MLX` Offline `forward()` (48 kHz) | `MAE = 4.076e-06` |
| `MVCV6Vits48MLX` Online `ContPhase step()` (48 kHz) | `MAE = 2.814e-06` |
| `MVCLoRATrainer` マージ済み vs 軽量アダプタ | `MAE = 3.006e-06` |

---

## 3. 既存技術との客観比較（評価用クリーン音声 8 発話平均）

### Online Division（厳密因果ストリーミング）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmark-online-dark.svg">
  <img src="../assets/benchmark-online-light.svg" alt="Online Streaming Benchmark Comparison" width="100%">
</picture>

| モデル | 出力 SR | 総遅延 `↓` | 実測計算時間 / HW | UTMOS (16k評価) `↑` | WavLM Sim `↑` | Lag-Aligned Content `↑` | Comb50 (50 Hz) `↓` | 3–10 kHz SFM `↓` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **MVC v6 Hybrid (ContPhase)** | **48 kHz** | **120 ms** | **16.5 ms / 20ms (M1U Swift)** | 2.227 | 0.944 | 0.692 | **+0.99 dB** | 0.1455 |
| **MVC v6 PureOn (ContPhase)** | **48 kHz** | **140 ms** | **16.5 ms / 20ms (M1U Swift)** | 2.253 | 0.943 | **0.710** | **+1.50 dB** | 0.0822 |
| **MVC v6 Hybrid (ContPhase)** | **48 kHz** | **140 ms** | **16.5 ms / 20ms (M1U Swift)** | 2.256 | 0.944 | 0.698 | +2.70 dB | 0.1349 |
| MVC v6 (位相リセット比較) | 48 kHz | 140 ms | — | 2.022 | — | — | — | — |
| MVC Stage 3.5 Small | 24 kHz | 100 ms | 8.8 ms / 20ms (M1 Ultra) | **2.519** | **0.959** | 0.728 | +1.91 dB | 0.1014 |
| MVC v5 NSF-HiFiGAN | 48 kHz | 120 ms | 19.0 ms / 20ms (M1 Ultra) | 2.338 | 0.941 | 0.720 | +3.47 dB | 0.0653 |
| MVC v4.1 Snake | 48 kHz | 140 ms | 30.0 ms / 40ms (M1 Ultra) | 2.444 | 0.939 | **0.731** | +5.92 dB | 0.1238 |
| RVC v2 Online (SOLA) | 40 kHz | 250 ms | 58.0 ms / chunk (GPU) | 2.280 | **0.959** | 0.679 | +3.62 dB | **0.0172** |
| RVC v2 Online (SOLA) | 40 kHz | 120 ms | 55.0 ms / chunk (GPU) | 2.011 | 0.947 | 0.669 | +4.07 dB | 0.0170 |
| Beatrice v2 Online | 24 kHz | 40–80 ms | CPU real-time | 1.772 | 0.933 | 0.661 | +2.63 dB | 0.0149 |

### Offline Division & `oQ4e` 混合精度量子化

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmark-offline-oq4e-dark.svg">
  <img src="../assets/benchmark-offline-oq4e-light.svg" alt="Offline Quality and oQ4e Quantization Benchmark" width="100%">
</picture>

| モデル | 出力 SR | 構造 | UTMOS `↑` | WavLM Sim `↑` | Content `↑` | 3–10 kHz SFM `↓` |
|---|---:|---|---:|---:|---:|---:|
| RVC v2 Fresh (`f0G40k`) | 40 kHz | VITS Flow + 512ch | 2.516 | **0.954** | 0.728 | **0.0054** |
| RVC v2 Ref | 40 kHz | VITS Flow + 512ch | **2.526** | 0.950 | **0.759** | 0.0200 |
| **MVC v6 Hybrid Off** | **48 kHz** | **同一重み (`f0G48k`)** | 2.331 | 0.953 | 0.712 | **0.0342** |
| MVC v4.1 Snake Off | 48 kHz | Custom 48k Snake | 2.370 | 0.950 | 0.723 | 0.0807 |
| MVC v5 NSF-HiFi Off | 48 kHz | Custom 48k ResizeConv | 2.213 | 0.950 | 0.707 | 0.0857 |

| モデル | 方式 | サイズ `↓` | Bits/Weight | 劣化指標 vs FP32 |
|---|---|---:|---:|---|
| `ContentStudent-v2` (10.4M) | **oQ4e (4/6-bit)** | **7.70 MB** | 5.91 | cos **`0.99898`**（Naive Q4 比 **-64% 誤差**） |
| `ContentStudent-v2` (10.4M) | Naive Q4 | 6.73 MB | 5.16 | cos `0.99719` |
| `RMVPEStudent` (3.16M) | **oQ4e (4/6-bit)** | **2.82 MB** | 7.13 | mean **`1.22 c`**, gross>50c **`0.53%`**（**-72% 誤差**） |
| `RMVPEStudent` (3.16M) | Naive Q4 | 2.56 MB | 6.47 | mean `4.29 c`, gross>50c `2.21%` |
| Vocoder `MVC Base` (21.0M) | **oQ4e (4/6/8-bit)** | **18.46 MB** | 7.02 | SNR **`35.43 dB`**, MAE **`0.00064`**（**+10.1 dB**） |
| Vocoder `MVC Base` (21.0M) | Naive Q4 | 16.68 MB | 6.34 | SNR `25.38 dB`, MAE `0.00205` |

---

## 4. ベースモデル事前学習・蒸留・`.safetensors` 書き出し（開発者向け / PyTorch）

> エンドユーザーの推論・アプリ利用・話者 LoRA 学習には Python は不要です。以下は GPU クラスタでベースモデルや因果フロントエンドを事前学習するための手順です。

```bash
cd training

# 1. Causal ContentStudent-v3 / RMVPEStudent 蒸留 (PyTorch / DDP)
python scripts/train_mvc_content_student.py --help
python scripts/train_mvc_rmvpe_student.py --help

# 2. MVC v6 (48 kHz MIT f0G48k) フルファインチューン (PyTorch)
python scripts/train_mvc_v6_vits48.py --help

# 3. 学習済み .pt 重みから MVCStudio 用 .safetensors への書き出し
python scripts/export_safetensors.py \
  --content /path/to/content_student_v3_best.pt \
  --rmvpe /path/to/rmvpe_student_best.pt \
  --v6 /path/to/mvc_v6_voice_48k_infer_fp16.pt \
  --out-dir /path/to/safetensors_out
```

---

## 5. Repository Layout

```text
mvc-mlx/
├── README.md                  # エンドユーザー向け（DMG 導入・変換速度・4特長図）
├── AGENTS.md                  # AI コーディングエージェント & コントリビュータ向け設計ガイド
├── llms.txt                   # LLM コンテキスト用ファイルインデックス
├── models.json                # リモート配信モデルカタログ（アプリ内 HF ダウンローダが自動同期）
├── app/
│   ├── MVCStudio.xcodeproj    # ネイティブ macOS SwiftUI アプリ（Pure Swift / Zero Python）
│   ├── Sources/MVCStudio/     # TopView / SettingsView / Dialogs (LoRA学習・HF取得) / CoreAudio
│   ├── Tests/MVCStudioTests/  # アプリ単体テスト
│   └── Packages/MVCInference/ # 100% Pure Swift mlx-swift 推論 & On-Device LoRA 学習パッケージ
├── assets/                    # ライト/ダーク両対応 SVG（16 枚・Zero Box-in-Box）
├── docs/README.md             # 本技術仕様・詳細ベンチマーク・ベースモデル学習ガイド
├── training/                  # ベースモデル事前学習・蒸留・量子化・.safetensors 書出し（開発者向け）
│   ├── pyproject.toml
│   ├── neon_vc/               # 因果フロントエンド・MVC v6 参照・oQ4e 量子化
│   ├── scripts/               # 学習・蒸留・.safetensors 書出し・SVG 図生成
│   └── tests/                 # PyTorch / MLX 検証テスト
└── .github/workflows/         # CI & Apple Silicon DMG 自動リリース
```
