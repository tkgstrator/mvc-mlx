<p align="center">
  <img src="assets/app-icon.png" width="96" height="96" alt="MVC-MLX App Icon">
</p>

# mvc-mlx

[![CI](https://github.com/tkgstrator/mvc-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/tkgstrator/mvc-mlx/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Pure%20Swift%20mlx--swift-black.svg)](https://github.com/ml-explore/mlx-swift)

**Apple Silicon Mac のためだけに作られた、48 kHz リアルタイム / オフライン音声変換 & オンデバイス LoRA 学習アプリ（`MVCStudio`）** です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mvc-stack-diagram-dark.svg">
  <img src="assets/mvc-stack-diagram-light.svg" alt="MVC-MLX Overview Diagram" width="100%">
</picture>

---

## アプリ画面（`MVCStudio` · Native macOS SwiftUI）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-live-dark.png">
  <img src="assets/screenshot-live-light.png" alt="MVCStudio Live Real-Time Conversion" width="100%">
</picture>

<details>
<summary>ファイル変換・LoRA 学習・モデル編集・設定画面を見る</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-convert-dark.png">
  <img src="assets/screenshot-convert-light.png" alt="MVCStudio File Conversion Page" width="100%">
</picture>
<br><br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-lora-dark.png">
  <img src="assets/screenshot-lora-light.png" alt="MVCStudio On-Device MLX LoRA Trainer" width="70%">
</picture>
<br><br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-edit-dark.png">
  <img src="assets/screenshot-edit-light.png" alt="MVCStudio Voice Model Label and Icon Editor" width="60%">
</picture>
<br><br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-settings-audio-dark.png">
  <img src="assets/screenshot-settings-audio-light.png" alt="MVCStudio Settings Audio I/O and Built-in Virtual Microphone" width="88%">
</picture>
<br><br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-settings-models-dark.png">
  <img src="assets/screenshot-settings-models-light.png" alt="MVCStudio Settings Base Models" width="88%">
</picture>
<br><br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-settings-about-dark.png">
  <img src="assets/screenshot-settings-about-light.png" alt="MVCStudio Settings About" width="88%">
</picture>
</details>

---

## 特長（なぜ MVC-MLX なのか）

### 1. 既存技術に劣らない品質と、リアルタイム領域での明確な優位性

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/feature-advantage-dark.svg">
  <img src="assets/feature-advantage-light.svg" alt="Advantage over RVC v2 Online" width="100%">
</picture>

- 従来の RVC v2 Online は非因果モデルと毎チャンク位相リセットにより、**専用 GPU 環境でも 55–58 ms/chunk** を要し、120 ms の低遅延帯では音質崩壊（UTMOS `-0.505`）や 50 Hz コムノイズ（`+3.62–4.07 dB`）が発生します。
- MVC-MLX は厳密因果フロントエンド + 連続位相 `ContPhase` により、**Apple Silicon 単体でネイティブ 48 kHz・120–140 ms 低遅延**を実現しながら、RVC v2 Online を上回る発音保持（Content `0.710` vs `0.669`）と 50 Hz コムノイズ最小化（`+0.99 dB`）を達成。オフライン変換でも RVC 相当の話者類似度（`0.953` vs `0.954`）を単一モデルで両立します。

### 2. オンデバイス LoRA 学習（軽量・高速・ゼロから作り直し不要）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/feature-lora-dark.svg">
  <img src="assets/feature-lora-light.svg" alt="On-Device MLX LoRA Adaptation" width="100%">
</picture>

- RVC のように新しい声ごとにモデル全体を再学習する必要がなく、ベースモデルを固定したまま **全体の約 2%（`~3–6 MB`）の軽量 LoRA 差分だけ** を Apple Silicon GPU 上で直接学習できます。
- 学習した LoRA はロード時に `< 5 ms` でベース重みへ自動マージされるため、**推論速度のオーバーヘッドはゼロ（マージ誤差 `MAE 3.0e-6`）**です。

| 項目 | 目安（Apple M1 Ultra 実測 `~0.6 s/step`） |
|---|---|
| **必要な学習データ** | クリーン音声 **5〜30 分**（目安 **50〜300 ファイル** / `.wav`, `.m4a`, `.mp3`, `.flac`） |
| **学習所要時間（クイック 200 steps）** | **約 2 分** |
| **学習所要時間（標準 400 steps）** | **約 4 分** |
| **学習所要時間（高精度 1000 steps）** | **約 10 分** |
| **LoRA アダプタサイズ** | **`~3–6 MB`**（RVC フルモデル比で 1/15・共有や配布も軽量） |

### 3. 完全 Python レス・Pure Swift (`mlx-swift`) 直結による高速動作

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/feature-swift-dark.svg">
  <img src="assets/feature-swift-light.svg" alt="Zero-Python Pure Swift Direct Execution" width="100%">
</picture>

- Python 環境も、ローカル HTTP サーバーやブリッジアダプタも一切不要。CoreAudio から `mlx-swift` Metal GPU・48 kHz 出力まで **Swift 単一プロセスで直結**するため、通信・シリアライズ遅延ゼロで動作します。

### 4. 高精度混合量子化（`oQ4e`）による「精度維持 × 高速化」

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/feature-oq4e-dark.svg">
  <img src="assets/feature-oq4e-light.svg" alt="oQ4e Mixed-Precision Quantization" width="100%">
</picture>

- 活性化重要度（imatrix）+ 最小二乗スケール再適合（LSQ）+ 層別 4 / 6 / 8-bit 混合精度の `oQ4e` 量子化を採用。
- 一般的な単純 4-bit 量子化（Naive Q4）とほぼ同サイズ（**4.5–5.4× 圧縮**）のまま、**量子化誤差を 64〜72% 削減**（Vocoder SNR `25.38 dB → 35.43 dB`、Content `cos = 0.9990`）し、メモリ帯域削減による高速化（`3.09 ms → 2.64 ms`）を両立しています。

---

## 変換速度（Apple M1 Ultra 実測）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-speed-dark.svg">
  <img src="assets/benchmark-speed-light.svg" alt="Conversion Speed Benchmark" width="100%">
</picture>

- **リアルタイム 48 kHz 変換**: `16.5 ms p50` / `19.0 ms p95`（20 ms チャンク、`RTF 0.83`）— `p95` でも 20 ms 枠内で音途切れなし
- **オフライン 48 kHz ファイル変換**: **最大 `18.8× RT`**（1 分の音声を約 **3.2 秒**で 48 kHz 変換）
- **ボイスモデル切替**: **`< 1 ms`**（プリロード済みモデルをゼロコピー即切替）

---

## インストール & 使い方（macOS 14+ / Apple Silicon）

### 1. アプリをダウンロード（DMG）
1. [**GitHub Releases**](https://github.com/tkgstrator/mvc-mlx/releases/latest) から最新の **`MVCStudio-*-arm64.dmg`** をダウンロードして開きます。
2. `MVCStudio.app` を `Applications` フォルダへドラッグ＆ドロップして起動します。
   - *初回起動時に未署名警告が出た場合は、アプリを右クリック →「開く」または `xattr -cr /Applications/MVCStudio.app` を実行してください。*
   - *ソースからビルドする場合*: `open app/MVCStudio.xcodeproj` → Xcode で `⌘R`

### 2. モデル取得 → 仮想マイク導入 → LoRA 学習 → 音声変換
1. **ベースモデルを取得**: **「設定」→「ベースモデル」** から Hugging Face ([`ultemica/mvc-mlx`](https://huggingface.co/ultemica/mvc-mlx)) のモデル（`.safetensors`）をダウンロード（カタログは [`models.json`](models.json) から自動同期）。
2. **内蔵仮想マイクを導入（OBS / Discord / Zoom 直結）**: **「設定」→「Audio I/O」** から同梱の CoreAudio 仮想マイク（**`MVC-MLX Virtual Mic`**）を 1 クリックでインストール。BlackHole 等の外部アプリ不要で OBS や通話アプリのマイク入力に直接指定でき、ヘッドホンモニターも独立出力できます。
3. **自分の声の LoRA を作成**: **「LoRA 学習」** から音声フォルダ（5〜30 分）を指定して開始 → 数分で学習が完了し、自動でボイス一覧に登録されます。
4. **リアルタイム / ファイル変換**: **「ライブ」** タブでリアルタイム音声変換、**「ファイル変換」** タブで単体／フォルダ一括の 48 kHz 変換（`WAV 24-bit` / `WAV 16-bit` / `FLAC` / `M4A`）が行えます。

---

## 詳細ドキュメント

- **技術仕様・詳細ベンチマーク・ベースモデル学習手順**: [**`docs/README.md`**](docs/README.md)
- **これまでの実験ログ・失敗と教訓（試して駄目だった構成と解決策）**: [**`docs/EXPERIMENTS.md`**](docs/EXPERIMENTS.md)
- **コントリビュータ & AI エージェント向けガイド**: [**`AGENTS.md`**](AGENTS.md) / [**`llms.txt`**](llms.txt)

## License

[MIT License](LICENSE)
