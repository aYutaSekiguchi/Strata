# Strata + 実行時エキスパート剪定（Dynamic Expert Pool）

[English](README.md) | 日本語

**大規模な MoE モデルを限られたメモリ環境で動かすためのアプローチとして、プロンプトに応じた実行時の動的エキスパート剪定（Dynamic Expert Pool）を実装・検証した [Strata](https://github.com/Niko1221/Strata) フォークです。**

重みを静的に削除するのではなく、プロンプトごとに必要なエキスパートだけを推論時に選んで常駐させることで、メモリ制約と汎用性能の両立を狙っています。実証実験として、通常 50 GiB 超（`50.15 GiB`）を必要とする [`Qwen3.8-Flash-Next-GSQ-RCO`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)（`IQ3_XXS`）を **32 GiB 以内（合計 `30.70 GiB`、VRAM `27.15 GiB`、SSD オフロード `0`、メモリ 38.8% 削減）** で実行でき、ベース比の性能劣化を `0〜4.6 pt`（相対 `0〜6.2%`）に抑えつつ、静的ドメイン剪定版 [`Qwen3.8-Flash-Next-GSQ-RCO-Coder`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)（`IQ1_M`）で起きる多言語・一般知識の大幅低下を回避しました。

> **既存研究との関係について**: 本手法の着想は Microsoft Research らの **DEP**（*Dynamic Expert Pruning for Multi-Agent Systems*, [arXiv:2610.02951](https://arxiv.org/abs/2610.02951)）をはじめとする先行研究（[参考文献](#先行研究と参考文献)）を参考にしていますが、外部予測器を学習するオリジナルの DEP とは手法が異なるため、本 README では DEP と混同しないよう**本手法（Dynamic Pool）**と表記します（※コード・CLI オプションやディレクトリ名には実装上の経緯から `dep` 接頭辞を残しています）。

---

## 比較対象のモデル

- **`GSQ-RCO IQ3_XXS`** — [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)（`IQ3_XXS`、全 512 expert/層、実行時剪定なしのベース）
- **`GSQ-RCO IQ3_XXS + Dynamic Pool 50%`** — 同じ `GSQ-RCO IQ3_XXS` に対し、本手法で各層 256/512 expert のみを動的に常駐
- **`GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%`** — 同じ `GSQ-RCO IQ3_XXS` に対し、本手法で各層 192/512 expert のみを動的に常駐
- **`GSQ-RCO-Coder IQ1_M`** — [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)（`IQ1_M`、コード・ツール向けに 256/512 expert へ恒久削減された公式派生版）
- **`qwen3.8-flash`（Experiential Labs）** — Experiential Labs 提供のホスト API での参照値

---

## 精度の測定結果（概要）

### 実測値

| 指標 | `GSQ-RCO IQ3_XXS` | **`+ Dynamic Pool 50%`** | **`+ Dynamic Pool 37.5%`** | `GSQ-RCO-Coder IQ1_M` |
|---|---:|---:|---:|---:|
| **合計メモリ**（VRAM + RAM + SSD）| 50.15 GiB *（RAM/SSD へ溢れる）* | **30.70 GiB** *（VRAM 27.15 GiB / SSD 0）* | **25.71 GiB** *（VRAM 22.16 GiB / SSD 0）* | 33.96 GiB *（実行時 40.41 GiB）* |
| **BFCL v3 Multi-Turn**（100 問 subset）| 47 / 100 | **48 / 100** | **45 / 100** | 50 / 100 |
| **Aider Polyglot pass@2**（48 課題 subset）| 39 / 48（81.3%）| **37 / 48（77.1%）** | **33 / 48（68.8%）** | 30 / 48（62.5%）|
| **Global-MMLU Lite**（800 問 subset・8 言語）| 595 / 800（74.4%）| **558 / 800（69.8%）** | **505 / 800（63.1%）** | 419 / 800（52.4%）|
| **MGSM**（660 問 subset・11 言語）| 630 / 660（95.5%）| **636 / 660（96.4%）** | **624 / 660（94.5%）** | 528 / 660（80.0%）|

### ベース（`GSQ-RCO IQ3_XXS`）との差

| 指標 | **`+ Dynamic Pool 50%`** | **`+ Dynamic Pool 37.5%`** | `GSQ-RCO-Coder IQ1_M` |
|---|---:|---:|---:|
| **合計メモリ** | **−38.8%（−19.45 GiB）** | **−48.7%（−24.44 GiB）** | −32.3%（−16.19 GiB）*（実行時 −19.4%）* |
| **BFCL v3 Multi-Turn**（100 問 subset）| **+1 pt** | **−2 pt** | +3 pt |
| **Aider Polyglot pass@2**（48 課題 subset）| **−4.2 pt（相対 −5.1%）** | **−12.5 pt（相対 −15.4%）** | −18.8 pt（相対 −23.1%）|
| **Global-MMLU Lite**（800 問 subset）| **−4.6 pt（相対 −6.2%）** | **−11.3 pt（相対 −15.1%）** | −22.0 pt（相対 −29.6%）|
| **MGSM**（660 問 subset）| **+0.9 pt（相対 +1.0%）** | **−0.9 pt（相対 −1.0%）** | −15.5 pt（相対 −16.2%）|

> **計測条件の注記**: 上記はすべて **seed 固定のサブセット・単一試行** での計測です（BFCL 100 問、Aider 48 課題、Global-MMLU Lite 800 問、MGSM 660 問）。また、ベース `GSQ-RCO IQ3_XXS` の BFCL/Aider は **Modal A100-80GB**、本手法・`GSQ-RCO-Coder IQ1_M`・多言語・メモリ計測はローカルの **AMD Radeon Pro V620 32 GiB** で実行しています。詳細は [限界](#限界) と [`docs/dep/BENCHMARKS.ja.md`](docs/dep/BENCHMARKS.ja.md) をご覧ください。

---

## 本手法（Dynamic Expert Pool）とは？

MoE（Mixture-of-Experts）モデルは、層ごとに多数の専門家（エキスパート、Qwen3.8 では各層 512 個）を持ち、1 トークンごとにその中のごく一部（10 個）だけを使って推論します。それでも全エキスパートをメモリに載せると巨大になり、`GSQ-RCO IQ3_XXS` でも **50 GiB 超** となって 32 GiB GPU には収まりません。

従来の**静的ドメイン剪定**（例：`GSQ-RCO-Coder IQ1_M`）は、「コードやツール用途に使う半数だけを残して残りをモデルから永久に削除する」ことでメモリを減らします。その代わり、想定外の分野（多言語・一般知識など）を聞かれたときに必要な専門家がすでに失われており、大きく精度が落ちます（Global-MMLU Lite **−22.0 pt**、MGSM **−15.5 pt**）。

これに対し、Koo ら（Microsoft Research Asia / POSTECH）の **DEP**（[arXiv:2610.02951](https://arxiv.org/abs/2610.02951)）は「プロンプトの情報からリクエストごとに必要なエキスパート集合を動的に選ぶ」という方向性を示しました。オリジナルの DEP がログから学習した軽量予測器でマスクを生成するのに対し、**本手法**は追加学習なしで実現することを目指し、**全エキスパートの重みをディスク上に残したまま、モデル自身のルーター挙動を使って GPU 常駐メンバーをプロンプトごとに動的に入れ替えます**。

### 仕組み

```text
[事前準備（オフライン）]
  1. REAP でプロンプトに依存しない基礎セット「Core」を決めておく（重み自体は削除しない）

[推論時（リクエストごと）]
  2. プロンプトを下見（probe）
       └─ prefill 時のルーターの動きから、このプロンプト専用のエキスパート「Dynamic」を追加選出
  3. 本生成（prefill + decode）
       └─ GPU には「Core + Dynamic」だけを常駐させて回答を生成（例：512 中 256 のみ）
  4. ループ検知 & 自動リカバリ（任意）
       └─ ループに入ったら生成を止め、ループ中のルーターの動きから欠落している重要エキスパート
          （Super Expert 相当）を見積もって Dynamic を一部入れ替え、巻き戻して prefill からやり直す
```

1. **共通の土台（Core）を選出（事前準備）**  
   既存の静的剪定指標である **REAP**（[arXiv:2510.13999](https://arxiv.org/abs/2510.13999)）を用い、プロンプトの内容に依存せず広く使われる基礎エキスパート集合（**Core**）をあらかじめ決めておきます。
2. **プロンプト専用のエキスパート（Dynamic）を動的に追加選出**  
   リクエストを受け取ると、まずプロンプトを軽く読み込み、prefill 時のルーターの挙動から「このプロンプトで呼びたがっているエキスパート」を集計して、Core に追加する専用枠（**Dynamic**）を選出します（会話の続きで KV キャッシュの再利用が多い場合は再選出を省いてそのまま継続します）。
3. **Core + Dynamic で prefill + decode を実行**  
   選んだ **Core + Dynamic**（例：50% 設定なら Core 128 + Dynamic 128 = 256/512）だけを GPU に常駐させて回答を生成します。
4. **ループ発生時の自動リカバリ（オプション）**  
   MoE で極めて重要な少数のエキスパート（**Super Experts**、[arXiv:2507.23279](https://arxiv.org/abs/2507.23279)）を欠くと、反復や崩壊が起きやすいことが知られています。剪定によって生成ループに陥った場合、生成を止めてループ発生時のルーターの動きから不足している重要エキスパートを見積もり、Dynamic の一部を入れ替えて巻き戻し、prefill からやり直します。

具体的な CLI オプション、プラン JSON 形式、Stage-3 ループ検知器、streaming 対応の実装詳細は [`docs/dep/HOW_IT_WORKS.md`](docs/dep/HOW_IT_WORKS.md) を参照してください。

---

## ビルドと使い方

### 1. ソースからのビルド

ビルド手順は upstream Strata と同じで、追加の外部依存はありません（詳細：[`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md)、[`docs/AMD_HIP.md`](docs/AMD_HIP.md)）。**NVIDIA CUDA** および **AMD wave32 HIP（RDNA2/3/4）** の両方に対応しています：

```sh
# NVIDIA CUDA（Compute Capability は使用 GPU に合わせて指定：80=A100 / 86=RTX 30 / 89=RTX 40 / 120=RTX 50）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata -j8

# AMD ROCm wave32 HIP（gfx1030 / gfx1100 / gfx1201 など使用 GPU に合わせて指定）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_PLATFORM=amd -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build --target strata -j8
```

Docker / Podman 内でビルド・実行する場合：

- **NVIDIA CUDA**: ルートの [`Dockerfile`](Dockerfile) を利用できます（`docker build -t strata-dep:cuda --build-arg CUDA_ARCHITECTURES=86 .`）。
- **AMD ROCm**: [`Dockerfile.rocm`](Dockerfile.rocm) を利用できます：

```sh
# AMD ROCm コンテナビルド（HIP_ARCHITECTURES は使用 GPU に合わせて変更）
podman build -f Dockerfile.rocm -t strata-dep:rocm \
  --build-arg HIP_ARCHITECTURES=gfx1030 .

# コンテナ起動（strata.json の "exe" は "/usr/local/bin/strata" を指定）
podman run --rm -it --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --shm-size 4g --stop-timeout 120 -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro -v /path/to/packs:/packs:ro \
  -v /path/to/strata.json:/config/strata.json:ro \
  strata-dep:rocm \
  --engine strata --config /config/strata.json --dynamic-pool 50% \
  --offline --host 0.0.0.0 --port 8080
```

> **注意**: `./setup.sh` は既定で upstream の配布バイナリを取得する場合があります。本フォークの動的エキスパート剪定を使うには、必ずソースからビルドした `strata` バイナリ（または `Dockerfile` / `Dockerfile.rocm` イメージ）を使用してください。対応バックエンドは **NVIDIA CUDA**（A100-80GB でスモーク検証済み）および **AMD wave32 HIP（RDNA2/3/4）**（Radeon Pro V620 32 GiB でベンチマーク検証済み）で、wave64（`gfx906`）・SYCL・Metal は非対応です。NVIDIA CUDA 環境ではテンプレートの `"env"` から ROCm 専用変数を省き、`CUDA_VISIBLE_DEVICES` と `STRATA_REQUEST_LINES=1` のみ指定すれば動作します。

### 2. サーバー起動（`--dynamic-pool`）

upstream Strata の手順で `Qwen3.8-Flash-Next-GSQ-RCO-GGUF`（`IQ3_XXS`）の pack と `strata.json` を用意し（最小テンプレート：[`docs/dep/strata-dynamic-pool.example.json`](docs/dep/strata-dynamic-pool.example.json)、ホスト直接ビルド時は `"exe"` を `build/strata` へ変更）、`--dynamic-pool` オプションを付けて起動します。

```sh
# 50% プール（32 GiB GPU 推奨：合計 ~30.7 GiB）
python3 -m serve.server --engine strata --config strata.json --dynamic-pool 50%

# 37.5% プール（より省メモリ：合計 ~25.7 GiB）
python3 -m serve.server --engine strata --config strata.json --dynamic-pool 37.5%

# 独自のプラン JSON を使う場合
python3 -m serve.server --engine strata --config strata.json --dynamic-pool /path/to/plan.json
```

`strata.json` に `"dynamic_pool": "50%"` と書いておくこともできます。`--dynamic-pool` を指定すると、以下が一括で設定されます：
- 同梱の REAP プラン JSON（`bench/dep/assets/`）を GGUF ファイル名に自動調整してステージング
- 常駐モード（`--frozen-resident-ram`）とプリセットごとの推奨 `--expert-cache`（`50%`: `14000`、`37.5%`: `10000`；`auto` 指定時に自動適用）
- プロンプト条件付き選択（`--dep-select`, window `4096`, reuse 閾値 `0.5`）とループリカバリ（`--dep-recover`, 最大 3 回）
- 汎用 OpenAI クライアント向けデフォルトリカバリ有効化（`dep_recover_default: true`）

### 3. 利用時の TIPS

- **コーディングエージェント（`pi`, OpenCode 等）からの利用**: `--dynamic-pool` 起動時はクライアント側で専用フィールドを送らなくても、ハイブリッド streaming recovery（思考・通常文はリアルタイム配信、ツールコールとコードブロックは破損防止のため完了までバッファ）が自動で有効になります。オフにしたい場合は `strata.json` に `"dep_recover_default": false` を設定してください。
- **MTP / 並列実行の制約**: 単一 GPU・シリアル実行（`--parallel` / `--batch` なし）が前提です。MTP と併用する場合は `--spec >= 2` を指定してください（`DFlash2` や `STRATA_MTP_ROOM_MIN` は併用できません）。
- **低レベルフラグによる個別制御**: `--frozen-pool-plan` / `--dep-select-*` / `--dep-recover-*` を個別に組み合わせて実験したい場合は [`docs/dep/HOW_IT_WORKS.md`](docs/dep/HOW_IT_WORKS.md) を参照してください。

---

## ベンチマーク結果（Strata 実測：`GSQ-RCO IQ3_XXS` / `GSQ-RCO-Coder IQ1_M`）

> **計測条件**: すべてのベンチマークは seed 固定の**サブセット**・単一試行です：**BFCL v3 Multi-Turn**（100 タスク subset：4 カテゴリ × 25）、**Aider Polyglot**（48 課題 subset：6 言語 × 8）、**Global-MMLU Lite**（800 問 subset：8 言語 × 100）、**MGSM**（660 問 subset：11 言語 × 60）。ベース `GSQ-RCO IQ3_XXS` の BFCL/Aider は **Modal A100-80GB**、本手法・`GSQ-RCO-Coder IQ1_M` および多言語・メモリ計測はローカルの **AMD Radeon Pro V620 32 GiB**（シリアル・非ストリーミング）で実施しました。`qwen3.8-flash`（Experiential Labs）は Experiential Labs のホスト API を使用しています。

### メモリフットプリント比較（同手順・0.5 秒間隔サンプリング）

| モデル / 構成 | VRAM ピーク | 常駐 RAM | SSD expert | **計上合計** |
|---|---:|---:|---:|---:|
| `GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%`（Core 96 + Dynamic 96）| 22.16 GiB | 3.55 GiB | 0 | **25.71 GiB** |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 50%`（Core 128 + Dynamic 128）| 27.15 GiB | 3.55 GiB | 0 | **30.70 GiB** |
| `GSQ-RCO-Coder IQ1_M`（256 expert）| 29.85 GiB | 4.11 GiB* | 0 | **33.96 GiB***（実行時 **40.41 GiB**）|
| `GSQ-RCO IQ3_XXS`（512 expert、剪定なし）| 31.20 GiB | 15.95 GiB | 3.00 GiB | **50.15 GiB** |

*\*エンジン既定で実行した `GSQ-RCO-Coder IQ1_M` は貸し出し領域コピー 6.45 GiB を含む RAM 10.56 GiB（合計 40.41 GiB）を消費しました。モデル保持自体に不要なコピーのため、主表では差し引いた 33.96 GiB を併記しています。*

### 4 スイート総合スコア

| モデル / 構成 | BFCL v3 Multi-Turn（100 問 subset）| Aider Polyglot pass@2（48 課題 subset）| Global-MMLU Lite（800 問 subset）| MGSM（660 問 subset）|
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 47 | 39 | 595（74.4%）| 630（95.5%）|
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 48 | 37 | 558（69.8%）| 636（96.4%）|
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 45 | 33 | 505（63.1%）| 624（94.5%）|
| GSQ-RCO-Coder IQ1_M | 50 | 30 | 419（52.4%）| 528（80.0%）|
| qwen3.8-flash（Experiential Labs）| 47 | 41 | — | — |

- **ツール利用（BFCL 100 問 subset）**: ペア正確符号検定では `qwen3.8-flash`（Experiential Labs）と全モデル間に有意差なし（Dynamic Pool 50% `p=1.00`、Dynamic Pool 37.5% `p=0.87`、`GSQ-RCO-Coder IQ1_M` `p=0.72`）。
- **コーディング（Aider 48 課題 subset）**: `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` は pass@2 で `GSQ-RCO-Coder IQ1_M` を上回ります（`37/48` vs `30/48`、不一致 `7/0`、`p=0.016`）。ただし pass@1 は `14` vs `12`（`p=0.79`）と僅差です。
- **多言語知識・算数（Global-MMLU 800 問 / MGSM 660 問 subset）**: `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` は `GSQ-RCO-Coder IQ1_M` を Global-MMLU で **+17.4 pt**（`182/43`、`p<0.0001`）、MGSM で **+16.4 pt**（`117/9`、`p<0.0001`）引き離し、MGSM ではベース `GSQ-RCO IQ3_XXS`（`630`）と同等以上（`636`、`p=0.405`）を維持しています。

### トレードオフ：コールドな短文リクエストでのレイテンシ

コールド起動リクエストでは Dynamic プール切替時間（50% 設定の中央値で Global-MMLU `4.7 s`、MGSM `1.9 s`）が乗るため、1 問 1 答の超短文出力では遅くなります（長文生成や KV 再利用が効くマルチターン会話では相対的に薄まります）。

| リクエストあたりの中央値（秒）| Global-MMLU Lite（800 問 subset）| MGSM（660 問 subset）|
|---|---:|---:|
| GSQ-RCO IQ3_XXS | 1.0 | 5.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 5.9 | 6.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 5.0 | 6.0 |
| GSQ-RCO-Coder IQ1_M | 0.7 | 4.3 |

カテゴリ別・言語別スコア、ペア符号検定、メモリ詳細、サブセット構築手順は [`docs/dep/BENCHMARKS.ja.md`](docs/dep/BENCHMARKS.ja.md)（英語版: [`docs/dep/BENCHMARKS.md`](docs/dep/BENCHMARKS.md)）にあります。

---

## 限界

- **小規模サブセット・単一試行**: 実行間の分散や多重比較の補正は行っていません。
- **短文コールドリクエストの遅延と KV 再利用**: プラン切替が入るたびに数秒の切替コストが発生し、切替前の KV プレフィックスは無効化されます。
- **サービング制約**: recovery はシリアル実行経路を使い、明示指定時は forced tool choice・構造化 `response_format`・MCP・`stop` 指定を拒否します。`main` の streaming recovery ではツールコールとコードブロックを保護バッファしつつ、既出の思考・通常文は消去せず再生成トークンを追記する仕様です（ベンチマーク計測はすべてシリアル・非ストリーミングで実施）。
- **モデル間の条件差**: `GSQ-RCO-Coder IQ1_M` は別量子化（保持 expert あたり約 3.5 bit に対し `GSQ-RCO IQ3_XXS` は約 3.0 bit）であり、6.45 GiB の貸し出しコピーを除いた再測定は未実施です。またベース `GSQ-RCO IQ3_XXS` の BFCL/Aider は Modal A100-80GB で実行しています。
- **強剪定時の打ち切り増加**: `GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%` では Global-MMLU の 64 token 上限打ち切りが `98/800`（ベース `GSQ-RCO IQ3_XXS` `34`、50% 設定 `44`）へ増えています。
- **ハードウェア対象範囲**: 現在の実装は `Qwen3.8-Flash-Next`（48 層 × 512 expert、top-10）向けの **NVIDIA CUDA**（A100-80GB でスモーク検証済み）および **AMD wave32 HIP**（RDNA2/3/4、V620 32 GiB でベンチマーク検証済み）に対応しています。wave64（`gfx906`）・SYCL・Metal は非対応です。

既知の制約とエンジン側の注意点（全 11 項目）の詳細は [`docs/dep/LIMITATIONS.md`](docs/dep/LIMITATIONS.md) を参照してください。

---

## 再現と第三者検証

凍結問題セット、サニタイズ済みモデル応答・軌跡、タスク別スコア、0.5 秒メモリログ、プラン／プロファイル、再実行スクリプトはすべて [`bench/dep/`](bench/dep/) に同梱しています（ガイド：[`bench/dep/README.md`](bench/dep/README.md)）。

GPU なしで全スコア・言語別内訳・符号検定・メモリ集計・91 ファイルの SHA-256 を検証できます：

```sh
python3 bench/dep/scripts/verify_results.py
```

---

## 先行研究と参考文献

本実装は以下の先行研究・オープンソース成果物から大きな着想と基盤を得ています：

- **DEP**: Jabin Koo, Soheil Abbasloo, Sungjae Lee, Jungseul Ok, *Dynamic Expert Pruning for Multi-Agent Systems* (Microsoft Research Asia & POSTECH, 2026), [arXiv:2610.02951](https://arxiv.org/abs/2610.02951) — プロンプトに応じてリクエスト単位でエキスパート集合を動的選択する着想の原点。
- **REAP**: *REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression* (2025), [arXiv:2510.13999](https://arxiv.org/abs/2510.13999) — 事前選出する基礎エキスパート集合（Core）の順位付けに使用。
- **Super Experts**: Su et al., *Unveiling Super Experts in Mixture-of-Experts Large Language Models* (2025), [arXiv:2507.23279](https://arxiv.org/abs/2507.23279) — 少数の重要エキスパート欠落による反復・崩壊現象の知見が、ループ検知時の動的入替リカバリの着想源。
- **Strata**: [Niko1221/Strata](https://github.com/Niko1221/Strata) — 本フォークのベースとなる推論エンジン。
- **GSQ-RCO モデル群**: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) 公開の `Qwen3.8-Flash-Next-GSQ-RCO-GGUF` / `Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`。

---

## Upstream 帰属とライセンス

本リポジトリは [Niko1221/Strata](https://github.com/Niko1221/Strata) の [MIT License](LICENSE) フォークです。上流の元 README は [`README.ja.upstream.md`](README.ja.upstream.md) に保持しています（連絡先行は上流 GitHub ページへのリンクに置き換えています）。本手法の実装と測定結果はこのフォーク固有のものであり、上流 Strata についての主張ではありません。
