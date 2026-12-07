# DEP ベンチマーク結果

**実務者レポート、2026年12月6日。** 小規模・単一試行の測定です。把握している弱点はすべて [LIMITATIONS.md](LIMITATIONS.md) に記載しています。生データとタスク単位の出力は [`bench/dep/results/`](../../bench/dep/results/) に含めています（サニタイズに関する注記は後述）。

## 評価サブセットと実行条件

報告する全ベンチマークは seed を固定した**サブセット**で、各アーム単一試行です。

| スイート | 評価したサブセット |
|---|---:|
| BFCL v3 Multi-Turn | 100 タスク: 4 カテゴリそれぞれ25件 |
| Aider Polyglot | 48 課題: C++、Go、Java、JavaScript、Python、Rust 各8件 |
| Global-MMLU Lite | 800 問: 8 言語それぞれ100問 |
| MGSM | 660 問: 11 言語それぞれ60問 |

未 pruning の BFCL/Aider モデルアームは **Modal A100-80GB** で実行しました。DEP/Coder モデルアームと多言語実行は、ローカルの **AMD Radeon Pro V620 32 GiB** で実行しました。ホスト版参照は Experiential Labs のホスト API（`qwen3.8-flash`）を使用しました。ローカル実行はすべてシリアル・非ストリーミングです。実行条件は同一ではありません。

## アームと成果物

| モデル / 構成 | 成果物と expert 方針 |
|---|---|
| `GSQ-RCO IQ3_XXS` | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、`IQ3_XXS`、層あたり全 512 expert（DEP なし）。revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09` |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 50%` | 同じ `IQ3_XXS` revision。Core 128 + Dynamic 128 = 層あたり 256 expert。`reap_k256_c128.json` |
| `GSQ-RCO IQ3_XXS + Dynamic Pool 37.5%` | 同じ `IQ3_XXS` revision。Core 96 + Dynamic 96 = 層あたり 192 expert。`reap_k192.json` |
| `GSQ-RCO-Coder IQ1_M` | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)、`IQ1_M`、層あたり 256 expert（コード・ツール向けに恒久削減された公式派生版）。revision `bba88856f8c3c0c9e40e45f82d05e228b814ac43` |
| `qwen3.8-flash`（Experiential Labs）| Experiential Labs のホスト API（`qwen3.8-flash`）。provider 側のモデル revision とサービング詳細は本レポートでは入手できていません |

IQ3_XXS ファイルは約3 bit/parameter、expert 1個あたり実測1.67 MiBです。公開済み Coder 成果物は別の量子化です。モデルカードによれば、コード、エージェント的ツール利用、視覚に向けた RCO expert 削除で、対象外の劣化は許容コストとされています。保持 expert は約3.5 bit/parameter（実測1.95 MiB/expert）です。そのため Coder は保持 expert あたりの bit 数が多くなります。比較軸はフットプリントなので量子化を揃えていません。DEP plan は REAP 由来の順序、Coder の公開選択は RCO に基づきます。

記録上のエンジンイメージは `localhost/strata-dep:q38-thinking-recover`、image ID `2058ee4d06cb` で、Phase 19 の実行記録によれば fork commit `b22e70429` からビルドされています。シリアル native engine で `--prefill auto:16384 --spec 4 --spec-min-p 0.5 --mtp --kv int8 --kv-resident 65536 --max-context 131072 --pool-workers 11` を使用しました。DEP アームには選択 window `4096`、再利用閾値 `0.5`、対応する frozen plan、recovery、有効 retry 上限 `3` を追加しました。`--expert-cache` は DEP 50%、Coder、未 pruning で `14000`、DEP 37.5% で `10000` です。このイメージは public-release ブランチより前のものです。同じバイナリでなければ、この checkout からの再ビルドは完全一致しません。

## メモリ計上

フットプリントは **VRAM ピーク + 常駐 RAM ピーク + SSD から読む expert**です。dense weights、shared experts、int8 KV cache（131,072 セル中65,536セルは常駐し、残りは RAM に退避）、MTP draft layer、作業バッファを含みます。n-gram table と OS page cache は除外しています。VRAM（`mem_info_vram_used`、アイドル時の基準値を差し引く）とコンテナ cgroup の anonymous + shmem RAM を0.5秒間隔で測定し、アイドル、短いリクエスト40件、96,472トークンのリクエスト1件を実行しました。GPU は32 GiBです。個別成分のピークを足すため、異なるサンプル時刻の最大値が合算される場合があります。

| モデル / 構成 | VRAM ピーク | 表で計上した RAM ピーク | SSD expert | **計上合計** |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 22.16 GiB | 3.55 GiB | 0 | **25.71 GiB** |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 27.15 GiB | 3.55 GiB | 0 | **30.70 GiB** |
| GSQ-RCO-Coder IQ1_M | 29.85 GiB | 4.11 GiB* | 0 | **33.96 GiB*** |
| GSQ-RCO IQ3_XXS | 31.20 GiB | 15.95 GiB | 3.00 GiB | **50.15 GiB** |

*エンジンの既定設定で実行した Coder は、RAM 常駐10.56 GiBでした。`29.85 + 10.56 = 40.41 GiB`です。そのうち6.45 GiBは、プロンプト経路の「貸し出し領域」用に自動サイズ決定されるコピーです。保持された12,288 expert はすべて VRAM cache にあるため、モデル保持に必要なコピーではありません。主表ではこのコピーを差し引きます（`10.56 − 6.45 = 4.11 GiB`）。コピーなしでの再測定や、長いプロンプト速度への影響測定はありません。DEP には frozen-pool serving mode の副作用として同コピーがありません。手法上のメモリ優位とは計上していません。未 pruning の11.9 GiB RAM expert copy は実際の expert tier のため計上します。DEP の RAM 3.55 GiB のうち1.55 GiBは KV spill、約0.3 GiBは token embedding の map、約1.7 GiBは内訳未特定です。どのアームもアイドル、短いリクエスト、長いリクエストの間でピーク増加は0.1 GiB以内でした。

アーム別の raw 測定: [未 pruning](../../bench/dep/results/memory/unpruned/memory.json)、[DEP 50%](../../bench/dep/results/memory/dep50/memory.json)、[DEP 37.5%](../../bench/dep/results/memory/dep375/memory.json)、[Coder](../../bench/dep/results/memory/coder/memory.json)、[圧縮済み0.5秒サンプル](../../bench/dep/results/memory/)、[メモリ表](../../bench/dep/results/memory/memory_table.md)。

## BFCL v3 Multi-Turn — 100 タスク subset

BFCL は複数ターンにまたがるツール利用の代理指標です。ターミナルやソフトウェアエンジニアリング agent のベンチマークではありません。合計点は100タスク中、カテゴリは各25タスク中の正解数です。

| モデル / 構成 | 合計 | Base | 関数不足 | 引数不足 | 長文脈 | decode tok/s 中央値 |
|---|---:|---:|---:|---:|---:|---:|
| qwen3.8-flash（Experiential Labs）| 47 | 13 | 9 | 12 | 13 | — |
| GSQ-RCO IQ3_XXS（**Modal A100-80GB**）| 47 | 12 | 8 | 10 | 17 | 95.3 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 48 | 17 | 8 | 7 | 16 | 64.4 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 45 | 15 | 6 | 9 | 15 | 66.8 |
| GSQ-RCO-Coder IQ1_M | 50 | 15 | 9 | 8 | 18 | 72.2 |

ペア両側正確符号検定（A のみ / B のみの不一致数）では、ホスト版参照との差はどのアームでも検出できません。DEP 50% `15/14`、`p=1.0000`。DEP 37.5% `17/19`、`p=0.8679`。Coder `17/14`、`p=0.7201`。DEP 50% 対 Coder は `13/15`、`p=0.8506`です。このスライスではアーム間に差は検出できず、名目上 Coder が最高点です。pruning した全アームの引数不足カテゴリは7–9/25、未 pruning は10–12/25です。カテゴリごと25例では不確実です。未 pruning IQ3_XXS 対ホスト版参照は `12/12`、`p=1.0000` です。

リクエスト応答と receipt、公式 scorer 形式のモデル軌跡、統合スコアは [`results/bfcl/`](../../bench/dep/results/bfcl/) にあります。[未 pruning](../../bench/dep/results/bfcl/unpruned/)、[DEP 50%](../../bench/dep/results/bfcl/dep50/)、[DEP 37.5%](../../bench/dep/results/bfcl/dep375/)、[Coder](../../bench/dep/results/bfcl/coder/)、[ホスト版参照](../../bench/dep/results/bfcl/hosted_ref/)。

## Aider Polyglot — 48 課題 subset

C++、Go、Java、JavaScript、Python、Rust を各8課題使用しました。ハーネスは `diff` 形式、2回試行、thinking `xhigh`、`max_tokens=32768`、`max_context=131072`、temperature 1、seed 0 です。`pass@2` は2回のどちらかが通れば成功とします。

| モデル / 構成 | pass@2 | pass@1 | C++ | Go | Java | JavaScript | Python | Rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3.8-flash（Experiential Labs）| 41/48 | 20 | 7/8 | 7/8 | 6/8 | 8/8 | 7/8 | 6/8 |
| GSQ-RCO IQ3_XXS（**Modal A100-80GB**）| 39/48 | 11 | 8/8 | 7/8 | 5/8 | 7/8 | 7/8 | 5/8 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 37/48 | 14 | 7/8 | 7/8 | 5/8 | 7/8 | 8/8 | 3/8 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 33/48 | 11 | 5/8 | 5/8 | 3/8 | 8/8 | 7/8 | 5/8 |
| GSQ-RCO-Coder IQ1_M | 30/48 | 12 | 6/8 | 3/8 | 5/8 | 7/8 | 7/8 | 2/8 |

pass@2 のペア比較（A のみ / B のみ、不一致数、正確両側符号検定）:

| 比較 | A のみ / B のみ | p |
|---|---:|---:|
| DEP 50% 対 Coder | 7 / 0 | 0.0156 |
| DEP 37.5% 対 Coder | 7 / 4 | 0.5488 |
| DEP 37.5% 対 DEP 50% | 3 / 7 | 0.3438 |
| DEP 50% 対未 pruning | 1 / 3 | 0.6250 |
| DEP 37.5% 対未 pruning | 3 / 9 | 0.1460 |
| Coder 対未 pruning | 1 / 10 | 0.0117 |

DEP 50% 対 Coder の pass@2 差は7課題に基づきます。pass@1 は14対12（不一致8対6、`p=0.7905`）です。差が現れるのは2回目の試行後、モデルが失敗テストの出力を見た後だけです。37.5% の DEP は33対30で有意差がなく、計上メモリは約8 GiB少ない結果です。この測定では、テストフィードバックから修正する力の差と、全般的なコーディング能力の差を分離していません。ローカルの未 pruning アームにも pass@1 から pass@2 で11から39へ増えるパターンがあります。

アームごとの raw 記録: [課題ごとの結果](../../bench/dep/results/aider/) およびサニタイズした[リクエスト journal と会話履歴](../../bench/dep/results/aider/)。ローカルのリクエスト journal は正確な request body ではなく message hash を記録しています。付属の会話履歴は課題会話の記録であり、HTTP message のバイト単位の復元ではありません。ホスト版参照の request には取得済み message body が含まれます。pass score は課題ごとの `tests_outcomes` から算出します。

## 多言語 — Global-MMLU Lite と MGSM

4アームとも同じマシンでローカル実行しました。非 thinking、temperature 0。出力上限は多肢選択が64 token、MGSM が768 tokenです。各言語に同じ問題を使用しました。

| モデル / 構成 | Global-MMLU Lite（800 問 subset）| 文化依存（400）| 文化非依存（400）| MGSM（660 問 subset）|
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 595（74.4%）| 273 | 322 | 630（95.5%）|
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 558（69.8%）| 250 | 308 | 636（96.4%）|
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 505（63.1%）| 227 | 278 | 624（94.5%）|
| GSQ-RCO-Coder IQ1_M | 419（52.4%）| 188 | 231 | 528（80.0%）|

Global-MMLU Lite 言語別正解数（各100問）:

| モデル / 構成 | en | ja | zh | ko | ar | hi | bn | sw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 85 | 74 | 74 | 73 | 76 | 69 | 74 | 70 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 83 | 70 | 72 | 70 | 72 | 63 | 71 | 57 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 82 | 68 | 67 | 58 | 72 | 51 | 58 | 49 |
| GSQ-RCO-Coder IQ1_M | 67 | 51 | 65 | 52 | 54 | 50 | 49 | 31 |

MGSM 言語別正解数（各60問）:

| モデル / 構成 | en | de | es | fr | ru | zh | ja | th | bn | sw | te |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 60 | 60 | 59 | 59 | 55 | 58 | 59 | 57 | 54 | 57 | 52 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 60 | 60 | 58 | 59 | 57 | 58 | 57 | 58 | 54 | 57 | 58 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 58 | 59 | 59 | 57 | 59 | 59 | 56 | 59 | 55 | 51 | 52 |
| GSQ-RCO-Coder IQ1_M | 59 | 56 | 59 | 56 | 56 | 57 | 48 | 53 | 41 | 7 | 36 |

次のペア両側正確符号検定は A のみ / B のみの正解数に基づき、多重比較補正はしていません。

| 比較 | Global-MMLU Lite | MGSM |
|---|---:|---:|
| DEP 50% 対 GSQ-RCO-Coder IQ1_M | 182 / 43、`p<0.0001` | 117 / 9、`p<0.0001` |
| DEP 37.5% 対 GSQ-RCO-Coder IQ1_M | 160 / 74、`p<0.0001` | 107 / 11、`p<0.0001` |
| DEP 50% 対 GSQ-RCO IQ3_XXS | 8 / 45、`p<0.0001` | 21 / 15、`p=0.4050` |
| DEP 37.5% 対 GSQ-RCO IQ3_XXS | 18 / 108、`p<0.0001` | 18 / 24、`p=0.4408` |
| GSQ-RCO-Coder IQ1_M 対 GSQ-RCO IQ3_XXS | 38 / 214、`p<0.0001` | 9 / 111、`p<0.0001` |

`GSQ-RCO-Coder IQ1_M` は一般・多言語問題で低く、Global-MMLU Lite の英語も85対67です。MGSM のスワヒリ語（7/60）、テルグ語（36/60）、ベンガル語（41/60）も低くなっています。`GSQ-RCO-Coder` モデルカードが説明するコード・ツール特化方針と整合する結果であり、予想外の欠陥として扱っていません。DEP は MGSM ではベース `GSQ-RCO IQ3_XXS` に近い一方、無損失ではありません。Global-MMLU Lite は DEP 50% で4.6ポイント、37.5% で11ポイント低く、差はスワヒリ語、ヒンディー語、韓国語で特に大きくなっています。損失は文化ラベルの両グループにあります。

**指示追従による打ち切り。** 多肢選択の回答が推論を始め、文字を出す前に64 token上限に達した場合、不正解として数えています。上限に達した回答は1件も正解ではありません。Global-MMLU Lite の打ち切り数は未 pruning 34、DEP 50% 44、DEP 37.5% 98、Coder 34です。MGSM の768 token上限では、それぞれ26、15、14、82件です。仮に DEP 37.5% の打ち切り回答がすべて正解なら603点、未 pruning の上限は629点です。これは上限評価であり、再採点ではありません。recovery は反復ループ検出器で、この失敗に対処する設計ではありません。DEP 50% の多言語実行では全リクエストがエンジン内でちょうど2パス（probe + answer）だったため、recovery による再生成はありませんでした。もう一方の DEP 実行では確認していません。

## リクエスト遅延

1件ごとの raw 出力から計算したリクエスト時間の中央値（Global-MMLU Lite は出力約2 token、MGSM は約280 token）:

| モデル / 構成 | Global-MMLU Lite | MGSM |
|---|---:|---:|
| GSQ-RCO IQ3_XXS | 1.0秒 | 5.4秒 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 50% | 5.9秒 | 6.4秒 |
| GSQ-RCO IQ3_XXS + Dynamic Pool 37.5% | 5.0秒 | 6.0秒 |
| GSQ-RCO-Coder IQ1_M | 0.7秒 | 4.3秒 |

DEP 50% の1,460リクエスト分のエンジンログでは、毎回の probe は約0.5秒で、その後にプール切替があります。切替時間の中央値は Global-MMLU Lite で4.7秒、MGSM で1.9秒、変更 slot 数との相関は0.88でした。長い推論では選択オーバーヘッドは小さくなります。別量子化・DEP 37.5% の Phase 17 Aider 実行では probe + scoring + switch が wall time の1.9%でしたが、本レポートの Aider では同様に計算していません。全ローカルモデルアームで MTP speculative decoding を有効にしました。

## サブセットの構成と checksum

- **BFCL v3 Multi-Turn、100 タスク:** `slice10.json` は40件（各カテゴリ10件、seed 18、SHA-256 `85efbcfc3cd9dacd91ecda8a5c073f147963c8028b34e07b65c4cd02d89c486a`）。`slice15_ext.json` は60件（各カテゴリ15件、seed 1802、SHA-256 `13431320c357ecd8c6eba252aac942ed29f2cf132c49230148687ff4f2acdca4`）。2スライスは互いに、また4件の smoke 用スライスとも重複しません。統合した `slice100.json` の SHA-256 は `81a78d007457517573ec1c5b507d9847e4fa62f607fea3b6a8a4b0b61b3c027b` です。採点は公式 BFCL multi-turn checker を使い、軌跡ごとに tool namespace を分離しました。sampling: temperature 1、top-p 0.95、top-k 20、`max_tokens=4096`、thinking `xhigh`。
- **Aider Polyglot、48課題:** `aider_polyglot_48.txt` は各言語8件、SHA-256 `0ce8391d9519ba7c8fe9e3a5c7a9b05c4f4fbff875b3a2486ce2e66871a2927e`。`random.Random(17)` で練習課題から抽出し、言語内でソートしました。ハーネスは `aider-benchmark`、`diff`、2試行、thinking `xhigh`、temperature 1、`max_tokens=32768`、client timeout 3,600秒、seed 0です。
- **Global-MMLU Lite、800問:** Apache-2.0 の `CohereLabs/Global-MMLU-Lite` test split。400件から100 ID（文化依存50 + 文化非依存50、seed 20261205）を選び、8言語で同じ ID を使用しました。`zh` と `ko` の一部は同じ `sample_id` に別の問題文がありました（400中7件と5件）。言語間で正解文字が異なる8 IDを抽出前に除外しています。task file SHA-256: `57d3d4727cae679812a26438ce6b5ee6e74ca8949adc8f9cdee0ca9cd43fcfed`。
- **MGSM、660問:** CC BY-SA 4.0 の MGSM-Rev2。seed 20261206 で項目 index を60件選び、11言語すべてで同じ項目を使用しました。内部開発用セットで使用した項目は除外しています。task file SHA-256: `06de920315958d4a92bc10f864825f2ec900ebf5cc7c502c8407e5ac5b498a0f`。
- seed、出典説明、sample ID/index、task file hash を含む多言語 manifest の SHA-256 は `8a5427cf0be701eb8e84916ad5dc1f2034dda88070d543e743da94a66817dace` です。task file は [`bench/dep/tasks/`](../../bench/dep/tasks/) にあり、[`bench/dep/assets/SHA256SUMS.txt`](../../bench/dep/assets/SHA256SUMS.txt) には入力と asset の hash があります。
- この規模にした理由は時間と計算資源が限られていたためで、十分な規模だからではありません。

## Raw data 索引

各アームの結果ディレクトリにサニタイズした記録、タスク単位スコア、summary があります。BFCL には公式 scorer で使えるモデル軌跡 JSON も含みます。Aider には課題ごとの結果と応答 journal を含み、利用可能な会話履歴も付属します。多言語 raw file はプロンプト、回答、採点項目、usage を含みます。メモリディレクトリには `memory.json` summary に加え、圧縮済み 0.5 秒間隔サンプリングログ（`samples.jsonl.gz`）を同梱しています。

| ベンチマーク | package |
|---|---|
| BFCL 5アーム | [`results/bfcl/`](../../bench/dep/results/bfcl/) — `score.json`, `summary.json`, `responses.jsonl.gz`, `result/*_result.json` |
| Aider 5アーム | [`results/aider/`](../../bench/dep/results/aider/) — `exercise_results.json`, `requests.jsonl.gz`, `conversation_history.jsonl.gz` |
| 多言語4アーム | [`results/multilingual/`](../../bench/dep/results/multilingual/) — `summary.json`, `gmmlu_results.jsonl.gz`, `mgsm_results.jsonl.gz` |
| メモリ4アーム | [`results/memory/`](../../bench/dep/results/memory/) — アームごとの `memory.json`、圧縮 `samples.jsonl.gz` trace、`memory_table.md` |

以前の内部用で簡単な事実だけを試した多言語 probe（`probe_ml` / `confirm_r3c`）は意図的に含めていません。
