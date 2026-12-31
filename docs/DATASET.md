# 録画データセット（`dataset/`）

録画ごとに「HUDの生の読み取り値」と「評価モデルの結果」を分けて保存する。
評価関数の調整・候補手の判定・重みの学習を、動画を解析し直さずに何度でもやり直すための土台。

- 作成: `python dataset.py build data/*.mp4`（Windows 配布物では `run_dataset.bat` に録画をドラッグ＆ドロップ）
- 評価だけ作り直す: `python dataset.py reeval`（動画は不要。数秒）
- 一覧: `python dataset.py list`
- 対象は録画のみ。オーバーレイ（ライブ）の試合は保存しない
- `dataset/` は git の管理外。動画・スクリーンショット・プレイヤー名は含まない

Steam 録画の録画IDは、変換後の MP4 ではなく元の分割ファイル（映像）から作る（変換した MP4 の中身は PyAV の版で変わるため）。
バックグラウンド録画は録画中・Steam の削除で中身が変わるので、変わると別の録画として扱われる。試合を残すならクリップにしてから登録する。

## 原則

1. **重い処理は一度だけ**: 動画のデコードとOCRの結果を `obs.jsonl.gz` に保存する。評価はここから作り直せる
2. **生の観測と評価を分ける**: 評価モデルが変わったら `derived.csv.gz` / `events.jsonl` だけ作り直す
3. **人の付けたラベルは上書きしない**: `labels.json` は作成・削除・変更しない
4. **作り直しは厳密に一致する**: 保存した観測から評価し直した結果は、動画を解析しながら評価した結果と1tickずつ一致する（`build` が毎回確かめて `exact` と表示する）

## 構成

```
dataset/
  index.sqlite                  全試合の目録（meta から毎回作り直す）
  <録画ID>/                     録画ID = 動画の中身のハッシュ（名前を変えても同じ）
    recording.json              録画のメタ情報
    obs.jsonl.gz                生の観測（録画全体、2Hz、1行1tick）
    match01/                    実際にプレイされた試合ごと（連結動画なら複数）
      meta.json                 試合のメタ情報
      derived.csv.gz            評価の結果（1行1tick）
      events.jsonl              パネルのログ（撃破・プライオリティ・評価値の変動・立ち回り・録画者）
      labels.json               人が付けるラベル（任意・手書き）
      moves.jsonl               録画者の手の判定（好手・悪手・疑問手）
```

観測は録画全体で1ファイルにしている。評価コアは試合の切り替わりを時計から判定し、試合前の画面も
状態に影響するため、試合ごとに切り出すと作り直しが厳密に一致しなくなる。試合の範囲は `meta.json` の `ticks` に入る。

同じ録画でも、Windows と Linux では動画のデコード結果がわずかに違い、観測値（TAゲージの幅など）が一部の tick で変わる
（試合結果・得点・録画者スロットは一致することを確認済み）。`recording.json` に解析した環境（`platform` / `opencv`）が入る。
作り直しの一致は、同じ観測ファイルからの評価についての保証。

## バージョン（`version.py`）

| 値 | 変わったとき |
|---|---|
| `HUD_READER` | HUDの読み方を変えた → `build --force` で動画から作り直す（`build` は既定で同じ値の録画を飛ばす） |
| `EVAL_MODEL` | 評価モデルを変えた → `reeval`（`build` も、観測が最新なら評価だけ作り直す） |
| `DATASET_SCHEMA` | ファイル構成を変えた |

各ファイルに作成時の値が入る。古い評価は残さず置き換える。

## recording.json

`recording_id`、`source_name`（元のファイル名。Steam 録画は録画フォルダ名）、`source_kind`（`file` / `steam`）、`source_size`、`width` / `height` / `fps` / `duration_s`、
`hz`（2.0）、`ticks`、`hud_reader`、`eval_model`、`app`、`platform`、`opencv`、`observed_at`、`observe_s`（解析にかかった秒数）、`matches`（試合フォルダ名）。

## obs.jsonl.gz（生の観測）

1行が1tick（0.5秒）の JSON。`pipeline.observe()` の出力そのもので、`pipeline.evaluate()` にそのまま渡せる。
スロットの並びは常に 自1, 自2, 自3, 敵1, 敵2, 敵3。

| キー | 内容 |
|---|---|
| `n` / `video_s` | tick 番号（評価の時刻は `n / 2`）/ 動画上の位置（秒） |
| `dim` / `restored` | 録画者の暗転中か / 明るさを補正して読めたか |
| `self_hint` | 暗転中に見えた録画者スロットの手掛かり（0〜2） |
| `ap` | 6機のAP（0〜1、読めないときは null。読み込み時に NaN へ戻す） |
| `rb` | REBOOTING 表示 |
| `ta` | TAゲージの幅（0〜1） |
| `pri` | プライオリティ「！」の画素数 |
| `tgt` | 被ターゲット線の本数（暗転で読めないときは null） |
| `pa` / `pe` / `tm` | 自得点 / 敵得点 / 残り時間の OCR 文字列（補正前。読まなかったときは null） |
| `timer_all` | 時計を毎tick読んだか（データセットでは true。評価時にライブと同じ間隔へ間引く） |
| `feed` | 新しく出た右下の通知 `[種類, 色, 番号]`（`kill` / `priority`、色 0=紫 1=緑） |
| `engage` | ENGAGE 表示 |
| `own_colour` | 自チームの色の手掛かり（0=紫 1=緑） |
| `self_score` | 録画者の個人スコア（2tickに1回読む） |

予定: ロック中の敵の番号・距離、自機のAP数値、弾数（録画者の候補手の判定用）。追加したら `HUD_READER` を上げる。

## meta.json（試合）

`recording_id`、`match`、`match_no_in_video`、`match_len_s`（180 / 300）、`ticks`（[最初, 最後]）、
`start_s` / `end_s`（勝率が出始めた / 結果が確定した動画位置）、`seen_from_start`（開始25秒以内から見ているか）、
`score`（`own` / `enemy`）、`result`（`win` / `loss` / `draw` / `unfinished`）、`recorder_slot`（1〜3）、
`recorder_slot_from`（`pass1` = 1回目の評価で判明 / `labels` = labels.json / null = 不明）、
`score_drops`（得点の読み取りが下がった箇所。得点は減らないので、それ以前の読み取りの誤り）、
`score_values`（試合中に読んだ得点の値。重複検出用）、`own_colour`、`eval_model`、`hud_reader`、`app`、`derived_at`、`has_labels`。

評価は2パスで行う。ライブ表示は録画者が初めて撃破されるまで録画者の機体が分からないが、データセットでは
1回目で分かった機体（または `labels.json` の `recorder_slot`）を試合の最初から使って評価し直す。

## derived.csv.gz（評価の結果）

`n`、`video_s`、`match_no` に続いて `pipeline.LOG_COLS`（勝率 `p_win`、`eval`、`board`、得点、状態、立ち回りスコアなど）、
さらに `self_slot`、`final`、`ap_slot`（6機のAP、補正後）、`unit_v`（6機の価値）、`ta_left`（TA前）、`out_left`（戦線不在の残り秒数）、
`lock`（録画者のロック対象 `敵番号|距離m`。番号が読めなければ `|距離`、ロックなし・読めなければ空。HUD 読み取り 2 から）。データセット作成時だけ読む（Windows で1回約0.3秒かかるため、ライブ表示では読まない）。
6機分の値は `|` 区切り。

## labels.json（人が付けるラベル・任意）

形式は自由だが、次のキーを推奨する。

```json
{
  "result": "win",
  "recorder_slot": 2,
  "notes": "残1:10 敵2の撃破は実際は敵3",
  "fixes": [{"video_s": 95.0, "what": "score_enemy", "value": 499}],
  "moves": [{"video_s": 120.5, "verdict": "agree"}]
}
```

## moves.jsonl（録画者の手の判定）

1行1件。`video_s`（場面の動画位置）、`at_rem`（場面の残り時間）、`verdict`（好手 / 悪手 / 疑問手）、`type`（`back_down` など。
docs/EVALUATION.md 5.6）、`move`、`cand`（候補手。好手は null）、`dp`（勝率の変化）、`text`（パネルの1行）。
評価の作り直しで作り直される。人の判断（同意・不同意）は `labels.json` の `moves` に書く。

## index.sqlite

テーブル `matches`（1行1試合）。`result`、`score_own` / `score_enemy`、`match_len_s`、`recorder_slot`、
`seen_from_start`、`eval_model`、`hud_reader`、`has_labels`、`path`、`dup_of` などで絞り込める。
`dup_of` は同じ試合が別の録画にも入っているとき（最終得点が同じで、途中の得点の値も8割以上一致）、先に登録された方のパス。
学習には `dup_of is null` の試合だけを使う。

## 一括登録

`python dataset.py build <フォルダ>` は、フォルダの下の Steam 録画（続きのフォルダはまとめる）と動画ファイルをすべて登録する。
AC6 以外の Steam 録画と60秒未満の録画は飛ばす（`--min-seconds` で変更）。
3v3 以外の試合（1v1 など: 2・3番目の AP バーが出ず、得点が100に届かない）は試合として保存しない。
3v3 の試合が1つもなかった録画は、`recording.json` に `excluded` を付けて観測を消し、次からは解析しない。
手で外すときは `python dataset.py exclude <recording_id> --reason "..."`（戻すときは `build --force`）。1本が失敗しても残りを続け、最後に件数を出す。

```sql
select path, result from matches where match_len_s = 180 and seen_from_start = 1 and dup_of is null;
```

## 学習（learn.py）
```
python learn.py            # 試合単位の交差検証（1試合ずつ抜いて学習し、抜いた試合で採点）
python learn.py --save     # 全試合で学習し dataset/models/learned.json に保存
```
- 対象: 勝敗が付いた試合（`dup_of` 付きは除く）の、最終局面より前の tick。各試合の重みは長さによらず1。
- 勝率（win_calib）: `p = sigmoid(α × logit(v8 の勝率))`。係数は α ひとつで、v8 の勝率の強気/弱気だけを直す。
- 勝率（win）: v8 の勝率の3つの項（点差、局面 = 盤面＋立ち回り、ドリフト）の重みを学び直す。`p = sigmoid(1.6 × (a×点差 + b×局面 + c×ドリフト) / σ)`、σ は v8 と同じ。a=b=c=1 が v8 そのもので、そこへ寄せて学習する。
- 勝率（win_nosit）: 局面の項を除いたもの。win との差で「盤面評価が勝率の予測に効いているか」を確かめる。
- 盤面: 20秒後までの点差の変化（自 − 敵、残り20秒未満なら試合終了まで）を
  `c × v8 の盤面 + AP・撃破・ミリ・TA・プライオリティの差` で予測する（c 以外はリッジで 0 に寄せる）。
- 比較相手: v8 そのもの、点差だけのモデル、変化 0。差は試合単位のブートストラップで95%区間を出す。
- 負けが10試合未満のうちは、勝率の数値は参考にとどめる（出力にも注記が出る）。
- 学習結果はまだ表示に使わない。

## 狙う敵の選び方（actions.py）
```
python actions.py          # 試合単位の交差検証と、狙いの評価
```
- 録画者が生きていてロック対象の番号が読めた tick を「手」とする。候補は、その時点で REBOOTING でない敵。
  ロックの番号（01〜03）は HUD の敵バーの並び順と一致する（ロック対象が REBOOTING だったのは 31/8312 tick）。
- 手の価値は `learn.py` の盤面モデルに「狙った敵の特徴」（AP、TA の有無、ミリ、プライオリティ、機体の価値）の項を足して求める。
- その項が、見ていない試合で盤面モデル単独より誤差を下げない間は、狙いの助言には使わない（出力に注記が出る）。
- 録画者は近くの敵や見えている敵をロックするため、この比較には交絡が残る。振り返りの参考値として扱う。

## 20秒先読み（search.py）
```
python search.py           # 試合単位の交差検証と、先読みによる狙いの評価
```
- 6機それぞれを1秒刻みのマルコフ連鎖で表す。状態は、AP帯4つ（満タン〜25%未満）、ミリ、TA、REBOOTING。
  遷移は、自軍か敵か、録画者がロックしているか、人数の有利不利で分けてデータから数える。
- REBOOTING に入るたびに、相手チームへ撃破点（観測した中央値）が入る。機体ごとに独立とみなし、20秒後の点差の分布を正確に計算する（乱数なし）。
- 先読みが盤面モデルより20秒後の点差をよく当てられない間は、狙いの助言には使わない（出力に注記が出る）。

## 狙いを結果で測る（outcome.py）
```
python outcome.py [--horizon 10]   # 試合単位の交差検証と、狙いの評価
```
- 20秒後の点差の代わりに、短い結果を予測する。「候補の敵が H 秒以内に落ちたか」（候補ごと）と「録画者が H 秒間落ちなかったか」（手ごと）。
- 撃破のモデルには「ロックしたこと × 敵の状態」の項を入れ、録画者のロックがどの敵に効くかを学ぶ。比べる相手は、この項のないモデル。
- 手の価値は、ロックで増える撃破確率 × 撃破点（116）とする。
- 39試合（10秒）の結果: 撃破の予測はわずかに良くなる（log loss −0.0013、95%区間 [−0.0028, −0.0000]）。ただし3分戦・5分戦それぞれでは区間が0をまたぐ。
  生存の予測の改善はほぼロック距離によるもので、狙う敵の種類だけでは有意でない。
- 録画者自身がミリ・TA の場面や、ミリの敵が画面外にいる場面も「ミリを狙え」になりやすい（敵が見えているかを HUD から取れていないため）。そのため表示には使わない。
