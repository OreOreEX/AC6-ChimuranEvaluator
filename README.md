# AC6-ChimuranEvaluator

ARMORED CORE VI の 3v3 チーム戦を、プレイヤー視点の録画またはライブ画面の HUD から解析し、
**勝率**と、得点に依存しない戦況の**評価値**、ミリ残しなどの**立ち回り**を表示するツールです。

**現在のバージョン: v0.1.0（プロトタイプ）**。評価関数（評価モデル）は別に版数を持ち、現行は v8 です。

> [!WARNING]
> 実験段階のプロトタイプです。仕様・評価値は予告なく変わります。
> 動作保証は致しません。

- 評価モデルの設計書（現行 v8）: [docs/EVALUATION.md](docs/EVALUATION.md)
- 負荷対策・オーバーレイモードの設計: [docs/CPU_OPTIMIZATION.md](docs/CPU_OPTIMIZATION.md)

## できること

| 表示 | 内容 |
|---|---|
| 勝率 | 得点差・残り時間・評価値から計算。時間切れは得点で確定（同点は引き分け＝50%） |
| 評価値 | 自チーム視点・点数換算（1撃破 ≒ 109点）で、**得点を含まない**盤面評価 |
| バナー | `スコア勝ち/同点/負け・評価値有利/互角/不利`。得点と戦況が食い違う局面を強調 |
| 6機の状態 | AP、TA / TA後、ミリ、`REBOOT 残り秒数`、復帰中、プライオリティ（！）、録画者（録） |
| 警告 | `▲ 自/敵: N機がミリ残り`、`プライオリティ撃破が必須` |
| ログ | 撃破、プライオリティ更新、ミリ残し開始、戦線復帰 |
| 詳細表示（任意） | 評価値の増減とその要因、立ち回りスコア、プレイヤー別の検討用データ、解析時間 |

- 解析は 2Hz（0.5秒ごと）で、過去と現在のフレームだけを使う因果的な計算です。録画でもライブでも同じ結果になります。
- 3:00 / 5:00 の試合、複数試合を連結した動画（試合ごとにリセット）に対応しています。
- 録画者が REBOOT 中の暗転は、白い得点数字の明るさから補正して読み取ります。
- 詳細表示では、録画者の手を「好手・悪手・疑問手」で判定し、候補手と勝率の変化を出します（例: `悪手: 残1:26 復帰から8秒で再び撃破（勝率-27%、候補: 復帰直後は味方と合流してから交戦）`）。判定の一覧は [docs/EVALUATION.md](docs/EVALUATION.md) の 5.6。

## 前提

- 解像度 1920x1080（16:9）、プレイヤー視点、自チームが左パネルの HUD
- HUD の座標は固定です。他の解像度・HUD 配置には対応していません
- Python 3.12 推奨（Windows 配布物は `uv` で 3.12 を自動セットアップ）

## 使い方

### セットアップ
```bash
uv venv
uv pip install -r win/requirements.txt
```

### 録画の振り返り（`realtime.py`）
```bash
python realtime.py                    # 起動後にメニュー「ファイル → 動画を開く…」(Ctrl+O)
python realtime.py match.mp4          # 指定した録画を開いて再生
python realtime.py match.mp4 --detail # 詳細表示をオンにして起動
python realtime_qt.py match.mp4       # Qt（PySide6）版。オプションは realtime.py と同じ（要 pip install PySide6-Essentials）
python realtime.py match.mp4 --advice # 録画者の手（実験版）をオンにして起動（要 advisor.py fit）
python realtime.py 0 --live           # キャプチャデバイス（OBS 仮想カメラ等）を入力
```

| 操作 | キー / メニュー |
|---|---|
| 再生 / 一時停止 | Space、映像クリック |
| 10秒戻る / 進む | ← → （j / l） |
| シーク | 再生バーをクリック / ドラッグ |
| 音量 / ミュート | ↑ ↓、M、再生バー右端のスライダー |
| 詳細表示の切替 | D、「表示 → 詳細表示」 |
| 録画者の手（実験版）の切替 | A、「表示 → 録画者の手」。`--advice` で最初からオン |
| 別の動画を開く | Ctrl+O |
| 終了 | Q / Esc |

### Qt 版（realtime_qt.py、試作）
- 解析・再生・音声・コマンドラインは Tkinter 版（realtime.py）と共通で、画面だけ PySide6 にしたもの。Tkinter 版はそのまま残している。
- ダークテーマ、高 DPI で文字がにじまない、動画とパネル・パネルの左右の列の境界をドラッグして幅を変えられる、ログはスクロールと文字の選択ができる。
- Windows: `run_qt.bat [録画]`（初回に PySide6 を入れるため約100MB）。テスト: `python tests/qt_ui_test.py <録画> <出力先>`

- シーク後は解析済みの区間を再利用します。20秒を超えて先へ飛ぶと、その地点から解析し直します（パネルに「途中解析」と表示）。
- 主なオプション: `--self-slot N`（録画者のスロット、既定は自動判定）、`--no-audio`、`--no-player-stats`。
- パネルのログは `logs/<入力名>_<日時>.txt` にも保存されます（`--textlog none` で無効）。

### ライブ / 配信（`overlay_server.py`）

映像は描画せず、評価データだけをブラウザ（またはゲーム画面の上）へ出す軽量モードです。

```bash
python overlay_server.py              # 前回の入力で起動（初回はモニター1）
python overlay_server.py --window armoredcore6.exe   # AC6 のウィンドウだけを取り込む（Windows）
python overlay_server.py --window armoredcore6.exe --hud   # さらにゲーム画面の上に勝率・評価値を表示
python overlay_server.py --screen 2   # モニター2を取り込む
python overlay_server.py --camera 0   # OBS 仮想カメラ / キャプチャボード
python overlay_server.py --video match.mp4 --start 40   # 録画を実時間で流してテスト
```

| URL | 用途 |
|---|---|
| `http://127.0.0.1:8765/` | 設定ページ。ウィンドウ / モニター / カメラを選んで解析を止めずに切り替え、ゲーム画面上の表示を設定（どちらも保存） |
| `/bar` | 勝率・評価値バー（OBS ブラウザソース 640x80、背景透過。`?box=0` で下地も消す） |
| `/panel` | サイドパネル（400x720）。`?transparent=1` で背景透過、`?detail=1` で詳細表示 |
| `/state`, `/events` | 最新状態の JSON / SSE ストリーム |

**ウィンドウ指定の取り込み（Windows）**
- Windows Graphics Capture（OBS の「ウィンドウキャプチャ」と同じ仕組み）で、選んだアプリの画面だけを読みます。上に別のウィンドウが重なっても、別のモニターへ移動しても読めます。
- 次回起動時は実行ファイル名で探し直し、ゲームを再起動しても自動でつなぎ直します。
- 最小化中は取り込めません。

**ゲーム画面の上に表示（Windows、`--hud` または設定ページ）**
- 勝率バーと評価値だけを、ゲームの上に小さく重ねます。クリックはゲームにそのまま届き、フォーカスも奪いません。
- 位置（スコアバーの上 / タイマーの下 / 左上 / 右上）、大きさ、不透明度、「ゲームが前面のときだけ表示」を設定ページで変えられます。
- ゲームの表示モードは「ボーダーレス」か「ウィンドウ」にしてください（排他フルスクリーンの上には表示できません）。
- この表示は画面取り込みに映りません（Windows 10 2004 以降）。モニター取り込みでも解析を邪魔せず、OBS にも映らないので、配信には `/bar` を使ってください。

**表示（ブラウザ / OBS）**
- 背景透過が効くのは OBS のブラウザソース上だけです（普通のブラウザのウィンドウは透けません）。
- 設定系 API はループバックからのみ受け付けます。`--host 0.0.0.0` で LAN に公開しても、他の PC から画面サムネイルは見えません。

### Steam 録画

Steam のゲーム録画（「録画とスクリーンショット」に入るバックグラウンド録画・クリップ）は、MP4 に書き出さずにそのまま開けます。

- 録画プレイヤー: 「ファイル > Steam 録画を開く…」で録画のフォルダ（`bg_…` / `clip_…`）を選ぶ。「動画を開く…」で `session.mpd` を選んでも開けます
- コマンド: `python realtime.py <録画フォルダ>`、`python overlay_server.py --video <録画フォルダ>`、`python dataset.py build <録画フォルダ>`
- 保存場所は既定で `C:\Program Files (x86)\Steam\userdata\<ID>\gamerecordings\`（Steam の「設定 > ゲーム録画」で変えている場合はそちら）
- 初回だけ、分割されたファイルを再エンコードせずに 1 本の MP4 へまとめます（数秒〜数十秒、`steam_cache/` に録画と同程度の容量）。2 回目からはそれを使います
- `gamerecordings` などの上位フォルダを選ぶと、中で一番新しい AC6 の録画を開きます
- バックグラウンド録画は Steam が古い部分から消していくので、残したい試合はクリップにしておくのがおすすめです

### 録画データセット（`dataset.py`）

録画ごとに、HUD の生の読み取り値と評価の結果を `dataset/` に保存します（評価関数の調整や学習用）。
評価関数を変えても、動画を解析し直さずに結果だけ作り直せます。`learn.py` で、このデータから勝率と盤面の補正を学習・検証できます（試合単位の交差検証）。詳細は [docs/DATASET.md](docs/DATASET.md)。

```bash
python dataset.py build data/*.mp4   # 録画を解析して保存（登録済みの録画は飛ばす）
python dataset.py reeval             # 評価だけ作り直す（動画は不要）
python dataset.py list               # 試合の一覧
```

### Windows 配布物
```bash
python tools/build_win_zip.py         # -> ac6-eval-realtime.zip
```
展開して `run.bat`（録画プレイヤー）、`run_overlay.bat`（オーバーレイ）、`run_dataset.bat`（録画データセット。録画をドラッグ＆ドロップ）を実行します。
初回は `uv` と依存パッケージを自動で導入します（1〜2分）。

## 構成

| ファイル | 役割 |
|---|---|
| `hud.py` | 固定座標の HUD 読み取り（AP、REBOOTING、TA、プライオリティ、得点・タイマーの OCR、暗転補正） |
| `killfeed.py` | 右下の通知（撃破 / プライオリティ・ターゲット更新）の読み取り |
| `evalcore.py` | 評価コア（得点フィルタ、残り時間、機体状態、立ち回りスコア、評価値、勝率） |
| `pipeline.py` | 1 tick 分の解析処理と、録画のオフライン因果リプレイ |
| `realtime.py` | 録画プレイヤー（tkinter、音声、再生バー、右パネル） |
| `overlay_server.py`, `capture.py`, `overlay/` | オーバーレイモード（画面 / カメラ / 録画入力、HTTP・SSE、OBS 用ページ） |
| `wincap.py` | ウィンドウ一覧とウィンドウ指定の取り込み（Windows Graphics Capture） |
| `hud_overlay.py` | ゲーム画面の上に重ねる表示（最前面・クリック透過・取り込み除外のウィンドウ） |
| `dataset.py` | 録画データセットの作成・評価の作り直し・目録（`dataset/`） |
| `steamrec.py` | Steam 録画（MPEG-DASH の分割ファイル）を 1 本の MP4 にまとめる |
| `lockon.py` | 録画者のロック対象（照準の敵番号と距離）を読む |
| `learn.py` | データセットから勝率・盤面の補正を学習し、試合単位で検証する |
| `actions.py` | 録画者がどの敵を狙ったかを手として評価する（検証付き） |
| `search.py` | 6機の状態遷移から20秒先を先読みし、狙いを評価する（検証付き） |
| `outcome.py` | 狙いを「H秒以内に落とせたか・録画者が生き残ったか」で評価する（検証付き） |
| `advisor.py` | 録画者の手の4項目（ロック先・距離・退く・最善手）を毎 tick 計算する（実験版） |
| `motion.py` | 録画者の動き（BOOST表示・ENゲージ・画面の動き）をデータセット用に読む |
| `win/` | Windows 用の起動スクリプトと `requirements.txt` |
| `extract.py`, `evaluate.py`, `render_overlay.py` | 初期のオフライン解析（参考用） |

## テスト・検証

```bash
python test_evalcore.py                             # 評価コアの単体テスト
bash replay_all.sh                                  # 録画4本を因果リプレイ（rt/ にログ）
python tools/compare_runs.py <基準ログのディレクトリ>   # 勝率推移・REBOOT 期間を基準と比較
python tools/diff_runs.py <基準.csv> <新.csv>        # tick ごとの差分
python tools/profile_analyze.py data/*.mp4          # 解析処理の工程別の時間
python tests/undim_equiv.py data/*.mp4              # 暗転補正の範囲限定が全画面補正と一致するか
```

ブラウザ・GUI のテストには Playwright と X11（Xvfb）を使います（`tests/overlay_*.py`、`tests/x11_ui_test.py`）。
Windows のウィンドウ取り込みと画面上の表示は、ログオン中のデスクトップで `tests/win_window_test.py <画像> <出力先>` を実行して確かめます。

録画（`data/`）はゲーム映像のためリポジトリに含めていません。検証には次の録画を使いました。

| 録画 | 結果 |
|---|---|
| `ac6_team.mp4` | 勝ち 1113-827 |
| `ac6_team2.mp4` | 負け 547-908（残り1:10で得点リードしながら味方2機がミリ残り） |
| `ac6_team3.mp4` | 勝ち 844-750 |
| `ac6_team4.mp4` | 勝ち 949-852（最後の1秒で逆転） |
| `ac6_multi.mp4` | 上の3本を連結（試合ごとのリセット確認用） |

## 性能

4 vCPU の Windows 仮想マシンで、録画プレイヤー全体の CPU 使用率は再生中 約164%、一時停止中 約8%（100% = 1コア）。
1回の解析は平均 約57ms（2Hz の予算 500ms に対して十分な余裕）。詳細は [docs/CPU_OPTIMIZATION.md](docs/CPU_OPTIMIZATION.md)。

## 既知の制限

- 評価の重みは録画4試合から手で調整した暫定値で、統計的な校正はしていません。
- 位置取り・射線・誰が誰を狙っているか・弾数などは HUD から読めないため、評価に入っていません。
- 「プライオリティ以外を攻撃中」は AP の減り方からの推測です（詳細表示のみ）。
- 今後の方針（特徴量の定義、試合データの蓄積、重みの学習、探索）は [docs/EVALUATION.md](docs/EVALUATION.md) の 10 章を参照。

## ライセンス

[MIT License](LICENSE)

本ツールは画面に映った HUD を画像として読み取るだけで、ゲームのプログラム・メモリ・データファイル・通信には一切アクセスしません。

本ツールは非公式のファンメイドツールであり、株式会社フロム・ソフトウェアおよび株式会社バンダイナムコエンターテインメントとは関係ありません。ARMORED CORE は各社の商標です。
