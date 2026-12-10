# AC6-ChimuranEvaluator

ARMORED CORE VI の 3v3 チーム戦を、プレイヤー視点の録画またはライブ画面の HUD から解析し、
**勝率・評価値（得点に依存しない戦況）・ミリ残しなどの立ち回り**を表示するツールです。

- 評価関数の設計: [docs/EVALUATION.md](docs/EVALUATION.md)
- 負荷対策とオーバーレイモード: [docs/CPU_OPTIMIZATION.md](docs/CPU_OPTIMIZATION.md)
- 前提: 1920x1080・16:9・自チーム左側の HUD（座標固定）

## 使い方

### 録画の振り返り（`realtime.py`）
```bash
uv venv && uv pip install -r win/requirements.txt
python realtime.py                 # 起動後にメニュー「ファイル → 動画を開く…」(Ctrl+O)
python realtime.py match.mp4 --detail
```
Space 再生/停止、←→ 10秒移動、↑↓ 音量、M ミュート、D 詳細表示（評価値の増減ログ・立ち回りスコア・解析情報）。

### ライブ / 配信（`overlay_server.py`）
```bash
python overlay_server.py           # 前回の入力（初回はモニター1）を 2Hz で解析
```
- `http://127.0.0.1:8765/` 設定ページ（取り込むモニターを選択）
- `/bar` 勝率バー（OBS ブラウザソース 640x80、背景透過）
- `/panel` サイドパネル（400x720、`?transparent=1` 背景透過、`?detail=1` 詳細表示）

### Windows 配布物
```bash
python tools/build_win_zip.py      # -> ac6-eval-realtime.zip（run.bat / run_overlay.bat で起動）
```

### テスト・検証
```bash
python test_evalcore.py                         # 評価コアの単体テスト
python pipeline.py video.mp4 log.csv ev.json    # 因果リプレイ（オフライン）
python tools/compare_runs.py <baseline_dir>     # 録画4本の勝率推移を基準と比較
```
録画（`data/`）はゲーム映像のためリポジトリに含めていません。

---

## 開発メモ（経緯・検証記録）

Player-view recording (1920x1080) -> HUD extraction -> heuristic win probability.

## Findings from sample (data/ac6_team.mp4, rank match team, BETA won 1113 vs 827)
- HUD shows ALL 6 players' AP bars + REBOOTING plates (left = own team, right = enemy).
- Top bar shows both team points; match = 3:00 timer, respawn (REBOOTING), points decide.
- Recorder (OreOreEX) = left slot 02. Own MAIN SYSTEM REBOOTING dims the whole screen (mean < 50).

## Pipeline
1. `extract.py video out.csv 2` : 2fps; AP bars (white fill vs dark track, NaN when occluded),
   REBOOTING (red progress at bar start), team points + timer via RapidOCR (1fps). ~5 min for 3.6 min video on CPU.
2. `evaluate.py out.csv eval.csv eval.png` : points cleaned by monotone DP vote (offline only),
   P(win) = Phi((pt_diff + 60*AP_bar_diff + 55*rebooting_diff) / (sigma*sqrt(remaining)+25)).
3. `render_overlay.py video eval.csv out.mp4` : burns win% bar under the score bar.

## Realtime (B案) — `realtime.py` + `hud.py` + `evalcore.py`, Windows package `ac6-eval-realtime.zip`
- Plays video (or `--live` capture device, e.g. OBS Virtual Camera) and analyzes the shown frame at 2 Hz
  in a worker thread; causal only (no future data). Side panel: win %, history, points/AP/reboot, perf.
- OCR = RapidOCR recognition-only on fixed crops (~10 ms/crop vs ~400 ms with detection).
- Points filter: 6-read window vote, known misread variants (5->6, 6->8, 0->8...) credited to the lower value.
- Verified on a Windows test VM (4 vCPU KVM, GUI via schtasks /IT in RDP session):
  1.00x realtime, dropped 0/432 ticks, analysis avg 103 ms / p95 194 ms, eval lag ~0.45 s, display ~25 fps.
- `numpy<2.4` pinned: VM CPU ("Common KVM processor") lacks x86-64-v2, numpy 2.4+ refuses to import.
- (v0 had no audio; audio playback + volume were added later.)

## v2: situation + team play (evalcore.py, pipeline.py, test_evalcore.py)
- HUD: TERMINAL ARMOR = ACS row (thin bar above AP) turns cyan, shrinks toward centre (~5 s).
  ミリ = AP < 4% after TA spent in this life. Priority "!" = yellow, blinks; left of own slot box /
  right of enemy slot box (`hud.ALLY_PRI/ENEMY_PRI`), validated against points leader.
- Recorder's own death dims the screen -> auto self-slot (sample: own slot 2 OreOreEX).
- Situation (score-independent, pts-eq): 60*AP diff + 55*reboot diff + 40*ミリ diff + 20*TA diff + recent play.
- Team play: ミリ残し +2/s until opponent regroup complete (revive with no ミリ on that team);
  own TA during episode -15; must-priority (normal kills can't catch up in rem/15 s kills, priority can)
  + damaging non-priority -3/s, non-priority kill -20.
- Points filter uses kill-reward plausibility (109/140/~142 sums) to resolve 5/6/8 misreads.
- `python pipeline.py video log.csv events.json` = fast causal replay (~35 s for the sample).

## v3: momentum (ac6_team2.mp4: led 438-142 at 1:10 with two allies held at ミリ, lost 547-908)
- ミリ also when AP < 4% sustained >= 6 s (TA not always observed).
- Drift: P(win) adds DRIFT_RATE(4 pts/s) * sit_slow(EMA 10 s)/100 * min(rem, 90 s).
  Sample 2 at 1:10: sit -94, P(win) 82% (1:26) -> 34% (1:10) -> 14% (1:06). Sample 1 still 95%+ late.
- Self slot: during own reboot the dimmed own panel row keeps a faint red plate (`hud.self_down`).
  Detected slot 2 (sample 1) and slot 3 (sample 2) correctly.
- Panel warning: "N機がミリ残しされ中（リグループ不可）".

## v4: ac6_team4 (last-second win 949-852) + player
- Time-up latch waits FINAL_GRACE=2.5 s after 0:00 (last kill points appeared ~0.5 s after 0:00).
- Points: `canonical()` rewrites multi-kill jumps to a 1-kill confusable variant (467->'808' => 608/609),
  reads equal to the current value after confusion map back (364->'864'); faded digits skipped (`hud.legible`).
- Player: file dialog when no source, control bar (-10 / play-pause / +10 / seek drag), keys space, <-/->, j/l.
  Analyzer = per-tick timeline: reuse results, catch up <=20 s from snapshots, else restart at the seek point.
- Windows UI test: `win/ui_test.ps1` (not shipped) drives dialog/buttons/keys/drag via Win32 and screenshots.

## Known limits / TODO
- Constants K_AP/K_DOWN/sigma are hand-set from ONE match: collect 20+ matches, fit logistic model.
- Coordinates are fixed for 1920x1080 / this HUD layout; other resolutions need scaling.
- Points OCR misreads 5/6/8 occasionally; offline DP fixes it, realtime needs forward-only filter.
- Realtime: OBS virtual cam -> same extractor at 2fps (OCR is the CPU hotspot; restrict OCR to on-change).
- Own-team-left assumption unverified for other recordings.

## v5 — status bar, kill feed, recorder reboot

- Status bar always shown during a match: `スコア{勝ち|同点|負け}・状況{有利|互角|不利}`, or `互角` when both are even
  (situation threshold ±25). Score/situation mismatches keep the orange/red highlight.
- `killfeed.py`: reads the bottom-right feed (`撃破 [▮NN]`, `プライオリティ・ターゲット更新 [▮NN]`).
  The box names the destroyed unit / the new priority target; its colour bar is that unit's team colour.
  Purple/green is per match, so own colour is read from the left panel number boxes (`hud.own_colour`).
  Slot digit via OCR only for newly appeared lines. New lines = lines below the previous bottom line.
  - Destroyed events give per-unit death counts (`deaths`), and are used for the non-priority-kill check
    (deduplicated against REBOOTING plates, 8 s).
  - Priority updates from the feed override the yellow `!` pixel heuristic.
  - Checked on all 4 samples: every destroyed line lines up with a +105..+160 point gain of the other team.
- Recorder rebooting (dimmed screen): `hud.undim` estimates the dim factor from the white score digits
  and restores the frame; AP bars, REBOOTING plates, scores and the feed are read from the restored frame
  when ≥3 AP bars are readable (`restored`), otherwise the previous state is held.

## v6 — ミリ残し rule change
- ミリ残し bonus (+2/s per enemy unit held at ミリ) now runs until the HOLDING team has regrouped:
  its rebooting unit is back and none of its own units is at ミリ (or it has nobody down / at ミリ for 3 s),
  or the held unit is gone. A finished episode is not re-opened for the same held unit.
- Panel warning text: "▲ 自/敵: N機がミリ残り" (shown whenever a unit is at ミリ). Per-unit destroyed count (×N) removed from the panel.
