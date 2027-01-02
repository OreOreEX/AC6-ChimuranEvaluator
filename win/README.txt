AC6-ChimuranEvaluator v0.1.0 (prototype) - AC6 3v3 realtime evaluation (evaluation model v8)

run.bat                      -> start the app; open a recording from the menu (ファイル > 動画を開く… / Ctrl+O)
run.bat D:\rec\match.mp4     -> start and open this recording
run.bat 0 --live             -> capture device 0 (OBS Virtual Camera), streaming mode
run.bat match.mp4 --self-slot 2   -> recorder's own panel slot (default: auto-detect)
run.bat match.mp4 --no-audio -> play without sound
run.bat match.mp4 --detail   -> start with 表示 > 詳細表示 on (evaluation log, team-play score, analysis stats)
run_qt.bat [match.mp4] [options]  -> the same player with a modern Qt (PySide6) window: dark theme,
                                resizable side panel (drag the splitters). First start installs PySide6 (~100 MB).
run.bat match.mp4 --advice   -> start with 表示 > 録画者の手（実験版） on (lock target / distance / retreat / best move;
                                experimental, not validated; reads the lock-on reticle every 1 s, so a bit slower)

Menu:
  ファイル  動画を開く… (Ctrl+O) / 閉じる / 終了   -- another video can be opened at any time
  再生      再生/一時停止, 10秒戻る, 10秒進む, 先頭へ
  音声      ミュート切替 (M), 音量を上げる (Up), 音量を下げる (Down)
Player bar: [<10] -10 s, [play/pause], [10>] +10 s, time, seek bar (click or drag; grey = analyzed range),
            speaker icon (click = mute) and volume slider (click/drag, mouse wheel) at the right end.
Keys: space play/pause, Left/Right (or j/l) -10/+10 s, Up/Down volume, M mute, D detail view, Ctrl+O open, q/Esc quit.
Overlay: /panel shows game information only; /panel?detail=1 adds the evaluation log, team-play score and analysis time.
Click on video = play/pause. Click on the empty start screen = open a recording.
Seeking: analyzed parts are reused; up to 20 s ahead is caught up; longer forward jumps restart the
analysis at the new position (team-play score then counts from there; shown in the panel).
Audio follows the video clock (pause/seek/jump stay in sync). Without an audio output device the bar
shows 出力デバイスなし and the video plays silently.
First run installs uv + Python deps (~1-2 min); updates install new packages automatically.

Panel:
  勝率          win probability (score + situation)
  評価値        shogi-style value in points (1 kill = 109), own view, score-independent:
                評価値 = 状況 (AP, terminal armor left, REBOOT time left, ミリ) + 立ち回り (recent team play)
  バナー        スコア勝ち/同点/負け・状況有利/互角/不利 (always shown during a match; 互角 when even)
  立ち回りスコア ミリ残し継続 +2/s, ミリ残し中に被TA -15,
                プライオリティ必須時の非プライオリティ攻撃 -3/s・撃破 -20
  ユニット表示   TA / ミリ / REBOOT, ！=priority target, 録=recorder
                REBn = REBOOT count, 被T = being-targeted rate (1 target mark for the whole match = 100 %)
                (study data; hide with --no-player-stats)
  Match length  3:00 and 5:00 matches are both supported (detected from the match clock).
  ログ          橙 = 立ち回りスコアの増減「立回+6（計+18）」(ミリ残しの加点は 戦線復帰 の行に合計)
                水色 = 評価値の増減 (40点ごと)「評価値 -74 → -198（敵2戦線復帰-50 …）」
                灰 = 撃破 / プライオリティ更新 / ミリ残し開始 / ENGAGE再読取・訂正
  テキストログ  logs\<入力名>_<日時>.txt にパネルのログを全要因付きで保存 (UTF-8, メモ帳で可)
                [評価]=評価値の変動 (勝率・点数付き) [立回]=立ち回り [状況]=撃破など
                live = 1行ごとに即保存 / 録画 = 終了時に保存。 --textlog none で無効、--textlog パス で指定
  録画者        桃色の行 = 録画者自身の行動 (撃破貢献 = 左下 SCORE の増分 / 被撃破 / TA / ミリ) と
                評価値への寄与。試合終了時にテキストログへ「録画者まとめ」(上げた/下げた行動の上位3件)
                引きつけ中の味方撃破 = 録画者が狙われている間に味方が取った撃破 (囮の貢献)
                要確認 = 録画者が生存・非ターゲット中に味方が撃破された (見返し用の候補)
  評価値        盤面の戦力差のみ (v8.6 から立ち回りスコアは含まない。立ち回りは別表示)
  ENGAGE        録画者の暗転明け (ENGAGE表示) で、暗転中に補正して読んだ得点・AP・TA・撃破を
                明るい画面で読み直し、違っていれば訂正してログに出す
                browser panel: /panel?evlines=10 shows more lines (default 6)
Logs: realtime_log.csv, realtime_log_events.json (written when a video is closed / switched / on exit)
Requirements: 1920x1080 16:9 recording/capture, own team on the left panel.


Steam Game Recording
-------------------------------------------------------------------
Steam recordings open directly (no export): File > "Steam 録画を開く…" and pick the recording folder
(bg_... / clip_...), or pass the folder to run.bat / run_overlay.bat --video / run_dataset.bat.
Default location: C:\Program Files (x86)\Steam\userdata\<id>\gamerecordings\
The first open joins the pieces into one MP4 in steam_cache\ (no re-encode; about the size of the
recording); later opens reuse it. Delete steam_cache\ to free the space.

Dataset - analyse recordings for later study
-------------------------------------------------------------------
Drag and drop recordings (.mp4) onto run_dataset.bat. Each recording is saved under dataset\<id>\
(raw HUD readings for the whole recording + the evaluation per match). Known recordings are skipped.
  run_dataset.bat --reeval     rebuild the evaluation only (after an update; no video needed)
  run_dataset.bat --list       list the matches
Videos, screenshots and player names are not stored. Your own notes go in matchNN\labels.json
(never overwritten). Details: docs/DATASET.md in the repository.

Overlay mode - light weight, for playing / streaming
-------------------------------------------------------------------
No video window: the screen is captured twice a second, analyzed, and the result is served to a browser
(and, if you like, drawn over the game).
  run_overlay.bat                    last used input (first run: monitor 1); change it at http://127.0.0.1:8765/
  run_overlay.bat --window armoredcore6.exe   capture only the AC6 window (recommended)
  run_overlay.bat --window armoredcore6.exe --hud   + draw win% / evaluation over the game
  run_overlay.bat --screen 2         capture monitor 2
  run_overlay.bat --camera 0         OBS Virtual Camera / capture card (2-PC setup)
  run_overlay.bat --video C:\x.mp4   recording at real-time pace (to check the views)
  options: --self-slot 1..3  --port 8765  --host 0.0.0.0 (view from another PC)
Views (open in a browser, or add as OBS "Browser" source):
  http://127.0.0.1:8765/bar     win% / situation bar, transparent, 640 x 80
  http://127.0.0.1:8765/panel   side panel, 400 x 720 (?transparent=1 for no background)
Window capture: reads only the chosen window (Windows Graphics Capture, like OBS "Window Capture"),
  even when other windows cover it or it moves to another monitor. Not while minimized.
  The game is found again by its exe name after a restart.
On-screen overlay (--hud, or "ゲーム画面の上に表示" on the settings page): a small click-through
  win% / evaluation bar over the game. Position, size, opacity and "only when the game is in front"
  are set on the settings page. Needs borderless or windowed mode (not exclusive fullscreen).
  It is hidden from screen capture (Windows 10 2004+), so it never disturbs the analysis and does
  not show in OBS - use /bar for the stream.
Stop with Ctrl+C in the console window.
