---
name: transcribe
description: 会議の録音ファイル（m4a, mp3, wav など）を Whisper で文字起こしし、タイムスタンプ付きの生テキストを meetings/raw/ に保存する。録音を渡されたとき、「文字起こしして」と言われたときに使う。
---

# 文字起こし（ステップ 1→2 の前半）

1. 録音ファイルのパスと会議の日付を確認する（日付が分からなければ聞く）
2. 実行する（長いので Bash の run_in_background を使う）:
   ```
   ~/.venvs/whisper/bin/python ~/Documents/.claude/skills/transcribe/transcribe.py 録音ファイル --date YYYY-MM-DD
   ```
   - 初回はモデル（約1.6GB）をダウンロードする
   - 急ぐときは `--model small`（精度は下がる）
3. 終わったら `meetings/raw/YYYY-MM-DD.txt` の行数と最初の数行を見せる
4. 続けて `meeting-notes` Skill に進むか聞く

## ルール
- `meetings/raw/` のファイルは**絶対に書き換えない**。これが「実際に言ったこと」の証拠になる
- 既にあるファイルは上書きしない（スクリプトも止まる）
- 録音ファイルは git に入れない
