---
name: work-order
description: 議事録（meetings/notes/）の TODO を、エージェントに渡せる作業指示書に変換して meetings/orders/ に保存する。「作業指示書にして」「TODO をプロンプトにして」と言われたときに使う（Skill 2）。
---

# 作業指示書づくり（Skill 2）

入力: `meetings/notes/YYYY-MM-DD.md` の TODO 表
出力: `meetings/orders/YYYY-MM-DD_短い名前.md`（TODO 1つにつき1ファイル）

## 手順
1. どの TODO を指示書にするか本人に聞く（全部とは限らない）
2. 関係するコードを**先に読む**。出てくるファイルパスは `ls` で実在を確かめる。なければ「（存在しない: 要確認）」と書く
3. `docs/decisions.md` を見て、最新の Accepted と食い違わないか確かめる
4. 下の形式で書いて本人に見せる。承認されたら作業を始める

## 形式
```markdown
## 作業指示書: <名前>
出どころ: meetings/notes/YYYY-MM-DD.md（[hh:mm:ss]）
Goal: 何ができたら終わりか（1文）
First: 最初に読むファイル（実在を確認済み）
Steps: 1. 2. 3.
Don't touch: datasets/ dataset/ data/、結果フォルダ、他の人のジョブ
Done when: 確かめ方（テストが通る / 数値が一致 / 図ができる など）
Report: reports/YYYY-MM-DD_<名前>.md に書く
Ask me: 削除・push・commit・長い実験の開始の前
Model: 簡単なら安いモデル（haiku）、設計が要るなら強いモデル
```

## 禁止
- 議事録にない作業を足さない（足したいときは「提案」として別に書く）
- 実在を確かめていないパスを書かない
