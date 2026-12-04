# 決めたこと

タグ: **Proposed**（案）/ **Accepted**（決定）/ **Replaced**（置き換え済み。後継の番号を書く）
新しいものを上に追加する。AI は食い違いがあれば最新の Accepted を使う。

| No | 日付 | タグ | 内容 | 出どころ |
|---|---|---|---|---|
| D-004 | 2026-12-04 | Proposed | セカンドプランの予測モデルは位相を直接予測せず、週末の起床・就寝・1時間ごとの受光量を予測する。位相は体内時計モデルで計算する | `docs/second_plan.md` |
| D-003 | 2026-12-04 | Proposed | セカンドプランのコードとデータは `second_plan/` に置き、`hcrsimpy-main/`（修論）には手を入れない | `docs/second_plan.md` |
| D-002 | 2026-12-04 | Proposed | セカンドプランの体内時計モデルを JFK（Digital Siblings と同じ）にするか、既存の Forger99 にするか（未決定） | `docs/second_plan.md` |
| D-001 | 2026-10-20 | Accepted | 順位比較で合計日数を比べるときは、24倍して整数（時間）にしてから比べる（浮動小数の誤差対策） | `hcrsimpy-main/実験記録_off_time調査.txt` 1章 |
