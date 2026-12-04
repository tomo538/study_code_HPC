@AGENTS.md

## Claude Code だけのメモ
- 会議の流れ: 録音（本人）→ `/transcribe` → `/meeting-notes` → `/work-order` → 作業
- 決めたことは `docs/decisions.md` に Proposed / Accepted / Replaced のタグ付きで書く。食い違ったら最新の Accepted を使う
- 簡単な調べものや集計はサブエージェント（安いモデル）に任せ、計画と最終確認は自分でやる
