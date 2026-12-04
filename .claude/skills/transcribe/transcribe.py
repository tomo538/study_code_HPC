"""会議の録音を文字起こしして、タイムスタンプ付きの生テキストを保存する。

使い方:
    ~/.venvs/whisper/bin/python transcribe.py 録音ファイル [--date YYYY-MM-DD] [--model large-v3-turbo]

出力（上書きしない）:
    meetings/raw/YYYY-MM-DD.txt   … [hh:mm:ss] 付きの生テキスト（AI はこれを書き換えない）
    meetings/raw/YYYY-MM-DD.json  … 区間ごとの開始・終了時刻と信頼度
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[3]  # ~/Documents


def hms(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def preload_cuda_libs() -> None:
    # pip の nvidia-cublas-cu12 / nvidia-cudnn-cu12 のライブラリを先に読み込む
    import ctypes
    import glob
    import site
    for sp in site.getsitepackages():
        for pat in ("nvidia/cublas/lib/libcublas*.so.*", "nvidia/cudnn/lib/libcudnn*.so.*"):
            for lib in sorted(glob.glob(f"{sp}/{pat}")):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def load_model(name: str) -> WhisperModel:
    # GTX 1060 は fp16 が遅いので int8。GPU で実際に1回計算してみて、だめなら CPU にする
    import numpy as np
    preload_cuda_libs()
    try:
        m = WhisperModel(name, device="cuda", compute_type="int8")
        list(m.transcribe(np.zeros(16000, dtype="float32"), language="ja")[0])
        print("GPU で実行します", file=sys.stderr)
        return m
    except Exception as e:  # noqa: BLE001
        print(f"GPU を使えないので CPU で実行します: {e}", file=sys.stderr)
        return WhisperModel(name, device="cpu", compute_type="int8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--glossary", default=str(ROOT / ".claude/skills/meeting-notes/glossary.md"))
    a = p.parse_args()

    out_dir = ROOT / "meetings/raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    txt, js = out_dir / f"{a.date}.txt", out_dir / f"{a.date}.json"
    if txt.exists() or js.exists():
        sys.exit(f"{txt} がすでにあります。上書きしません（--date を変えてください）")

    # 用語集の単語をヒントとして渡す（誤変換を減らす）
    prompt = None
    g = Path(a.glossary)
    if g.exists():
        words = [l.split("|")[1].strip() for l in g.read_text().splitlines()
                 if l.startswith("|") and not l.startswith("|--") and "正しい表記" not in l]
        prompt = "、".join(w for w in words if w)

    model = load_model(a.model)
    segments, info = model.transcribe(a.audio, language="ja", vad_filter=True,
                                      initial_prompt=prompt)
    rows = []
    with txt.open("w") as f:
        f.write(f"# 生の文字起こし（編集しない） 音声: {Path(a.audio).name} モデル: {a.model}\n")
        for s in segments:
            line = f"[{hms(s.start)}] {s.text.strip()}"
            print(line, flush=True)
            f.write(line + "\n")
            rows.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                         "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3)})
    js.write_text(json.dumps({"audio": str(Path(a.audio).resolve()), "model": a.model,
                              "duration": info.duration, "segments": rows}, ensure_ascii=False, indent=1))
    print(f"\n保存: {txt}\n保存: {js}")


if __name__ == "__main__":
    main()
