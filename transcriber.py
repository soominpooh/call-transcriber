"""통화 녹음 → 텍스트 변환 핵심 로직 (GUI와 분리되어 있어 CLI로도 사용 가능).

- 음성 인식: faster-whisper (오프라인, CPU)
- 화자 구분:
    * 스테레오 녹음에서 채널이 나뉘어 있으면 → 채널 음량으로 구분 (정확)
    * 그 외(모노 등)               → sherpa-onnx 화자 분리 모델로 추정
"""
from __future__ import annotations

import os
import sys
import tarfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

# onnxruntime(파이썬 패키지)를 sherpa-onnx보다 먼저 로드해야 한다.
# 두 패키지가 각자 onnxruntime 라이브러리를 들고 있는데, 먼저 로드된(더 새로운)
# 쪽을 함께 쓰게 해야 버전 충돌이 나지 않는다.
import onnxruntime  # noqa: F401  (import 순서가 의미 있음)
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

SAMPLE_RATE = 16000

AUDIO_EXTS = {
    ".m4a", ".mp3", ".wav", ".amr", ".3gp", ".3ga", ".aac", ".ogg", ".opus",
    ".flac", ".wma", ".mp4", ".webm", ".mkv", ".caf",
}

# 화면에 표시할 이름 → faster-whisper 모델 이름
MODEL_CHOICES = {
    "정확 (large-v3-turbo, 권장)": "large-v3-turbo",
    "보통 (medium)": "medium",
    "빠름 (small, 정확도 낮음)": "small",
}

SPEAKER_CHOICES = {
    "2명 (일반 통화)": 2,
    "자동 감지": -1,
    "3명": 3,
    "4명": 4,
}

DIAR_SEG_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
DIAR_EMB_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")


def app_dir() -> Path:
    """exe(또는 스크립트)가 있는 폴더. 모델은 이 아래 models/ 에 저장된다."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def models_dir() -> Path:
    d = app_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- #
# 데이터 구조
# --------------------------------------------------------------------------- #
@dataclass
class Options:
    model: str = "large-v3-turbo"
    timestamps: bool = True
    speakers: bool = True
    num_speakers: int = 2          # -1 = 자동
    language: str = "ko"
    output_dir: Optional[Path] = None  # None이면 원본과 같은 폴더


@dataclass
class Line:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


@dataclass
class Result:
    source: Path
    duration: float
    lines: list[Line] = field(default_factory=list)
    speaker_method: str = ""       # "stereo" / "diarization" / ""
    text: str = ""
    output_path: Optional[Path] = None


# 진행 콜백: (메시지, 0.0~1.0 또는 None)
ProgressFn = Callable[[str, Optional[float]], None]


def _noop(msg: str, frac: Optional[float]) -> None:
    pass


# --------------------------------------------------------------------------- #
# 모델 로딩 / 다운로드
# --------------------------------------------------------------------------- #
_whisper_cache: dict[str, object] = {}
_whisper_lock = threading.Lock()


def _whisper_downloaded(name: str) -> bool:
    # huggingface 캐시 구조: models/models--Systran--faster-whisper-small/...
    for p in models_dir().glob("models--*"):
        if p.name.lower().endswith(name.lower()) and any(p.rglob("model.bin")):
            return True
    return False


def get_whisper(name: str, progress: ProgressFn = _noop):
    from faster_whisper import WhisperModel

    with _whisper_lock:
        if name in _whisper_cache:
            return _whisper_cache[name]
        if not _whisper_downloaded(name):
            progress(f"음성 인식 모델 다운로드 중 ({name}) — 최초 1회만, 수 분 걸릴 수 있습니다", None)
        else:
            progress(f"음성 인식 모델 불러오는 중 ({name})", None)
        model = WhisperModel(
            name,
            device="cpu",
            compute_type="int8",
            cpu_threads=os.cpu_count() or 4,
            download_root=str(models_dir()),
        )
        _whisper_cache[name] = model
        return model


def _download(url: str, dest: Path, label: str, progress: ProgressFn) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(f"{label} 다운로드 중 ({done // (1 << 20)}MB)",
                     done / total if total else None)
    tmp.replace(dest)


def ensure_diarization_models(progress: ProgressFn = _noop) -> tuple[Path, Path]:
    d = models_dir() / "diarization"
    d.mkdir(parents=True, exist_ok=True)
    seg = d / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    emb = d / Path(DIAR_EMB_URL).name
    if not seg.exists():
        archive = d / Path(DIAR_SEG_URL).name
        _download(DIAR_SEG_URL, archive, "화자 분리 모델(1/2)", progress)
        with tarfile.open(archive, "r:bz2") as t:
            t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
        archive.unlink(missing_ok=True)
    if not emb.exists():
        _download(DIAR_EMB_URL, emb, "화자 분리 모델(2/2)", progress)
    return seg, emb


# --------------------------------------------------------------------------- #
# 오디오
# --------------------------------------------------------------------------- #
def load_audio(path) -> tuple[np.ndarray, Optional[tuple[np.ndarray, np.ndarray]]]:
    """(모노 믹스, (왼쪽, 오른쪽) 또는 None)을 16kHz float32로 반환."""
    import av

    path = Path(path)
    chunks = []
    try:
        container = av.open(str(path), mode="r")
    except av.FFmpegError as e:
        raise RuntimeError(f"오디오 파일을 읽을 수 없습니다 (손상됐거나 지원하지 않는 형식): {path.name}") from e
    with container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("오디오 트랙이 없는 파일입니다")
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=SAMPLE_RATE)

        def add(frames):
            for fr in frames:
                chunks.append(fr.to_ndarray().reshape(-1))  # packed: L R L R ...

        for frame in container.decode(stream):
            add(resampler.resample(frame))
        add(resampler.resample(None))  # flush
    if not chunks:
        raise RuntimeError("소리를 읽지 못했습니다 (빈 파일이거나 지원하지 않는 형식)")
    pcm = np.concatenate(chunks).astype(np.float32) / 32768.0
    left, right = pcm[0::2], pcm[1::2]
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    mix = ((left + right) * 0.5).astype(np.float32)
    # 모노 파일은 양쪽 채널이 똑같이 디코딩된다.
    diff = float(np.mean(np.abs(left - right)))
    level = float(np.mean(np.abs(left)) + np.mean(np.abs(right))) + 1e-9
    stereo = (left, right) if diff / level > 0.05 else None
    return mix, stereo


def _energy(x: np.ndarray, start: float, end: float) -> float:
    a, b = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
    seg = x[a:max(b, a + 1)]
    return float(np.mean(seg.astype(np.float64) ** 2)) if len(seg) else 0.0


# --------------------------------------------------------------------------- #
# 화자 배정
# --------------------------------------------------------------------------- #
@dataclass
class _Word:
    start: float
    end: float
    text: str
    seg: int = 0     # 음성 인식 구간 번호
    spk: int = -1


def _assign_by_channels(words: list[_Word], left: np.ndarray, right: np.ndarray) -> bool:
    """채널 음량 차이로 화자 배정. 채널이 실제로 나뉘어 있지 않으면 False."""
    decisive = 0
    ratios = []
    for w in words:
        el, er = _energy(left, w.start, w.end), _energy(right, w.start, w.end)
        db = 10 * np.log10((el + 1e-10) / (er + 1e-10))
        ratios.append(db)
        if abs(db) > 6:
            decisive += 1
    if not words or decisive / len(words) < 0.6:
        return False
    prev = 0 if ratios[0] >= 0 else 1
    for w, db in zip(words, ratios):
        if abs(db) >= 3:
            prev = 0 if db > 0 else 1
        w.spk = prev
    return True


def _assign_by_diarization(words: list[_Word], audio: np.ndarray, num_speakers: int,
                           progress: ProgressFn, cancel: threading.Event) -> None:
    seg_path, emb_path = ensure_diarization_models(progress)
    import sherpa_onnx  # onnxruntime 이후에 import 해야 함 (파일 상단 주석 참고)

    threads = max(1, (os.cpu_count() or 4))
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_path)),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_path), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("화자 분리 모델 설정이 올바르지 않습니다 (models/diarization 폴더를 지우고 다시 시도하세요)")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    def cb(done: int, total: int) -> int:
        progress("화자 구분 중", done / total if total else None)
        return 1 if cancel.is_set() else 0

    progress("화자 구분 중", 0.0)
    segs = sd.process(audio, callback=cb).sort_by_start_time()
    if cancel.is_set():
        raise Cancelled()
    segs = [(s.start, s.end, s.speaker) for s in segs]
    # 다른 화자 구간과 겹치는 1초 미만 조각은 대부분 오검출이라 버린다.
    cleaned = [s for s in segs
               if s[1] - s[0] >= 1.0
               or not any(o[2] != s[2] and min(o[1], s[1]) - max(o[0], s[0]) > 0 for o in segs)]
    segs = cleaned or segs
    if not segs:
        for w in words:
            w.spk = 0
        return
    for w in words:
        best, best_ov = None, 0.0
        for s, e, spk in segs:
            ov = min(e, w.end) - max(s, w.start)
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None:  # 겹치는 구간이 없으면 가장 가까운 구간
            mid = (w.start + w.end) / 2
            best = min(segs, key=lambda x: min(abs(x[0] - mid), abs(x[1] - mid)))[2]
        w.spk = best


def _smooth(words: list[_Word], max_run: float = 1.0) -> None:
    """같은 문장(음성 인식 구간) 안에서 앞뒤 화자가 같은데 1초 미만으로
    혼자 튀는 구간은 화자 분리 오류로 보고 앞뒤 화자로 맞춘다."""
    changed = True
    while changed:
        changed = False
        runs = []  # (시작 index, 끝 index(포함))
        i = 0
        while i < len(words):
            j = i
            while j + 1 < len(words) and words[j + 1].spk == words[i].spk:
                j += 1
            runs.append((i, j))
            i = j + 1
        cands = []
        for k in range(1, len(runs) - 1):
            (pa, pb), (a, b), (na, nb) = runs[k - 1], runs[k], runs[k + 1]
            dur = words[b].end - words[a].start
            if (words[pb].spk == words[na].spk and dur < max_run
                    and (words[pb].seg == words[a].seg or words[b].seg == words[na].seg)):
                cands.append((dur, a, b, words[pb].spk))
        if cands:  # 가장 짧은 조각부터 하나씩 고친다
            _, a, b, spk = min(cands)
            for w in words[a:b + 1]:
                w.spk = spk
            changed = True


def _group(words: list[_Word]) -> list[Line]:
    """같은 화자의 연속된 단어를 한 줄로 묶는다."""
    # 처음 등장 순서대로 화자1, 화자2 ...
    order: dict[int, str] = {}
    for w in words:
        if w.spk not in order:
            order[w.spk] = f"화자{len(order) + 1}"
    lines: list[Line] = []
    for w in words:
        name = order[w.spk]
        if (lines and lines[-1].speaker == name and w.start - lines[-1].end < 1.5
                and len(lines[-1].text) < 250):
            lines[-1].text += w.text
            lines[-1].end = w.end
        else:
            lines.append(Line(w.start, w.end, w.text, name))
    for ln in lines:
        ln.text = ln.text.strip()
    return [ln for ln in lines if ln.text]


# --------------------------------------------------------------------------- #
# 출력
# --------------------------------------------------------------------------- #
def fmt_time(sec: float, long: bool) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if long else f"{m:02d}:{s:02d}"


def render(result: Result, opts: Options) -> str:
    long = result.duration >= 3600
    out = [
        f"파일: {result.source.name}",
        f"길이: {fmt_time(result.duration, long)}",
        f"변환: {datetime.now():%Y-%m-%d %H:%M}  (모델: {opts.model})",
    ]
    if result.speaker_method == "stereo":
        out.append("화자 구분: 스테레오 채널 기준")
    elif result.speaker_method == "diarization":
        out.append("화자 구분: 목소리 기준 자동 추정 (틀릴 수 있음)")
    out.append("")
    if not result.lines:
        out.append("(인식된 음성이 없습니다)")
    for ln in result.lines:
        parts = []
        if opts.timestamps:
            parts.append(f"[{fmt_time(ln.start, long)}]")
        if ln.speaker:
            parts.append(f"{ln.speaker}:")
        parts.append(ln.text)
        out.append(" ".join(parts))
    return "\n".join(out) + "\n"


def output_path_for(src: Path, out_dir: Optional[Path]) -> Path:
    d = out_dir or src.parent
    p = d / f"{src.stem}.txt"
    i = 2
    while p.exists():
        p = d / f"{src.stem} ({i}).txt"
        i += 1
    return p


# --------------------------------------------------------------------------- #
# 메인 처리
# --------------------------------------------------------------------------- #
def transcribe_file(path: Path, opts: Options, progress: ProgressFn = _noop,
                    cancel: Optional[threading.Event] = None, save: bool = True) -> Result:
    cancel = cancel or threading.Event()
    path = Path(path)

    model = get_whisper(opts.model, progress)
    if cancel.is_set():
        raise Cancelled()

    progress("오디오 읽는 중", None)
    audio, stereo = load_audio(path)
    duration = len(audio) / SAMPLE_RATE
    result = Result(source=path, duration=duration)

    progress("음성 인식 중", 0.0)
    segments, _info = model.transcribe(
        audio,
        language=opts.language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=opts.speakers,
        condition_on_previous_text=False,   # 통화 음성에서 반복·환각 줄이기
    )

    raw_segments = []
    for seg in segments:
        if cancel.is_set():
            raise Cancelled()
        raw_segments.append(seg)
        progress("음성 인식 중", min(seg.end / duration, 1.0) if duration else None)

    if opts.speakers:
        words = [_Word(w.start, w.end, w.word, i)
                 for i, s in enumerate(raw_segments) for w in (s.words or [])]
        if words:
            if stereo is not None and _assign_by_channels(words, *stereo):
                result.speaker_method = "stereo"
            else:
                _assign_by_diarization(words, audio, opts.num_speakers, progress, cancel)
                result.speaker_method = "diarization"
            _smooth(words)
            result.lines = _group(words)
    else:
        result.lines = [Line(s.start, s.end, s.text.strip()) for s in raw_segments if s.text.strip()]

    result.text = render(result, opts)
    if save:
        out = output_path_for(path, opts.output_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        # utf-8-sig: 윈도우 메모장/엑셀에서도 한글이 깨지지 않게
        out.write_text(result.text, encoding="utf-8-sig")
        result.output_path = out
    progress("완료", 1.0)
    return result


def collect_audio_files(paths) -> list[Path]:
    """파일/폴더 목록에서 오디오 파일만 모은다(폴더는 하위 폴더까지)."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTS)
        elif p.suffix.lower() in AUDIO_EXTS:
            found.append(p)
    seen, uniq = set(), []
    for f in found:
        k = str(f.resolve()).lower()
        if k not in seen:
            seen.add(k)
            uniq.append(f)
    return uniq


def main_cli(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="통화 녹음 → 텍스트 (CLI)")
    ap.add_argument("inputs", nargs="+", help="오디오 파일 또는 폴더")
    ap.add_argument("--model", default="large-v3-turbo", choices=sorted(set(MODEL_CHOICES.values())))
    ap.add_argument("--no-timestamps", action="store_true")
    ap.add_argument("--no-speakers", action="store_true")
    ap.add_argument("--speakers", type=int, default=2, help="화자 수 (-1 = 자동)")
    ap.add_argument("--out", type=Path, default=None, help="저장 폴더 (기본: 원본과 같은 폴더)")
    a = ap.parse_args(argv)

    opts = Options(model=a.model, timestamps=not a.no_timestamps, speakers=not a.no_speakers,
                   num_speakers=a.speakers, output_dir=a.out)
    files = collect_audio_files(a.inputs)
    if not files:
        print("오디오 파일을 찾지 못했습니다.")
        return 1
    last = [""]

    def prog(msg, frac):
        line = f"  {msg}" + (f" {frac * 100:5.1f}%" if frac is not None else "")
        if line != last[0]:
            last[0] = line
            print(line, end="\r" if frac is not None else "\n", flush=True)

    for f in files:
        print(f"\n▶ {f}")
        t = time.time()
        r = transcribe_file(f, opts, prog)
        print(f"\n  → {r.output_path}  ({time.time() - t:.1f}초)\n")
        print(r.text)
    return 0


if __name__ == "__main__":
    sys.exit(main_cli(sys.argv[1:]))
