"""내 목소리 등록과 '나 / 상대방' 구분.

통화 녹음에는 항상 사용자 본인의 목소리가 들어 있다. 본인 목소리를 한 번 등록해 두면
"누가 누구인가"를 맞히는 대신 "이 말이 나인가"만 판단하면 되므로 훨씬 정확하다.

- 등록: 변환한 통화에서 내가 말한 문장 몇 개를 고르면, 그 구간의 목소리 특징(임베딩)을 저장
- 구분: 말소리를 1.5초 창으로 훑으며 등록한 목소리와의 유사도를 재고,
        통화마다 유사도가 높은 무리 / 낮은 무리로 나눠 그 사이를 기준선으로 삼는다
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000
ME, OTHER = 0, 1
_extractor = None
_lock = threading.Lock()


def profile_path() -> Path:
    from transcriber import app_dir
    return app_dir() / "my_voice.npy"


def load_profile() -> Optional[np.ndarray]:
    """등록된 목소리 특징들 (N x D). 없으면 None."""
    p = profile_path()
    if not p.exists():
        return None
    try:
        e = np.load(p)
        return e if e.ndim == 2 and len(e) else None
    except Exception:
        return None


def profile_count() -> int:
    e = load_profile()
    return 0 if e is None else len(e)


def clear_profile() -> None:
    profile_path().unlink(missing_ok=True)


def _get_extractor(progress=None):
    global _extractor
    with _lock:
        if _extractor is None:
            from transcriber import ensure_diarization_models
            _, emb_path = ensure_diarization_models(progress or (lambda m, f: None))
            import sherpa_onnx  # onnxruntime 이후에 import (transcriber.py 상단 주석 참고)
            _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_path), num_threads=os.cpu_count() or 4))
        return _extractor


def embed(audio: np.ndarray) -> np.ndarray:
    ex = _get_extractor()
    s = ex.create_stream()
    s.accept_waveform(SAMPLE_RATE, audio.astype(np.float32))
    s.input_finished()
    v = np.array(ex.compute(s), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def _chunks(start: float, end: float, size: float = 3.0, min_len: float = 0.8):
    t = start
    while t < end - min_len:
        yield t, min(end, t + size)
        t += size


def enroll(path, spans: list[tuple[float, float]]) -> int:
    """녹음 파일에서 내가 말한 구간들(spans, 초)로 목소리를 등록(추가)한다. 등록 후 총 개수를 돌려준다."""
    from transcriber import load_audio
    raw, _ = load_audio(path)
    new = []
    for s, e in spans:
        for a, b in _chunks(s, e):
            seg = raw[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)]
            if len(seg) >= int(0.8 * SAMPLE_RATE):
                new.append(embed(seg))
    if not new:
        raise ValueError("등록할 수 있을 만큼 긴 구간이 없습니다. 더 긴 문장을 골라 주세요.")
    new = np.array(new)
    # 상대방 말이 조금 섞인 조각은 빼기: 고른 조각들의 평균과 너무 다른 것 제외
    if len(new) >= 3:
        c = new.mean(0)
        c /= np.linalg.norm(c)
        sims = new @ c
        keep = sims >= max(0.3, np.median(sims) - 0.2)
        new = new[keep] if keep.sum() else new
    old = load_profile()
    allv = new if old is None else np.vstack([old, new])
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, allv)
    return len(allv)


def _two_means_threshold(values: np.ndarray) -> Optional[float]:
    """1차원 값들을 두 무리로 나눠 그 사이 값을 돌려준다. 두 무리가 뚜렷하지 않으면 None."""
    v = np.sort(values)
    if len(v) < 4:
        return None
    lo, hi = np.percentile(v, 20), np.percentile(v, 80)
    for _ in range(30):
        thr = (lo + hi) / 2
        a, b = v[v < thr], v[v >= thr]
        if not len(a) or not len(b):
            return None
        lo, hi = a.mean(), b.mean()
    return float((lo + hi) / 2) if hi - lo >= 0.12 else None


def assign_me_other(words, raw: np.ndarray, profile: np.ndarray, progress=None, cancel=None) -> bool:
    """words 각각의 spk를 ME(0) 또는 OTHER(1)로 정한다.
    이 통화에서 등록한 목소리를 뚜렷하게 찾지 못하면 아무것도 바꾸지 않고 False."""
    from transcriber import Cancelled
    p = profile.mean(0)
    p /= np.linalg.norm(p) + 1e-9

    # 말소리 구간(단어가 이어진 곳)을 1.5초 창, 0.5초 간격으로 훑는다
    regions: list[list[float]] = []
    for w in words:
        if regions and w.start - regions[-1][1] < 0.3:
            regions[-1][1] = max(regions[-1][1], w.end)
        else:
            regions.append([w.start, w.end])
    wins: list[tuple[float, float]] = []
    for s, e in regions:
        if e - s < 1.5:
            c = (s + e) / 2
            wins.append((max(0.0, c - 0.75), c + 0.75))
        else:
            t = s
            while t + 1.5 <= e + 0.25:
                wins.append((t, t + 1.5))
                t += 0.5
    sims = np.zeros(len(wins))
    for i, (s, e) in enumerate(wins):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        sims[i] = embed(raw[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)]) @ p
        if progress and i % 20 == 0:
            progress("내 목소리 찾는 중", i / max(1, len(wins)))
    centers = np.array([(s + e) / 2 for s, e in wins])

    word_sims = []
    for w in words:
        mid = (w.start + w.end) / 2
        cov = [sm for (s, e), sm in zip(wins, sims) if s <= mid <= e]
        word_sims.append(float(np.mean(cov)) if cov else float(sims[np.argmin(np.abs(centers - mid))]))
    word_sims = np.array(word_sims)

    thr = _two_means_threshold(word_sims)
    if thr is None:
        # 두 무리가 뚜렷하지 않음: 다른 사람이 통화했거나 녹음 상태가 많이 다름
        return False
    me = word_sims >= thr
    if me.mean() < 0.05 or me.mean() > 0.95 or word_sims[me].mean() < 0.35:
        return False
    for w, m in zip(words, me):
        w.spk = ME if m else OTHER
    return True


def which_is_me(words, raw: np.ndarray, profile: np.ndarray) -> Optional[int]:
    """이미 화자가 나뉜 words(예: 스테레오 채널 기준)에서 등록한 목소리에 가장 가까운 화자 번호."""
    p = profile.mean(0)
    p /= np.linalg.norm(p) + 1e-9
    runs: dict[int, list[tuple[float, float]]] = {}
    i = 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1].spk == words[i].spk:
            j += 1
        runs.setdefault(words[i].spk, []).append((words[i].start, words[j].end))
        i = j + 1
    score = {}
    for spk, rs in runs.items():
        rs = sorted(rs, key=lambda r: r[1] - r[0], reverse=True)[:6]
        sims = [embed(raw[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)]) @ p for s, e in rs if e - s >= 0.8]
        if sims:
            score[spk] = float(np.mean(sims))
    return max(score, key=score.get) if score else None
