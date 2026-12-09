# -*- mode: python ; coding: utf-8 -*-
# 빌드:  pyinstaller --noconfirm CallTranscriber.spec
from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "sherpa_onnx", "tkinterdnd2", "av"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
datas += [("app.ico", ".")]   # 창 아이콘

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + ["transcriber", "extract", "voice"],
    excludes=["torch", "tensorflow", "matplotlib", "IPython", "pytest", "PIL"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CallTranscriber",
    console=False,          # 검은 콘솔 창 없이 실행
    upx=False,              # UPX 압축은 백신 오탐을 늘리므로 쓰지 않는다
    icon="app.ico",
    version="version_info.txt",  # 파일 속성에 제품명·버전 표시 (백신 오탐 감소)
)
coll = COLLECT(exe, a.binaries, a.datas, name="CallTranscriber", upx=False)
