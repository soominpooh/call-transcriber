# -*- mode: python ; coding: utf-8 -*-
# 빌드:  pyinstaller --noconfirm CallTranscriber.spec
from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "sherpa_onnx", "tkinterdnd2", "av"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + ["transcriber", "extract"],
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
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="CallTranscriber", upx=False)
