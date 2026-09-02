# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files('rapidocr', include_py_files=False)
datas += collect_data_files('unidic_lite', include_py_files=False)
datas += [( 'neocr/data', 'neocr/data' )]
datas += [( 'neocr/engines/_data', 'neocr/engines/_data' )]
datas += [( 'neocr/engines/_vendor/yomitoku/resource', 'neocr/engines/_vendor/yomitoku/resource' )]
hiddenimports = collect_submodules('pynputfix')
hiddenimports += collect_submodules('pystrayfix')
hiddenimports += collect_submodules('desktop_notifier')
hiddenimports += collect_submodules('PIL')
hiddenimports += collect_submodules('neocr')
hiddenimports += collect_submodules('neocr.inputs')
hiddenimports += collect_submodules('neocr.processing')
hiddenimports += collect_submodules('neocr.engines')
hiddenimports += collect_submodules('neocr.engines.detectors')
hiddenimports += collect_submodules('neocr.engines.recognizers')
hiddenimports += collect_submodules('neocr.engines.unified')

a = Analysis(
    ['neocr/__main__.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='neocr',
    debug=False,
    bootloader_ignore_signals=False,
    strip=True,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory='data',
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=True,
    upx=False,
    upx_exclude=[],
    name='neocr',
)
