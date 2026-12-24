# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path().absolute()))
from neocr import __version__, __version_string__

datas = [( 'neocr/data', 'neocr/data' )]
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
hiddenimports += collect_submodules('neocr.engines.masks')
hiddenimports += collect_submodules('neocr.engines.unified')

info_plist = {
    'CFBundleShortVersionString': __version_string__,
    'CFBundleVersion': __version_string__,
    'CFBundleSupportedPlatforms': ['MacOSX'],
    'NSHumanReadableCopyright': '©2026 Aurora Wright and contributors',
    'LSMinimumSystemVersion': '10.15',
    'LSApplicationCategoryType': 'public.app-category.utilities',
    'LSUIElement': 1,
    'LSMultipleInstancesProhibited': 1,
}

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
app = BUNDLE(
    coll,
    name='neocr.app',
    icon='neocr/data/icon.png',
    bundle_identifier='com.aury.neocr',
    info_plist=info_plist,
)
