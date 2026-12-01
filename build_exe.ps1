param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '发布'),
    [string]$BuildDirectory = (Join-Path $env:TEMP 'codex-whitebox-exe-build')
)
$ErrorActionPreference = 'Stop'
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $Python)) { throw '请先建立 .venv 并安装 requirements.txt 和 PyInstaller。' }
New-Item -ItemType Directory -Force -Path $OutputDirectory,$BuildDirectory | Out-Null
$PackArgs = @(
    '-m','PyInstaller','--noconfirm','--onedir','--windowed','--name','白模复刻',
    '--distpath',$OutputDirectory,'--workpath',(Join-Path $BuildDirectory 'work'),'--specpath',$BuildDirectory,
    '--additional-hooks-dir',(Join-Path $PSScriptRoot 'pyinstaller_hooks'),
    '--collect-all','mediapipe','--collect-data','cv2',
    '--add-binary',((Join-Path $PSScriptRoot '.venv\Lib\site-packages\av.libs\*') + ';av.libs'),
    '--exclude-module','pytest','--exclude-module','IPython','--exclude-module','scipy',
    '--add-data',((Join-Path $PSScriptRoot 'build_scene.py') + ';.'),
    '--add-data',((Join-Path $PSScriptRoot 'build_spatial_scene.py') + ';.'),
    '--add-data',((Join-Path $PSScriptRoot 'spatial_actor.py') + ';.'),
    '--add-data',((Join-Path $PSScriptRoot 'render_stage_preview.py') + ';.'),
    (Join-Path $PSScriptRoot 'desktop_entry.py')
)
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python @PackArgs
    if ($LASTEXITCODE) { throw "PyInstaller exit code: $LASTEXITCODE" }
} finally {
    Pop-Location
}
