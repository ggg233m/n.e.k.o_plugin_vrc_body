<#
.SYNOPSIS
  启动 X-AnyLabeling（官方发行版）打开本项目的可见区域标注工程。
.DESCRIPTION
  使用本机已安装的官方发行版 F:/x-anylabeling/X-AnyLabeling.exe（4.3.1）。
  打开 G:/vrc_annotation/xany 工程（300 帧，已迁移现有标注）。

  本脚本会自动带上 classes.txt，七类标签出现在下拉菜单里并按类别配色。

  注意：官方发行版的"上传"菜单里没有属性文件入口，
  object 的 interactive / noncollidable 请用命令行改：
    research/tools/annotate_regions.py xany-setattr
  或者在 object 的「标签描述」里写 interactive / noncollidable（实测会被保留）。
.NOTES
  本机 .ps1 没有文件关联，双击不会执行；请双击同目录的 .cmd，
  或在 PowerShell 7 里运行本脚本。
.EXAMPLE
  .\annotate-xany.ps1
  .\annotate-xany.ps1 -Project "G:\vrc_annotation\xany2"
#>
[CmdletBinding()]
param(
    [string]$Project = "G:\vrc_annotation\xany",
    [string]$Exe     = "F:\x-anylabeling\X-AnyLabeling.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Exe)) {
    Write-Host "[错误] 找不到 X-AnyLabeling 官方发行版：" -ForegroundColor Red
    Write-Host "  $Exe"
    exit 1
}

$images = Join-Path $Project "images"
if (-not (Test-Path $images)) {
    Write-Host "[错误] 工程目录里没有 images/：" -ForegroundColor Red
    Write-Host "  $images"
    Write-Host "先生成工程：research/tools/annotate_regions.py to-xany"
    exit 1
}

$classes = Join-Path $Project "classes.txt"
$n = (Get-ChildItem $images -Filter "*.jpg").Count
$m = (Get-ChildItem $images -Filter "*.json").Count

Write-Host "X-AnyLabeling 4.3.1（官方发行版）" -ForegroundColor Green
Write-Host "  exe     : $Exe"
Write-Host "  工程    : $Project"
Write-Host "  图像    : $n 张"
Write-Host "  标签JSON: $m 个"
Write-Host "  标签类别: $classes"
Write-Host ""
Write-Host "object 的 interactive / noncollidable 有两条路：" -ForegroundColor Yellow
Write-Host "  A) research/tools/annotate_regions.py xany-setattr" -ForegroundColor Yellow
Write-Host "  B) 选中 object，在「标签描述」里写 interactive 或 noncollidable" -ForegroundColor Yellow
Write-Host "（官方发行版的上传菜单里没有属性文件入口）" -ForegroundColor DarkGray
Write-Host ""

$argsList = @("--filename", $images, "--nodata")
if (Test-Path $classes) { $argsList += @("--labels", $classes) }
& $Exe @argsList
