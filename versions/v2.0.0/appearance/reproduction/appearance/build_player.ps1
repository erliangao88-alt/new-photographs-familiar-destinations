param([string]$Thor="C:/Users/Public/Robotics/AI2THOR",[switch]$Audit)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$stock=Join-Path $Thor "builds/ithor_locobot_v2"
$destination=if ($Audit) {"audit_player"} else {"player"}
if (!(Test-Path $destination)) { Copy-Item -LiteralPath $stock -Destination $destination -Recurse }
$managed=(Resolve-Path "$destination/AI2THOR_Data/Managed").Path
$csc="$env:WINDIR/Microsoft.NET/Framework64/v4.0.30319/csc.exe"
$cs10=Join-Path $Thor "Unity/2020.3.25f1/Editor/Data/MonoBleedingEdge/lib/mono/gac/Mono.Cecil/0.10.0.0__0738eb9f132ed756/Mono.Cecil.dll"
Copy-Item -LiteralPath $cs10 -Destination Mono.Cecil.dll -Force
& $csc /nologo /target:exe /reference:Mono.Cecil.dll /out:AddStudyAction.exe AddStudyAction.cs
if ($LASTEXITCODE) {throw 'Builder compilation failed'}
$unityCsc=Join-Path $Thor "Unity/2020.3.25f1/Editor/Data/Tools/Roslyn/csc.exe"
$refs=@("mscorlib","netstandard","UnityEngine.CoreModule","AI2-THOR-Base","UnityEngine","System","System.Core","UnityEngine.PhysicsModule") | ForEach-Object {"/r:$managed/$_.dll"}
$define=if ($Audit.IsPresent) {"/define:STUDY_AUDIT"} else {"/define:STUDY_RENDER"}
& $unityCsc /nologo /nostdlib /target:library $refs $define "/out:$managed/StudyMaterials.dll" StudyMaterials.cs
if ($LASTEXITCODE) { throw 'Unity material helper compilation failed' }
$variant=if ($Audit.IsPresent) {"audit"} else {"normal"}
& "$Thor/Unity/2020.3.25f1/Editor/Data/MonoBleedingEdge/bin/mono.exe" ./AddStudyAction.exe "$stock/AI2THOR_Data/Managed/AI2-THOR-Base.dll" "$managed/StudyMaterials.dll" "$managed/AI2-THOR-Base.dll" $variant
if ($LASTEXITCODE) { throw 'Failed to add study action to private copy' }




