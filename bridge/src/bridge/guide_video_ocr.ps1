<# 用既有Windows OCR读取攻略视频分析帧，输出未复核文本及坐标，不生成动作真值。 #>
param(
    [Parameter(Mandatory = $true)][string]$Analysis,
    [double]$Scale = 2
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapTransform, Windows.Foundation, ContentType = WindowsRuntime]
$genericAwait = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod } |
    Select-Object -First 1
function Await($Operation, [Type]$ResultType) {
    $task = $genericAwait.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.Wait()
    return $task.Result
}
$directory = (Resolve-Path -LiteralPath $Analysis).Path
$rootPrefix = $directory.TrimEnd('\') + '\'
$destination = Join-Path $directory 'ocr.jsonl'
$attempt = 1
while (Test-Path -LiteralPath $destination) {
    $attempt++
    $destination = Join-Path $directory "ocr-attempt-$attempt.jsonl"
}
if ($Scale -le 0 -or [double]::IsInfinity($Scale) -or [double]::IsNaN($Scale)) {
    throw 'Scale must be finite and positive.'
}
$language = [Windows.Globalization.Language]::new('zh-Hans')
$engine = if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($language)) {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
} else {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) { throw 'No existing OCR language is available.' }
$encoding = [System.Text.UTF8Encoding]::new($false)
$writer = [System.IO.StreamWriter]::new($destination, $false, $encoding)
$done = 0
$failed = 0
try {
    foreach ($line in [System.IO.File]::ReadLines((Join-Path $directory 'frames.jsonl'))) {
        $frame = $line | ConvertFrom-Json
        $row = [ordered]@{
            schema = 'guide_video_ocr/1'
            frame_id = $frame.frame_id
            t_ms = $frame.t_ms
            frame_sha256 = $frame.sha256
            method = 'windows_ocr_unreviewed'
            language = $engine.RecognizerLanguage.LanguageTag
            confidence = $null
        }
        $stream = $null
        $fileStream = $null
        $bitmap = $null
        $stage = 'open_frame'
        try {
            $path = [System.IO.Path]::GetFullPath((Join-Path $directory $frame.path))
            if (-not $path.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw 'Frame path escaped the analysis directory.'
            }
            $fileStream = [System.IO.File]::OpenRead($path)
            $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fileStream)
            $stage = 'decode_frame'
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $factor = [Math]::Min($Scale, [Windows.Media.Ocr.OcrEngine]::MaxImageDimension / [Math]::Max($decoder.PixelWidth, $decoder.PixelHeight))
            $transform = [Windows.Graphics.Imaging.BitmapTransform]::new()
            $transform.ScaledWidth = [uint32][Math]::Round($decoder.PixelWidth * $factor)
            $transform.ScaledHeight = [uint32][Math]::Round($decoder.PixelHeight * $factor)
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync(
                [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
                [Windows.Graphics.Imaging.BitmapAlphaMode]::Ignore,
                $transform,
                [Windows.Graphics.Imaging.ExifOrientationMode]::IgnoreExifOrientation,
                [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage
            )) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $stage = 'recognize_frame'
            $recognized = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $row.text = $recognized.Text
            $row.lines = @($recognized.Lines | ForEach-Object {
                @{
                    text = $_.Text
                    words = @($_.Words | ForEach-Object {
                        @{
                            text = $_.Text
                            box = @(
                                ($_.BoundingRect.X / $factor),
                                ($_.BoundingRect.Y / $factor),
                                ($_.BoundingRect.Width / $factor),
                                ($_.BoundingRect.Height / $factor)
                            )
                        }
                    })
                }
            })
            $row.coordinate_space = 'original_analysis_frame_pixels'
            $done++
        } catch {
            $row.error = $_.Exception.ToString()
            $row.error_stage = $stage
            $failed++
        } finally {
            if ($null -ne $bitmap) { $bitmap.Dispose() }
            if ($null -ne $stream) { $stream.Dispose() }
            if ($null -ne $fileStream) { $fileStream.Dispose() }
        }
        $writer.WriteLine(($row | ConvertTo-Json -Depth 12 -Compress))
        if (($done + $failed) % 20 -eq 0) {
            $writer.Flush()
            Write-Output "OCR frames=$done failed=$failed"
        }
    }
} finally {
    $writer.Dispose()
}
$report = @{
    schema = 'guide_video_ocr_report/1'
    recognized_frames = $done
    failed_frames = $failed
    language = $engine.RecognizerLanguage.LanguageTag
    tactical_action_labels = 0
    output_file = [System.IO.Path]::GetFileName($destination)
}
[System.IO.File]::WriteAllText((Join-Path $directory 'ocr-report.json'), ($report | ConvertTo-Json), $encoding)
Write-Output ($report | ConvertTo-Json -Compress)
