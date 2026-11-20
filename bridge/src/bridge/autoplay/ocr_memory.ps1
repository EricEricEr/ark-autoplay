<# 复用Windows OCR；图像仅经标准输入与内存流传入，不落盘。 #>
param([switch]$Stream)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$genericAwait = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod } |
    Select-Object -First 1
function Await($Operation, [Type]$ResultType) {
    $task = $genericAwait.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.Wait()
    return $task.Result
}
$language = [Windows.Globalization.Language]::new('zh-Hans')
$engine = if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($language)) {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
} else {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) { throw 'No existing Windows OCR language is available.' }
function Read-OcrRequest($request) {
  $results = @{}
  foreach ($image in $request.images) {
    $memory = $null
    $stream = $null
    $bitmap = $null
    try {
        $memory = [System.IO.MemoryStream]::new([Convert]::FromBase64String($image.png))
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($memory)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync(
            [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
            [Windows.Graphics.Imaging.BitmapAlphaMode]::Ignore
        )) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $recognized = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $results[$image.name] = $recognized.Text
    } finally {
        if ($null -ne $bitmap) { $bitmap.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
        if ($null -ne $memory) { $memory.Dispose() }
    }
  }
  return @{ text = $results; language = $engine.RecognizerLanguage.LanguageTag; saved_images = 0 }
}
if ($Stream) {
    while ($null -ne ($line = [Console]::In.ReadLine())) {
        try {
            $reply = Read-OcrRequest ($line | ConvertFrom-Json)
        } catch {
            $reply = @{ error = $_.Exception.Message }
        }
        [Console]::Out.WriteLine(($reply | ConvertTo-Json -Depth 5 -Compress))
    }
} else {
    Read-OcrRequest ([Console]::In.ReadToEnd() | ConvertFrom-Json) | ConvertTo-Json -Depth 5 -Compress
}
