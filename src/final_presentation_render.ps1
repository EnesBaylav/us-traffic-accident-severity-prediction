param(
    [Parameter(Mandatory=$true)][string]$Deck,
    [Parameter(Mandatory=$true)][string]$Images,
    [Parameter(Mandatory=$true)][string]$Pdf,
    [Parameter(Mandatory=$true)][string]$Receipt
)
$ErrorActionPreference = 'Stop'
$watch = [System.Diagnostics.Stopwatch]::StartNew()
$deckPath = (Resolve-Path -LiteralPath $Deck).Path
$null = New-Item -Path $Images -ItemType Directory -Force
$imagesPath = (Resolve-Path -LiteralPath $Images).Path
$app = New-Object -ComObject PowerPoint.Application
$presentation = $null
$issues = [System.Collections.Generic.List[object]]::new()
function Check-TextBox($frame, $height, $width, $number, $context) {
    if ($frame.HasText -ne -1) { return }
    $text = $frame.TextRange
    $availableHeight = $height - $frame.MarginTop - $frame.MarginBottom
    $availableWidth = $width - $frame.MarginLeft - $frame.MarginRight
    if ($text.BoundHeight -gt ($availableHeight + 1.5) -or $text.BoundWidth -gt ($availableWidth + 2)) {
        $issues.Add([ordered]@{slide=$number; object=$context; text=$text.Text; bound_h=$text.BoundHeight; avail_h=$availableHeight; bound_w=$text.BoundWidth; avail_w=$availableWidth})
    }
}
try {
    $presentation = $app.Presentations.Open($deckPath, -1, 0, 0)
    for ($i=1; $i -le $presentation.Slides.Count; $i++) {
        $slide = $presentation.Slides.Item($i)
        $slide.Export((Join-Path $imagesPath ('Slide{0:D3}.PNG' -f $i)), 'PNG', 1600, 900)
        foreach ($shape in $slide.Shapes) {
            if ($shape.HasTable -eq -1) {
                $table = $shape.Table
                for ($row=1; $row -le $table.Rows.Count; $row++) {
                    for ($col=1; $col -le $table.Columns.Count; $col++) {
                        $cell = $table.Cell($row,$col).Shape
                        Check-TextBox $cell.TextFrame2 $cell.Height $cell.Width $i "table row $row column $col"
                    }
                }
            } elseif ($shape.HasTextFrame -eq -1) {
                Check-TextBox $shape.TextFrame2 $shape.Height $shape.Width $i $shape.Name
            }
        }
    }
    $pdfStatus = 'EXPORTED'
    try { $presentation.SaveCopyAs($Pdf, 32) } catch { $pdfStatus = $_.Exception.Message }
    [ordered]@{engine='Microsoft PowerPoint COM'; version=$app.Version; slides=$presentation.Slides.Count; text_overflow_candidates=$issues.ToArray(); pdf=$pdfStatus; seconds=$watch.Elapsed.TotalSeconds; pptx_sha256=(Get-FileHash -LiteralPath $deckPath -Algorithm SHA256).Hash} |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Receipt -Encoding utf8
} finally {
    if ($null -ne $presentation) { $presentation.Close() }
    if ($app.Presentations.Count -eq 0) { $app.Quit() }
}
