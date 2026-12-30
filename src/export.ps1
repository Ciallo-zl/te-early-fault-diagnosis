$ErrorActionPreference = 'Stop'
$docPath = (Resolve-Path -LiteralPath 'TE_Report.docx').Path
$pdfPath = [System.IO.Path]::ChangeExtension($docPath,'pdf')
$word = New-Object -ComObject Word.Application
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $doc = $word.Documents.Open($docPath,$false,$true,$false)
    try {
        $doc.Repaginate()
        $doc.ExportAsFixedFormat($pdfPath,17)
        Write-Output ($doc.ComputeStatistics(2))
    } finally { $doc.Close(0) }
} finally { $word.Quit() }
