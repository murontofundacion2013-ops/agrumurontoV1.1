# Disparo manual del reentrenamiento (útil para probar el circuito en local o Cloud Run)
param(
    [Parameter(Mandatory = $true)][string]$Url,
    [Parameter(Mandatory = $true)][string]$Token
)

$uri = "$($Url.TrimEnd('/'))/admin/retrain"
$response = Invoke-RestMethod -Method Post -Uri $uri -Headers @{ "x-admin-token" = $Token }
$response | ConvertTo-Json -Depth 6
