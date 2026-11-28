param(
    [string]$Engine = "$PSScriptRoot\..\src\bin\Release\net6.0\win-x64\C0BR4_v4.0.exe"
)

$ErrorActionPreference = 'Stop'
$commands = @(
    'position startpos', 'perft', 'perft 4', 'perft 1',
    'position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    'perft 3', 'go movetime 100', 'perft 2',
    'go movetime 100', 'perft 2',
    'go depth 16 movetime 1', 'go movetime 150',
    'position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 30',
    'go movetime 150',
    'position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1', 'perft 4',
    'position fen r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1', 'perft 3',
    'position fen rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8', 'perft 3',
    'quit'
)
$output = ($commands | & $Engine 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) { throw "Engine failed: $output" }
foreach ($required in @(
    'Depth 0: 1 nodes', 'Depth 1: 20 nodes', 'Depth 2: 400 nodes',
    'Depth 3: 8902 nodes', 'Perft(4): 197281 nodes', 'Perft(3): 97862 nodes',
    'Perft(4): 43238 nodes', 'Perft(3): 9467 nodes', 'Perft(3): 62379 nodes'
)) {
    if (-not $output.Contains($required)) { throw "Missing $required`n$output" }
}
if ([regex]::Matches($output, 'Perft\(2\): 2039 nodes').Count -ne 2) {
    throw "Board not restored after interrupted searches:`n$output"
}
if ([regex]::Matches($output, '(?m)^bestmove [a-h][1-8][a-h][1-8][qrbn]?$').Count -ne 5) {
    throw "Expected five completed UCI responses:`n$output"
}
if ([regex]::Matches($output, 'Time allocation: 100ms').Count -ne 2) {
    throw "Fixed movetime allocation changed with game phase:`n$output"
}
if (-not $output.Contains('Search deadline reached')) {
    throw "Deadline interruption was not exercised:`n$output"
}
foreach ($allocation in @(1, 50, 100)) {
    if ($output -notmatch "Time allocation: ${allocation}ms") {
        throw "Expected fixed-time allocation ${allocation}ms:`n$output"
    }
}
Write-Output 'PASS: five perft positions; deadline interruption; board restoration'
