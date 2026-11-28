using System.Diagnostics;
using System.Reflection;
using C0BR4ChessEngine.Core;
using C0BR4ChessEngine.Evaluation;
using C0BR4ChessEngine.Search;

MagicBitboards.Initialize();
var bot = new TranspositionSearchBot();
const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
var type = typeof(TranspositionSearchBot);
type.GetField("searchClock", flags)!.SetValue(bot, Stopwatch.StartNew());
type.GetField("searchLimit", flags)!.SetValue(bot, TimeSpan.FromMinutes(2));
var search = type.GetMethod("Quiescence", flags)!;
var tactical = type.GetMethod("GetTacticalMoves", flags)!;
int Quiescence(Board board, int depth) =>
    (int)search.Invoke(bot, new object[] { board, -50000, 50000, depth })!;

var mate = new Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
var stalemate = new Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
if (Quiescence(mate, 0) != -30000 || Quiescence(stalemate, 0) != 0)
    throw new Exception("Incorrect terminal score at quiescence horizon");

var check = new Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1");
string before = check.GetFEN();
var evaluator = new ViperEvaluator();
int best = -50000;
foreach (var move in check.GetLegalMoves())
{
    check.MakeMove(move);
    best = Math.Max(best, -evaluator.Evaluate(check));
    check.UnmakeMove();
}
if (Quiescence(check, 1) != best || check.GetFEN() != before)
    throw new Exception("Incorrect check evasions or board restoration");

foreach (var (fen, expected) in new[] {
    ("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2e7"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q")
})
{
    var board = new Board(fen);
    before = board.GetFEN();
    var moves = (Move[])tactical.Invoke(bot, new object[] { board, board.GetLegalMoves() })!;
    if (!moves.Any(move => move.ToString() == expected) || board.GetFEN() != before)
        throw new Exception($"Missing {expected} or board not restored");
}
Console.WriteLine("PASS: terminal horizon, check evasions, quiet checks, en passant, promotions");
