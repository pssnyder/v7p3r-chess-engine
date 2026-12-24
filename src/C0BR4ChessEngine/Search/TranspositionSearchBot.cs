using System;
using System.Collections.Generic;
using System.Threading;
using C0BR4ChessEngine.Core;
using C0BR4ChessEngine.Evaluation;

namespace C0BR4ChessEngine.Search
{
    /// <summary>
    /// Alpha-beta search with move ordering, quiescence search, and transposition table
    /// Transposition table caches previously computed positions to avoid re-search
    /// v3.3: Now supports adaptive depth based on time control
    /// </summary>
    public class TranspositionSearchBot : IChessBot
    {
        private readonly ViperEvaluator evaluator = new();
        private readonly TranspositionTable transpositionTable = new(100000); // 100K entries
        private long nodesSearched = 0;
        private long quiescenceNodes = 0;
        private int targetDepth = 6; // Target search depth (will be set dynamically based on time control)
        private List<Move> currentPV = new(); // Principal variation line
        private System.Diagnostics.Stopwatch searchClock = new();
        private TimeSpan searchLimit;
        private CancellationToken cancellationToken;
        private sealed class SearchTimeoutException : Exception { }

        private void CheckDeadline()
        {
            if (cancellationToken.IsCancellationRequested || searchClock.Elapsed >= searchLimit)
                throw new SearchTimeoutException();
        }

        public Move Think(Board board, TimeSpan timeLimit)
        {
            return Think(board, timeLimit, CancellationToken.None);
        }

        public Move Think(Board board, TimeSpan timeLimit, CancellationToken cancellationToken)
        {
            this.cancellationToken = cancellationToken;
            nodesSearched = 0;
            quiescenceNodes = 0;
            currentPV.Clear();
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            searchClock = stopwatch;
            searchLimit = timeLimit;
            
            // Safety check - ensure we have legal moves before searching
            var legalMoves = board.GetLegalMoves();
            if (legalMoves.Length == 0)
            {
                Console.WriteLine("info string No legal moves in position");
                return Move.NullMove;
            }
            
            Move bestMove = legalMoves[0];
            int bestScore = -50000;
            int lastCompletedDepth = 0;
            
            // Iterative deepening search up to target depth
            // Continue while we have time and haven't reached target depth
            for (int depth = 1; depth <= targetDepth; depth++)
            {
                // Check time before starting new depth iteration
                if (cancellationToken.IsCancellationRequested || stopwatch.Elapsed >= timeLimit)
                {
                    Console.WriteLine($"info string Time limit reached at depth {depth}, using depth {lastCompletedDepth} result");
                    break;
                }
                
                // Reserve some time for final iterations
                double timeUsedRatio = stopwatch.Elapsed.TotalMilliseconds / timeLimit.TotalMilliseconds;
                if (timeUsedRatio > 0.75 && depth > lastCompletedDepth + 1)
                {
                    Console.WriteLine($"info string 75% time used, stopping at depth {lastCompletedDepth}");
                    break;
                }
                    
                Move move;
                int score;
                List<Move> pv;
                try
                {
                    (move, score, pv) = SearchWithPV(board, depth);
                }
                catch (SearchTimeoutException)
                {
                    Console.WriteLine($"info string Search deadline reached, retaining completed depth {lastCompletedDepth}");
                    break;
                }
                
                if (move != Move.NullMove)
                {
                    bestMove = move;
                    bestScore = score;
                    currentPV = pv;
                    lastCompletedDepth = depth;
                    
                    // Output UCI info for this depth
                    var pvString = string.Join(" ", currentPV.Select(m => m.ToString()));
                    var elapsed = stopwatch.ElapsedMilliseconds;
                    var nps = elapsed > 0 ? (long)(nodesSearched * 1000 / elapsed) : 0;
                    
                    Console.WriteLine($"info depth {depth} score cp {bestScore} nodes {nodesSearched} nps {nps} time {elapsed} pv {pvString}");
                }
                
                // Break if we found a mate
                if (Math.Abs(bestScore) > 20000)
                {
                    Console.WriteLine($"info string Mate found at depth {depth}, stopping search");
                    break;
                }
            }
            
            stopwatch.Stop();
            
            // Final validation - ensure we return a legal move
            if (bestMove.IsNull || !IsMoveLegal(board, bestMove, legalMoves))
            {
                Console.WriteLine($"info string Warning: Invalid best move {bestMove}, using fallback");
                bestMove = legalMoves[0]; // Return any legal move as fallback
            }
            
            // Get transposition table statistics
            var (ttHits, ttStores, ttEntries) = transpositionTable.GetStatistics();
            
            // Final search summary
            Console.WriteLine($"info string Search completed: target depth {targetDepth}, reached depth {lastCompletedDepth}, nodes {nodesSearched}, qnodes {quiescenceNodes}, tthits {ttHits}");
            
            return bestMove;
        }

        private (Move bestMove, int bestScore, List<Move> pv) SearchWithPV(Board board, int depth)
        {
            var moves = board.GetLegalMoves();
            if (moves.Length == 0)
            {
                return (Move.NullMove, -50000, new List<Move>());
            }

            // Order moves for better alpha-beta pruning
            moves = MoveOrdering.OrderMoves(board, moves);

            Move bestMove = moves[0];
            int bestScore = -50000;
            List<Move> bestPV = new();

            // Check transposition table for a previous best move to try first
            if (transpositionTable.TryGetEntry(board, depth, -50000, 50000, out var ttEntry))
            {
                if (ttEntry.BestMove != Move.NullMove && IsMoveLegal(board, ttEntry.BestMove, moves))
                {
                    for (int i = 0; i < moves.Length; i++)
                    {
                        if (moves[i].Equals(ttEntry.BestMove))
                        {
                            (moves[0], moves[i]) = (moves[i], moves[0]);
                            break;
                        }
                    }
                }
            }

            foreach (var move in moves)
            {
                CheckDeadline();
                board.MakeMove(move);
                int score;
                List<Move> childPV;
                try
                {
                    (score, childPV) = AlphaBetaWithPV(board, depth - 1, -50000, -bestScore);
                }
                finally
                {
                    board.UnmakeMove();
                }
                score = -score;

                if (score > bestScore)
                {
                    bestScore = score;
                    bestMove = move;
                    bestPV = new List<Move> { move };
                    bestPV.AddRange(childPV);
                }
            }

            // Store the result in the transposition table
            transpositionTable.StoreEntry(board, depth, bestScore, bestMove, -50000, 50000);

            return (bestMove, bestScore, bestPV);
        }

        /// <summary>
        /// Check if a move from transposition table is still legal in current position
        /// </summary>
        private bool IsMoveLegal(Board board, Move move, Move[] legalMoves)
        {
            foreach (var legalMove in legalMoves)
            {
                if (move.Equals(legalMove))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Alpha-beta search with Principal Variation collection
        /// </summary>
        private (int score, List<Move> pv) AlphaBetaWithPV(Board board, int depth, int alpha, int beta)
        {
            CheckDeadline();
            nodesSearched++;

            // Check transposition table first
            if (transpositionTable.TryGetEntry(board, depth, alpha, beta, out var ttEntry))
            {
                return (ttEntry.Score, new List<Move>());
            }

            // Base case: enter quiescence search
            if (depth == 0)
            {
                int qScore = Quiescence(board, alpha, beta, 4);
                transpositionTable.StoreEntry(board, 0, qScore, Move.NullMove, alpha, beta);
                return (qScore, new List<Move>());
            }

            var moves = board.GetLegalMoves();
            
            // Check for terminal positions
            if (moves.Length == 0)
            {
                int terminalScore;
                if (board.IsInCheck())
                {
                    terminalScore = -30000 + (targetDepth - depth);
                }
                else
                {
                    terminalScore = 0;
                }
                
                transpositionTable.StoreEntry(board, depth, terminalScore, Move.NullMove, alpha, beta);
                return (terminalScore, new List<Move>());
            }

            // Order moves for better pruning
            moves = MoveOrdering.OrderMoves(board, moves);

            // If we have a cached best move from TT, try it first
            if (ttEntry.BestMove != Move.NullMove && IsMoveLegal(board, ttEntry.BestMove, moves))
            {
                for (int i = 0; i < moves.Length; i++)
                {
                    if (moves[i].Equals(ttEntry.BestMove))
                    {
                        (moves[0], moves[i]) = (moves[i], moves[0]);
                        break;
                    }
                }
            }

            int maxScore = alpha;
            Move bestMove = Move.NullMove;
            List<Move> bestPV = new();

            // Try each move
            foreach (var move in moves)
            {
                board.MakeMove(move);
                int score;
                List<Move> childPV;
                try
                {
                    (score, childPV) = AlphaBetaWithPV(board, depth - 1, -beta, -maxScore);
                }
                finally
                {
                    board.UnmakeMove();
                }
                score = -score;

                if (score > maxScore)
                {
                    maxScore = score;
                    bestMove = move;
                    bestPV = new List<Move> { move };
                    bestPV.AddRange(childPV);
                }

                // Alpha-beta cutoff
                if (maxScore >= beta)
                {
                    transpositionTable.StoreEntry(board, depth, maxScore, bestMove, alpha, beta);
                    return (beta, bestPV);
                }
            }

            // Store the search result
            transpositionTable.StoreEntry(board, depth, maxScore, bestMove, alpha, beta);
            return (maxScore, bestPV);
        }

        /// <summary>
        /// Alpha-beta search with transposition table lookups
        /// </summary>
        private int AlphaBeta(Board board, int depth, int alpha, int beta)
        {
            CheckDeadline();
            nodesSearched++;

            // Check transposition table first
            if (transpositionTable.TryGetEntry(board, depth, alpha, beta, out var ttEntry))
            {
                return ttEntry.Score;
            }

            // Base case: enter quiescence search
            if (depth == 0)
            {
                int qScore = Quiescence(board, alpha, beta, 4);
                // Store quiescence result in TT with depth 0
                transpositionTable.StoreEntry(board, 0, qScore, Move.NullMove, alpha, beta);
                return qScore;
            }

            var moves = board.GetLegalMoves();
            
            // Check for terminal positions
            if (moves.Length == 0)
            {
                int terminalScore;
                if (board.IsInCheck())
                {
                    // Checkmate - return very negative score, adjusted for depth to prefer quicker mates
                    terminalScore = -30000 + (targetDepth - depth);
                }
                else
                {
                    // Stalemate
                    terminalScore = 0;
                }
                
                // Store terminal result
                transpositionTable.StoreEntry(board, depth, terminalScore, Move.NullMove, alpha, beta);
                return terminalScore;
            }

            // Order moves for better pruning
            moves = MoveOrdering.OrderMoves(board, moves);

            // If we have a cached best move from TT, try it first
            if (ttEntry.BestMove != Move.NullMove && IsMoveLegal(board, ttEntry.BestMove, moves))
            {
                for (int i = 0; i < moves.Length; i++)
                {
                    if (moves[i].Equals(ttEntry.BestMove))
                    {
                        (moves[0], moves[i]) = (moves[i], moves[0]);
                        break;
                    }
                }
            }

            int maxScore = alpha;
            Move bestMove = Move.NullMove;

            // Try each move
            foreach (var move in moves)
            {
                board.MakeMove(move);
                int score;
                try
                {
                    score = -AlphaBeta(board, depth - 1, -beta, -maxScore);
                }
                finally
                {
                    board.UnmakeMove();
                }

                if (score > maxScore)
                {
                    maxScore = score;
                    bestMove = move;
                }

                // Alpha-beta cutoff
                if (maxScore >= beta)
                {
                    // Store the cutoff result
                    transpositionTable.StoreEntry(board, depth, maxScore, bestMove, alpha, beta);
                    return beta; // Fail-high (beta cutoff)
                }
            }

            // Store the search result
            transpositionTable.StoreEntry(board, depth, maxScore, bestMove, alpha, beta);
            return maxScore;
        }

        /// <summary>
        /// Quiescence search - search only captures and checks until position is "quiet"
        /// </summary>
        private int Quiescence(Board board, int alpha, int beta, int depth)
        {
            CheckDeadline();
            quiescenceNodes++;
            bool inCheck = board.IsInCheck();
            var moves = board.GetLegalMoves();
            if (moves.Length == 0)
                return inCheck ? -30000 : 0;

            if (depth <= 0)
                return evaluator.Evaluate(board);

            if (!inCheck)
            {
                int standPat = evaluator.Evaluate(board);
                if (standPat >= beta)
                    return beta;
                if (standPat > alpha)
                    alpha = standPat;

                moves = GetTacticalMoves(board, moves);
            }

            moves = MoveOrdering.OrderMoves(board, moves);

            foreach (var move in moves)
            {
                board.MakeMove(move);
                int score;
                try
                {
                    score = -Quiescence(board, -beta, -alpha, depth - 1);
                }
                finally
                {
                    board.UnmakeMove();
                }

                if (score >= beta)
                    return beta;

                if (score > alpha)
                    alpha = score;
            }

            return alpha;
        }

        /// <summary>
        /// Get only tactical moves for quiescence search
        /// </summary>
        private Move[] GetTacticalMoves(Board board, Move[] allMoves)
        {
            var tacticalMoves = new List<Move>();

            foreach (var move in allMoves)
            {
                if (move.IsCapture || move.IsEnPassant || move.IsPromotion)
                {
                    tacticalMoves.Add(move);
                    continue;
                }
                CheckDeadline();
                board.MakeMove(move);
                bool givesCheck;
                try
                {
                    givesCheck = board.IsInCheck();
                }
                finally
                {
                    board.UnmakeMove();
                }
                if (givesCheck)
                {
                    tacticalMoves.Add(move);
                }
            }

            return tacticalMoves.ToArray();
        }

        /// <summary>
        /// Set the target search depth for the engine
        /// This is now the TARGET depth we aim to reach given time constraints
        /// </summary>
        public void SetDepth(int depth)
        {
            targetDepth = Math.Max(1, Math.Min(depth, 16)); // Allow up to depth 16 for classical games
        }

        /// <summary>
        /// Get current search statistics
        /// </summary>
        public long GetNodesSearched() => nodesSearched;
        
        /// <summary>
        /// Get quiescence search statistics
        /// </summary>
        public long GetQuiescenceNodes() => quiescenceNodes;

        /// <summary>
        /// Clear the transposition table (useful between games)
        /// </summary>
        public void ClearTranspositionTable()
        {
            transpositionTable.Clear();
        }
    }
}
