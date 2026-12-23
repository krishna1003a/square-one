# Square One — IITG.ai Recruitment Task

- **Name:** Krishna
- **Roll Number:** 260107032

## Task 1: Chess Elo Prediction
The goal here was to guess both White's and Black's Elo ratings using only the chess moves and a bit of game info.

**What I did:**
- **Cleaned the messy data:** removed move numbers (`1.`, `2.`) from `moves_san`, dropped duplicate `game_id`s (keeping the most complete row), removed the `?` from provisional Elo ratings, and filtered out fake outliers (`-1`, `0`, `100`, `9999`) so ratings stayed in `800–1800`. I also fixed the messy `result` and `time_control` text, filled missing checkmate results using `#`, and rebuilt `num_moves` from `moves_uci`.
- **Feature engineering:** added chess features like castling timing, captures/checks/promotions, piece activity, opening vs middlegame vs endgame stats, center control, opening popularity, material balance/development at Moves 10 & 20, and blunder/volatility features from replaying the full games with `python-chess`. I also added TF-IDF + SVD features and 5-fold out-of-fold Ridge/SGD predictions on move sequences (full game, by phase, and tagged by phase + side).
- **Models:** used a 5-fold CV split and trained **LightGBM** (predicting White/Black directly + predicting average/diff Elo), **XGBoost**, and **CatBoost** with MAE loss. Finally, I blended all of them with weights found by grid search and clipped predictions to `[800, 1800]`.
- **Best Kaggle Leaderboard MAE:** **150.39**

## Task 2: Chess Bot (Bonus)
I built a simple, fast classical chess bot in `task2/bot.py` using only `python-chess` (no training data, no engines, no opening books, no lookup tables by position, and no pickle).
- It uses **Negamax with Alpha-Beta pruning**, **Iterative Deepening** with a `0.75s` timer (safely under the `1.0s` limit), **Move Ordering** (last best move, MVV-LVA captures, promotions, killer moves by depth), and **Quiescence Search** so it doesn't stop right before losing a piece.
- Positions are scored with standard piece values and middlegame/endgame square tables (Simplified Evaluation Function).

## Files
