-- Only this ticker's previous 20 sessions enter the baseline. A missing row
-- cannot silently convert a 20-session window into a longer calendar span.
WITH prices AS (
  SELECT symbol, date, session_id, valid, volume,
         100.0 * (close / open - 1.0) AS intraday,
         100.0 * (high - low) / open AS range_pct
  FROM quotes
), windows AS (
  SELECT *,
         SUM(valid) OVER history AS good_days,
         AVG(volume) OVER history AS prior_volume,
         AVG(ABS(intraday)) OVER history AS prior_move,
         LAG(session_id, 20) OVER ticker AS first_session,
         LEAD(session_id) OVER ticker AS next_session,
         LEAD(valid) OVER ticker AS next_valid,
         LEAD(date) OVER ticker AS next_date,
         LEAD(intraday) OVER ticker AS next_return
  FROM prices
  WINDOW ticker AS (PARTITION BY symbol ORDER BY session_id),
         history AS (ticker ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)
), signals AS (
  SELECT *, 1.0 * volume / prior_volume AS rel_volume,
         NTILE(5) OVER (PARTITION BY date ORDER BY prior_move, symbol) AS quintile
  FROM windows
  WHERE valid = 1 AND good_days = 20 AND session_id - first_session = 20
)
-- Rank signals before checking for an observed outcome. A stock cannot
-- change today's risk buckets by disappearing tomorrow.
SELECT symbol, date, next_date, intraday, range_pct, prior_move, rel_volume,
       quintile, next_return
FROM signals
WHERE next_valid = 1 AND next_session = session_id + 1
ORDER BY date, symbol
