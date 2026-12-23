-- Cloudflare D1 (SQLite) schema for Quiet Voice / Sub-vocalization Shadow Mode

CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  last_activity_at TEXT NOT NULL,
  report_sent_at TEXT
);

CREATE TABLE IF NOT EXISTS utterances (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  split TEXT NOT NULL,
  capture_tier TEXT NOT NULL DEFAULT 'clean',
  stt_text TEXT NOT NULL DEFAULT '',
  ground_truth_text TEXT NOT NULL DEFAULT '',
  stt_was_edited INTEGER NOT NULL DEFAULT 0,
  lip_pred_personal TEXT NOT NULL DEFAULT '',
  lip_word_acc_personal REAL,
  lip_cer_personal REAL,
  visible_ratio REAL NOT NULL DEFAULT 0.0,
  avg_brightness REAL NOT NULL DEFAULT 0.0,
  duration_s REAL NOT NULL DEFAULT 0.0,
  latency_s REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_utterances_created_at ON utterances (created_at);
CREATE INDEX IF NOT EXISTS idx_utterances_session_id ON utterances (session_id);

CREATE TABLE IF NOT EXISTS confusions (
  predicted_word TEXT NOT NULL,
  truth_word TEXT NOT NULL,
  count INTEGER NOT NULL DEFAULT 1,
  last_seen TEXT NOT NULL,
  PRIMARY KEY (predicted_word, truth_word)
);

CREATE TABLE IF NOT EXISTS milestones_sent (
  metric_name TEXT NOT NULL,
  threshold_pct INTEGER NOT NULL,
  achieved_pct REAL NOT NULL,
  sample_count INTEGER NOT NULL,
  sent_at TEXT NOT NULL,
  PRIMARY KEY (metric_name, threshold_pct)
);

CREATE TABLE IF NOT EXISTS daily_reports_sent (
  report_date TEXT PRIMARY KEY,
  sent_at TEXT NOT NULL
);
