-- Adds fields sourced from the KOA synthetic dataset:
-- demographics, occupation risk, location/GPS, and risk-factor toggles.

ALTER TABLE patients
  ADD COLUMN IF NOT EXISTS sex SMALLINT,              -- 1 = male, 0 = female
  ADD COLUMN IF NOT EXISTS height_m REAL,
  ADD COLUMN IF NOT EXISTS weight_kg REAL,
  ADD COLUMN IF NOT EXISTS occupation_risk_level REAL,
  ADD COLUMN IF NOT EXISTS state VARCHAR(100),
  ADD COLUMN IF NOT EXISTS district VARCHAR(100),
  ADD COLUMN IF NOT EXISTS latitude REAL,
  ADD COLUMN IF NOT EXISTS longitude REAL,
  ADD COLUMN IF NOT EXISTS elevation_m REAL;

ALTER TABLE screenings
  ADD COLUMN IF NOT EXISTS squat_toilet SMALLINT,      -- 1 = yes, 0 = no
  ADD COLUMN IF NOT EXISTS diet_adequate SMALLINT,
  ADD COLUMN IF NOT EXISTS hypertension SMALLINT,
  ADD COLUMN IF NOT EXISTS diabetes SMALLINT;
