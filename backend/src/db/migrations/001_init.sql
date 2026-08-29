-- Initial schema for OA screening tool
-- Run via: npm run migrate

CREATE TABLE IF NOT EXISTS healthcare_workers (
  id SERIAL PRIMARY KEY,
  name VARCHAR(150) NOT NULL,
  phc_center VARCHAR(150),
  role VARCHAR(50) DEFAULT 'field_worker',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS patients (
  id SERIAL PRIMARY KEY,
  name VARCHAR(150) NOT NULL,
  age INT,
  gender VARCHAR(20),
  occupation VARCHAR(100),
  location VARCHAR(150),
  language_pref VARCHAR(20) DEFAULT 'en',
  recorded_by INT REFERENCES healthcare_workers(id),
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS screenings (
  id SERIAL PRIMARY KEY,
  patient_id INT REFERENCES patients(id) ON DELETE CASCADE,
  pain_score INT CHECK (pain_score BETWEEN 0 AND 10),
  mobility_score INT CHECK (mobility_score BETWEEN 0 AND 10),
  gait_data JSONB,
  risk_tier VARCHAR(20),        -- 'low' | 'moderate' | 'high'
  severity_score NUMERIC(5,2),
  notes TEXT,
  synced_from_offline BOOLEAN DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_screenings_patient_id ON screenings(patient_id);
CREATE INDEX IF NOT EXISTS idx_patients_location ON patients(location);
