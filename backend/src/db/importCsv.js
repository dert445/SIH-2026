// Imports demo patients from the sampled KOA dataset CSV
// (src/db/data/koa_sample_100.csv) into the patients and screenings
// tables. Run with: npm run import-csv
//
// Notes on the mapping:
// - The dataset's patient_id (e.g. KOA_000001) is anonymized data, not a
//   real name — a realistic regional name is generated instead (see
//   nameGenerator.js) and the original ID is kept in the screening's
//   notes field for traceability.
// - The CSV has no pain/mobility questionnaire scores (those come from
//   the in-app screening form), so those are left null for imported rows.
// - severity_label (Early/Moderate/Severe) maps to risk_tier (low/moderate/high).
// - severity_score is derived from the dataset's own probability columns
//   (p_moderate + p_severe, scaled to 0-100) as a stand-in until the real
//   model is wired in.
// - Re-running this script first removes any patients from a previous
//   import run (identified by the notes marker below), so it's safe to
//   run more than once without piling up duplicates.
require('dotenv').config();
const fs = require('fs');
const path = require('path');
const { pool, query } = require('./index');
const { generateName } = require('./nameGenerator');

const CSV_PATH = path.join(__dirname, 'data', 'koa_sample_100.csv');
const IMPORT_MARKER = 'Imported from KOA dataset sample';

function parseCsv(text) {
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(',');
  return lines.map((line) => {
    const values = line.split(',');
    const row = {};
    headers.forEach((h, i) => { row[h] = values[i]; });
    return row;
  });
}

const severityToRiskTier = { Early: 'low', Moderate: 'moderate', Severe: 'high' };

async function clearPreviousImport() {
  // Deletes patients whose screening notes start with our import marker
  // (each note also has a unique source ID appended, so we match by
  // prefix here). ON DELETE CASCADE on screenings.patient_id cleans up
  // their screenings automatically.
  const result = await query(
    `DELETE FROM patients WHERE id IN (
       SELECT DISTINCT patient_id FROM screenings WHERE notes LIKE $1
     )`,
    [`${IMPORT_MARKER}%`]
  );
  if (result.rowCount > 0) {
    console.log(`Removed ${result.rowCount} patients from a previous import run.`);
  }
}

async function importCsv() {
  await clearPreviousImport();

  const text = fs.readFileSync(CSV_PATH, 'utf8');
  const rows = parseCsv(text);
  console.log(`Importing ${rows.length} patients from ${path.basename(CSV_PATH)}...`);

  let imported = 0;
  for (const r of rows) {
    const sex = parseInt(r.sex, 10);
    const name = generateName(r.state, sex);

    const patientResult = await query(
      `INSERT INTO patients
         (name, age, sex, height_m, weight_kg, occupation, occupation_risk_level,
          state, district, latitude, longitude, elevation_m, location)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
       RETURNING id`,
      [
        name,
        Math.round(parseFloat(r.age)),
        sex,
        parseFloat(r.height_m),
        parseFloat(r.weight_kg),
        r.occupation,
        parseFloat(r.occupation_risk_level),
        r.state,
        r.district,
        parseFloat(r.latitude),
        parseFloat(r.longitude),
        parseFloat(r.elevation_m),
        `${r.district}, ${r.state}`,
      ]
    );
    const patientId = patientResult.rows[0].id;

    const severity_score = Number(
      ((parseFloat(r.p_moderate) + parseFloat(r.p_severe)) * 100).toFixed(2)
    );

    await query(
      `INSERT INTO screenings
         (patient_id, risk_tier, severity_score, squat_toilet, diet_adequate,
          hypertension, diabetes, notes, synced_from_offline)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)`,
      [
        patientId,
        severityToRiskTier[r.severity_label] || 'low',
        severity_score,
        parseInt(r.squat_toilet, 10) || 0,
        parseInt(r.diet_adequate, 10) || 0,
        parseInt(r.hypertension, 10) || 0,
        parseInt(r.diabetes, 10) || 0,
        `${IMPORT_MARKER} (source ID: ${r.patient_id})`,
        false,
      ]
    );

    imported += 1;
  }

  console.log(`Done. Imported ${imported} patients with screenings.`);
  await pool.end();
}

importCsv().catch((err) => {
  console.error('CSV import failed:', err);
  process.exit(1);
});
