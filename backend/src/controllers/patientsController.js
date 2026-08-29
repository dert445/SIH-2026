const { query } = require('../db');

// GET /api/patients
async function listPatients(req, res) {
  try {
    const result = await query(
      `SELECT p.*, s.risk_tier, s.severity_score, s.created_at AS last_screened_at
       FROM patients p
       LEFT JOIN LATERAL (
         SELECT risk_tier, severity_score, created_at
         FROM screenings
         WHERE screenings.patient_id = p.id
         ORDER BY created_at DESC
         LIMIT 1
       ) s ON true
       ORDER BY p.created_at DESC`
    );
    res.json(result.rows);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Failed to fetch patients' });
  }
}

// GET /api/patients/:id
async function getPatient(req, res) {
  try {
    const { id } = req.params;
    const patientResult = await query('SELECT * FROM patients WHERE id = $1', [id]);
    if (patientResult.rows.length === 0) {
      return res.status(404).json({ error: 'Patient not found' });
    }
    const screeningsResult = await query(
      'SELECT * FROM screenings WHERE patient_id = $1 ORDER BY created_at DESC',
      [id]
    );
    res.json({ ...patientResult.rows[0], screenings: screeningsResult.rows });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Failed to fetch patient' });
  }
}

// POST /api/patients
async function createPatient(req, res) {
  try {
    const {
      name, age, gender, occupation, location, language_pref, recorded_by,
      sex, height_m, weight_kg, occupation_risk_level,
      state, district, latitude, longitude, elevation_m,
    } = req.body;
    if (!name) {
      return res.status(400).json({ error: 'name is required' });
    }
    const result = await query(
      `INSERT INTO patients
         (name, age, gender, occupation, location, language_pref, recorded_by,
          sex, height_m, weight_kg, occupation_risk_level,
          state, district, latitude, longitude, elevation_m)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
       RETURNING *`,
      [
        name, age || null, gender || null, occupation || null, location || null,
        language_pref || 'en', recorded_by || null,
        sex ?? null, height_m || null, weight_kg || null, occupation_risk_level ?? null,
        state || null, district || null, latitude ?? null, longitude ?? null, elevation_m ?? null,
      ]
    );
    res.status(201).json(result.rows[0]);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Failed to create patient' });
  }
}

module.exports = { listPatients, getPatient, createPatient };
