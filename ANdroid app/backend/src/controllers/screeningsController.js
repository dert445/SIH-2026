const { query } = require('../db');

// Placeholder risk scoring — swap this out once the AI/ML teammate's
// model or scoring endpoint is ready. Keeping it isolated in one
// function makes that swap a one-line change.
// occupation_risk_level (0.1-1.0, from the dataset) and the yes/no risk
// factors are folded in with light weights so the placeholder isn't
// purely pain/mobility based.
function calculateRiskTier(pain_score, mobility_score, occupation_risk_level, riskFactors = {}) {
  const base = (pain_score || 0) + (10 - (mobility_score ?? 10));
  const occFactor = (occupation_risk_level ?? 0) * 10; // scale 0-1 -> 0-10
  const factorCount = ['hypertension', 'diabetes', 'squat_toilet'].filter((k) => riskFactors[k]).length;
  const dietPenalty = riskFactors.diet_adequate ? 0 : 2;

  const total = base + occFactor + factorCount * 1.5 + dietPenalty;
  const severity_score = Number(Math.min((total / 35) * 100, 100).toFixed(2));
  let risk_tier = 'low';
  if (severity_score >= 66) risk_tier = 'high';
  else if (severity_score >= 33) risk_tier = 'moderate';
  return { risk_tier, severity_score };
}

// GET /api/screening/:patientId
async function listScreeningsForPatient(req, res) {
  try {
    const { patientId } = req.params;
    const result = await query(
      'SELECT * FROM screenings WHERE patient_id = $1 ORDER BY created_at DESC',
      [patientId]
    );
    res.json(result.rows);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Failed to fetch screenings' });
  }
}

// POST /api/screening
// Body: { patient_id, pain_score, mobility_score, gait_data, notes, synced_from_offline,
//         occupation_risk_level, squat_toilet, diet_adequate, hypertension, diabetes }
async function createScreening(req, res) {
  try {
    const {
      patient_id, pain_score, mobility_score, gait_data, notes, synced_from_offline,
      occupation_risk_level, squat_toilet, diet_adequate, hypertension, diabetes,
    } = req.body;
    if (!patient_id) {
      return res.status(400).json({ error: 'patient_id is required' });
    }

    const { risk_tier, severity_score } = calculateRiskTier(
      pain_score,
      mobility_score,
      occupation_risk_level,
      { squat_toilet, diet_adequate, hypertension, diabetes }
    );

    const result = await query(
      `INSERT INTO screenings
         (patient_id, pain_score, mobility_score, gait_data, risk_tier, severity_score, notes, synced_from_offline,
          squat_toilet, diet_adequate, hypertension, diabetes)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
       RETURNING *`,
      [
        patient_id,
        pain_score ?? null,
        mobility_score ?? null,
        gait_data ? JSON.stringify(gait_data) : null,
        risk_tier,
        severity_score,
        notes || null,
        !!synced_from_offline,
        squat_toilet ? 1 : 0,
        diet_adequate ? 1 : 0,
        hypertension ? 1 : 0,
        diabetes ? 1 : 0,
      ]
    );
    res.status(201).json(result.rows[0]);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Failed to create screening' });
  }
}

module.exports = { listScreeningsForPatient, createScreening };
