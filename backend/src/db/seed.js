// Inserts a small set of demo patients + screenings so the frontend
// has real data to render during development/demos.
require('dotenv').config();
const { pool, query } = require('./index');

async function seed() {
  const worker = await query(
    `INSERT INTO healthcare_workers (name, phc_center, role)
     VALUES ($1, $2, $3) RETURNING id`,
    ['Demo Worker', 'Community PHC', 'field_worker']
  );
  const workerId = worker.rows[0].id;

  const patients = [
    { name: 'A. Ramesh', age: 62, gender: 'M', occupation: 'Farmer', location: 'Dimapur' },
    { name: 'L. Zoliani', age: 55, gender: 'F', occupation: 'Tea garden worker', location: 'Silchar' },
    { name: 'B. Konyak', age: 70, gender: 'M', occupation: 'Retired', location: 'Kohima' },
  ];

  for (const p of patients) {
    const res = await query(
      `INSERT INTO patients (name, age, gender, occupation, location, recorded_by)
       VALUES ($1, $2, $3, $4, $5, $6) RETURNING id`,
      [p.name, p.age, p.gender, p.occupation, p.location, workerId]
    );
    const patientId = res.rows[0].id;

    await query(
      `INSERT INTO screenings (patient_id, pain_score, mobility_score, gait_data, risk_tier, severity_score)
       VALUES ($1, $2, $3, $4, $5, $6)`,
      [
        patientId,
        Math.floor(Math.random() * 10),
        Math.floor(Math.random() * 10),
        JSON.stringify({ stride_symmetry: 0.8, knee_flexion_deg: 110 }),
        ['low', 'moderate', 'high'][Math.floor(Math.random() * 3)],
        (Math.random() * 100).toFixed(2),
      ]
    );
  }

  console.log('Seed data inserted.');
  await pool.end();
}

seed().catch((err) => {
  console.error('Seed failed:', err);
  process.exit(1);
});
