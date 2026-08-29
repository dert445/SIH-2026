require('dotenv').config();
const { Pool } = require('pg');

// Single shared connection pool used across the whole backend.
// Import { query } wherever you need to talk to Postgres instead of
// creating new Pool/Client instances per file.
const pool = new Pool({
  connectionString: process.env.DATABASE_URL,
});

pool.on('error', (err) => {
  // Idle client errors (e.g. a connection dropped while unused) are
  // routine — log and let the pool recover, rather than crashing the
  // whole server. A hard exit here caused a restart loop under
  // `node --watch` every time an idle connection timed out.
  console.error('Postgres pool error (non-fatal):', err.message);
});

module.exports = {
  query: (text, params) => pool.query(text, params),
  pool,
};
