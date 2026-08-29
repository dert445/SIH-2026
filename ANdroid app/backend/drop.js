const { pool } = require('./src/db/index.js');
async function run() {
  try {
    await pool.query('DROP SCHEMA public CASCADE; CREATE SCHEMA public;');
    console.log("Schema dropped");
  } catch (e) {
    console.error(e);
  }
  process.exit(0);
}
run();
