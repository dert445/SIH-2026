import fs from 'fs';
import path from 'path';
import https from 'https';

const FILES = [
  'pose_solution_packed_assets.data',
  'pose_solution_simd_wasm_bin.js',
  'pose_solution_simd_wasm_bin.wasm',
  'pose_solution_wasm_bin.js',
  'pose_solution_wasm_bin.wasm',
];

const BASE_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/pose@0.5.1675204552/';
const TARGET_DIR = path.join(process.cwd(), 'public', 'mediapipe', 'pose');

fs.mkdirSync(TARGET_DIR, { recursive: true });

async function downloadFile(filename) {
  const url = BASE_URL + filename;
  const dest = path.join(TARGET_DIR, filename);
  console.log(`Downloading ${filename}...`);
  return new Promise((resolve, reject) => {
    https.get(url, (res) => {
      if (res.statusCode !== 200) {
        reject(new Error(`Failed to get '${url}' (${res.statusCode})`));
        return;
      }
      const file = fs.createWriteStream(dest);
      res.pipe(file);
      file.on('finish', () => {
        file.close();
        resolve();
      });
    }).on('error', (err) => {
      fs.unlink(dest, () => {});
      reject(err);
    });
  });
}

async function main() {
  try {
    for (const file of FILES) {
      await downloadFile(file);
    }
    console.log('All files downloaded successfully.');
  } catch (err) {
    console.error('Error downloading files:', err);
    process.exit(1);
  }
}

main();
