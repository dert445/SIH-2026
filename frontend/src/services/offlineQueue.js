// Simple offline-first queue: failed/offline screening submissions are
// stashed in localStorage and flushed to the API once connectivity
// returns. Good enough for a hackathon demo; swap for IndexedDB if the
// data volume grows.
import { createScreening } from './api';

const QUEUE_KEY = 'oa_offline_queue';

function getQueue() {
  return JSON.parse(localStorage.getItem(QUEUE_KEY) || '[]');
}

function saveQueue(queue) {
  localStorage.setItem(QUEUE_KEY, JSON.stringify(queue));
}

export function queueScreening(data) {
  const queue = getQueue();
  queue.push({ ...data, synced_from_offline: true, queued_at: Date.now() });
  saveQueue(queue);
}

export async function flushQueue() {
  const queue = getQueue();
  if (queue.length === 0) return;

  const remaining = [];
  for (const item of queue) {
    try {
      await createScreening(item);
    } catch (err) {
      remaining.push(item); // keep it queued if sync fails
    }
  }
  saveQueue(remaining);
}

export function getQueueLength() {
  return getQueue().length;
}

// Call once on app load to auto-sync whenever the browser comes online.
export function registerAutoSync() {
  window.addEventListener('online', flushQueue);
  if (navigator.onLine) flushQueue();
}
