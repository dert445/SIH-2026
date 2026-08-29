import axios from 'axios';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api';
const INFERENCE_URL = import.meta.env.VITE_INFERENCE_URL || 'http://127.0.0.1:8000';

const api = axios.create({ baseURL: API_URL });
const inferenceApi = axios.create({ baseURL: INFERENCE_URL, timeout: 180000 });

export const getPatients = () => api.get('/patients').then((r) => r.data);
export const getPatient = (id) => api.get(`/patients/${id}`).then((r) => r.data);
export const createPatient = (data) => api.post('/patients', data).then((r) => r.data);
export const createScreening = (data) => api.post('/screening', data).then((r) => r.data);
export const getModelHealth = () => inferenceApi.get('/health').then((r) => r.data);

export const runFullAssessment = ({ patientId, clinical, videoBlob, xrayFile, xrayAvailable }) => {
  const body = new FormData();
  body.append('patient_id', patientId || 'LOCAL_PATIENT');
  body.append('clinical_json', JSON.stringify(clinical));
  body.append('xray_available', xrayAvailable ? 'true' : 'false');
  if (videoBlob) body.append('video', videoBlob, 'gait-video.webm');
  if (xrayAvailable && xrayFile) body.append('xray', xrayFile, xrayFile.name || 'xray.png');
  return inferenceApi.post('/predict/full', body).then((r) => r.data);
};

export default api;
