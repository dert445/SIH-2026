import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { createPatient, createScreening, runFullAssessment } from '../services/api';
import { queueScreening } from '../services/offlineQueue';
import districtData from '../data/districtData.json';
import occupationRisk from '../data/occupationRisk.json';
import { Pose, POSE_CONNECTIONS } from '@mediapipe/pose';
import { drawConnectors, drawLandmarks } from '@mediapipe/drawing_utils';

const states = Object.keys(districtData).sort();
const occupations = Object.keys(occupationRisk).sort();

const initialForm = {
  name: '',
  age: '',
  sex: '1',
  height_m: '',
  weight_kg: '',
  occupation: '',
  state: '',
  district: '',
  pain_score: 0,
  mobility_score: 5,
  squat_toilet: false,
  diet_adequate: false,
  hypertension: false,
  diabetes: false,
};

function makeClinicalPayload(form, occupationRiskLevel, districtInfo) {
  const height = Number(form.height_m) || null;
  const weight = Number(form.weight_kg) || null;
  const bmi = height && weight ? Number((weight / (height * height)).toFixed(2)) : null;
  return {
    age: Number(form.age) || null,
    sex: Number(form.sex),
    height_m: height,
    weight_kg: weight,
    bmi,
    occupation: form.occupation,
    occupation_risk_level: occupationRiskLevel,
    state: form.state,
    district: form.district,
    topology: districtInfo?.topology || '',
    latitude: districtInfo?.lat ?? null,
    longitude: districtInfo?.lng ?? null,
    elevation_m: districtInfo?.elevation ?? null,
    squat_toilet: form.squat_toilet,
    diet_adequate: form.diet_adequate,
    hypertension: form.hypertension,
    diabetes: form.diabetes,
  };
}

function percent(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

export default function NewScreening() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [form, setForm] = useState(initialForm);
  const [step, setStep] = useState('clinical');
  const [xrayAvailable, setXrayAvailable] = useState(null);
  const [xrayFile, setXrayFile] = useState(null);
  const [videoBlob, setVideoBlob] = useState(null);
  const [recording, setRecording] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState(null);
  const [result, setResult] = useState(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const canvasRef = useRef(null);
  const poseRef = useRef(null);
  const requestRef = useRef(null);

  const districtsForState = useMemo(
    () => (form.state ? Object.keys(districtData[form.state] || {}).sort() : []),
    [form.state]
  );

  const selectedDistrictInfo = useMemo(() => {
    if (!form.state || !form.district) return null;
    return districtData[form.state]?.[form.district] || null;
  }, [form.state, form.district]);

  const occupationRiskLevel = occupationRisk[form.occupation] ?? null;

  useEffect(() => () => stopCamera(), []);

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setForm((f) => {
      const next = { ...f, [name]: type === 'checkbox' ? checked : value };
      if (name === 'state') next.district = '';
      return next;
    });
  };

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (requestRef.current) cancelAnimationFrame(requestRef.current);
    if (poseRef.current) {
      poseRef.current.close();
      poseRef.current = null;
    }
  };

  const startCamera = async () => {
    setMessage(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          startPoseDetection();
        };
      }
    } catch (err) {
      setMessage({ type: 'error', text: 'Camera permission is needed for video screening.' });
    }
  };

  const startPoseDetection = () => {
    if (!poseRef.current) {
      const pose = new Pose({
        locateFile: (file) => `/mediapipe/pose/${file}`,
      });
      pose.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      pose.onResults(onPoseResults);
      poseRef.current = pose;
    }
    detectFrame();
  };

  const detectFrame = async () => {
    if (videoRef.current && poseRef.current && !videoRef.current.paused && !videoRef.current.ended) {
      await poseRef.current.send({ image: videoRef.current });
      requestRef.current = requestAnimationFrame(detectFrame);
    }
  };

  const onPoseResults = (results) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    if (videoRef.current && (canvas.width !== videoRef.current.videoWidth || canvas.height !== videoRef.current.videoHeight)) {
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
    }

    ctx.save();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (results.poseLandmarks) {
      drawConnectors(ctx, results.poseLandmarks, POSE_CONNECTIONS, { color: '#00FF00', lineWidth: 4 });
      drawLandmarks(ctx, results.poseLandmarks, { color: '#FF0000', lineWidth: 2 });
    }
    ctx.restore();
  };

  const startRecording = async () => {
    if (!streamRef.current) await startCamera();
    if (!streamRef.current) return;
    chunksRef.current = [];
    const recorder = new MediaRecorder(streamRef.current, { mimeType: 'video/webm' });
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      setVideoBlob(new Blob(chunksRef.current, { type: 'video/webm' }));
      setRecording(false);
      stopCamera();
    };
    recorderRef.current = recorder;
    recorder.start();
    setRecording(true);
  };

  const stopRecording = () => {
    recorderRef.current?.stop();
  };

  const saveBasicScreening = async (assessment) => {
    const patientPayload = {
      name: form.name,
      age: Number(form.age) || null,
      sex: Number(form.sex),
      height_m: Number(form.height_m) || null,
      weight_kg: Number(form.weight_kg) || null,
      occupation: form.occupation,
      occupation_risk_level: occupationRiskLevel,
      state: form.state,
      district: form.district,
      latitude: selectedDistrictInfo?.lat ?? null,
      longitude: selectedDistrictInfo?.lng ?? null,
      elevation_m: selectedDistrictInfo?.elevation ?? null,
      location: form.district ? `${form.district}, ${form.state}` : form.state,
    };
    const screeningPayload = {
      pain_score: Number(form.pain_score),
      mobility_score: Number(form.mobility_score),
      occupation_risk_level: occupationRiskLevel,
      squat_toilet: form.squat_toilet,
      diet_adequate: form.diet_adequate,
      hypertension: form.hypertension,
      diabetes: form.diabetes,
      gait_data: assessment,
    };
    try {
      if (!navigator.onLine) throw new Error('offline');
      const patient = await createPatient(patientPayload);
      await createScreening({ ...screeningPayload, patient_id: patient.id });
    } catch (err) {
      queueScreening({ ...patientPayload, ...screeningPayload });
    }
  };

  const runAssessment = async () => {
    setSubmitting(true);
    setMessage(null);
    try {
      const clinical = makeClinicalPayload(form, occupationRiskLevel, selectedDistrictInfo);
      const assessment = await runFullAssessment({
        patientId: form.name || 'LOCAL_PATIENT',
        clinical,
        videoBlob,
        xrayFile,
        xrayAvailable: !!xrayAvailable,
      });
      setResult(assessment);
      setStep('results');
      await saveBasicScreening(assessment);
    } catch (err) {
      const detail = err.response?.data?.detail || err.message || 'Assessment failed.';
      setMessage({ type: 'error', text: detail });
    } finally {
      setSubmitting(false);
    }
  };

  const resetFlow = () => {
    setForm(initialForm);
    setStep('clinical');
    setXrayAvailable(null);
    setXrayFile(null);
    setVideoBlob(null);
    setResult(null);
    setMessage(null);
  };

  return (
    <div className="page assessment-page">
      <div className="flow-topbar">
        <button type="button" className="btn-secondary" onClick={() => navigate('/')}>Back</button>
        <span>{step === 'results' ? 'Report' : 'New assessment'}</span>
      </div>
      {message && <p className={`notice notice-${message.type}`}>{message.text}</p>}

      {step === 'clinical' && (
        <form onSubmit={(e) => { e.preventDefault(); setStep('xray-choice'); }} className="screening-form clean-panel">
          <h1>{t('newScreening')}</h1>
          <label>{t('name')}<input name="name" value={form.name} onChange={handleChange} required /></label>
          <label>{t('age')}<input name="age" type="number" min="0" value={form.age} onChange={handleChange} required /></label>
          <label>Sex<select name="sex" value={form.sex} onChange={handleChange}><option value="1">Male</option><option value="0">Female</option></select></label>
          <label>Height (m)<input name="height_m" type="number" step="0.001" min="0" value={form.height_m} onChange={handleChange} required /></label>
          <label>Weight (kg)<input name="weight_kg" type="number" step="0.1" min="0" value={form.weight_kg} onChange={handleChange} required /></label>
          <label>{t('occupation')}<select name="occupation" value={form.occupation} onChange={handleChange} required><option value="">Select occupation</option>{occupations.map((occ) => <option key={occ} value={occ}>{occ}</option>)}</select></label>
          <label>State<select name="state" value={form.state} onChange={handleChange} required><option value="">Select state</option>{states.map((s) => <option key={s} value={s}>{s}</option>)}</select></label>
          <label>District<select name="district" value={form.district} onChange={handleChange} disabled={!form.state} required><option value="">Select district</option>{districtsForState.map((d) => <option key={d} value={d}>{d}</option>)}</select></label>
          {selectedDistrictInfo && <div className="gps-info">GPS: {selectedDistrictInfo.lat}, {selectedDistrictInfo.lng} · {selectedDistrictInfo.elevation} m · {selectedDistrictInfo.topology}</div>}
          <label>{t('painScore')}<input name="pain_score" type="range" min="0" max="10" value={form.pain_score} onChange={handleChange} /><span>{form.pain_score}</span></label>
          <label>{t('mobilityScore')}<input name="mobility_score" type="range" min="0" max="10" value={form.mobility_score} onChange={handleChange} /><span>{form.mobility_score}</span></label>
          <fieldset className="toggle-group"><legend>Risk factors</legend>{['squat_toilet', 'diet_adequate', 'hypertension', 'diabetes'].map((name) => <label key={name} className="checkbox-label"><input type="checkbox" name={name} checked={form[name]} onChange={handleChange} />{name.replaceAll('_', ' ')}</label>)}</fieldset>
          <button type="submit" className="btn-primary">Next</button>
        </form>
      )}

      {step === 'xray-choice' && (
        <section className="clean-panel choice-panel">
          <h1>X-ray available?</h1>
          <div className="choice-grid">
            <button type="button" className="choice-button" onClick={() => { setXrayAvailable(true); setStep('xray-upload'); }}>Yes</button>
            <button type="button" className="choice-button" onClick={() => { setXrayAvailable(false); setStep('camera'); setTimeout(startCamera, 150); }}>No</button>
          </div>
        </section>
      )}

      {step === 'xray-upload' && (
        <section className="clean-panel">
          <h1>Upload X-ray</h1>
          <input className="file-input" type="file" accept="image/png,image/jpeg,image/webp" onChange={(e) => setXrayFile(e.target.files?.[0] || null)} />
          <button type="button" className="btn-primary" disabled={!xrayFile} onClick={() => { setStep('camera'); setTimeout(startCamera, 150); }}>Continue</button>
        </section>
      )}

      {step === 'camera' && (
        <section className="clean-panel camera-panel">
          <h1>Record movement</h1>
          <p className="short-help">Place the full body in frame. Walk slowly, turn, and return.</p>
          <div className="dual-display">
            <video ref={videoRef} autoPlay playsInline muted className="camera-preview" />
            <canvas ref={canvasRef} className="camera-preview skeleton-canvas" />
          </div>
          <div className="action-row">
            {!recording && !videoBlob && <button type="button" className="btn-primary" onClick={startRecording}>Record</button>}
            {recording && <button type="button" className="btn-danger" onClick={stopRecording}>Stop</button>}
            {videoBlob && <button type="button" className="btn-secondary" onClick={() => { setVideoBlob(null); startCamera(); }}>Retake</button>}
            <button type="button" className="btn-primary" disabled={submitting || !videoBlob} onClick={runAssessment}>{submitting ? 'Running...' : 'Run assessment'}</button>
          </div>
        </section>
      )}

      {step === 'results' && result && (
        <section className="report clean-panel">
          <p className="eyebrow">AI-assisted screening result</p>
          <h1>{result.fusion.predicted_class}</h1>
          <p className="confidence">Fusion confidence {percent(result.fusion.confidence)}</p>
          <div className="availability"><span>Clinical {result.modalities.clinical ? 'available' : 'unavailable'}</span><span>Video {result.modalities.video ? 'available' : 'unavailable'}</span><span>X-ray {result.modalities.xray ? 'available' : 'unavailable'}</span></div>
          <ProbabilityBlock title="Clinical" data={result.clinical?.probabilities} />
          <ProbabilityBlock title="Video" data={result.video?.probabilities} />
          <ProbabilityBlock title="X-ray" data={result.xray?.probabilities} />
          <ProbabilityBlock title="Fusion" data={result.fusion?.probabilities} />
          <p className="disclaimer">This result is not a definitive medical diagnosis.</p>
          <button type="button" className="btn-primary" onClick={resetFlow}>New assessment</button>
        </section>
      )}
    </div>
  );
}

function ProbabilityBlock({ title, data }) {
  if (!data) return <div className="prob-block muted"><h2>{title}</h2><p>Unavailable</p></div>;
  return (
    <div className="prob-block">
      <h2>{title}</h2>
      {Object.entries(data).map(([label, value]) => (
        <div className="prob-row" key={label}><span>{label}</span><strong>{percent(value)}</strong></div>
      ))}
    </div>
  );
}
