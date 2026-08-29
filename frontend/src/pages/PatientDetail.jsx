import { useEffect, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { getPatient } from '../services/api';
import RiskBadge from '../components/RiskBadge.jsx';

export default function PatientDetail() {
  const { id } = useParams();
  const [patient, setPatient] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    const fetchPatient = () => {
      getPatient(id)
        .then((data) => mounted && setPatient(data))
        .catch(() => mounted && setError('Could not load patient.'));
    };
    fetchPatient();
    const interval = setInterval(fetchPatient, 5000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, [id]);

  if (error) return <p className="error">{error}</p>;
  if (!patient) return <p>Loading...</p>;

  return (
    <div className="page">
      <Link to="/">&larr; Back to patients</Link>
      <h1>{patient.name}</h1>
      <p>Age: {patient.age ?? '-'} | Location: {patient.location ?? '-'} | Occupation: {patient.occupation ?? '-'}</p>

      <h2>Screening History</h2>
      {patient.screenings?.length ? (
        <table className="patient-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Pain</th>
              <th>Mobility</th>
              <th>Risk</th>
            </tr>
          </thead>
          <tbody>
            {patient.screenings.map((s) => (
              <tr key={s.id}>
                <td>{new Date(s.created_at).toLocaleDateString()}</td>
                <td>{s.pain_score}</td>
                <td>{s.mobility_score}</td>
                <td><RiskBadge tier={s.risk_tier} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p>No screenings recorded yet.</p>
      )}
    </div>
  );
}
