import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { getPatients } from '../services/api';
import RiskBadge from '../components/RiskBadge.jsx';

export default function PatientList() {
  const { t } = useTranslation();
  const [patients, setPatients] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    const fetchPatients = () => {
      getPatients()
        .then((data) => mounted && setPatients(data))
        .catch(() => mounted && setError('Could not load patients. Is the backend running?'))
        .finally(() => mounted && setLoading(false));
    };
    fetchPatients();
    const interval = setInterval(fetchPatients, 5000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  if (loading) return <p>Loading...</p>;
  if (error) return <p className="error">{error}</p>;

  return (
    <div className="page">
      <div className="page-header">
        <h1>{t('patients')}</h1>
        <Link to="/screening/new" className="btn-primary">{t('newScreening')}</Link>
      </div>

      {patients.length === 0 ? (
        <p>No patients recorded yet.</p>
      ) : (
        <table className="patient-table">
          <thead>
            <tr>
              <th>{t('name')}</th>
              <th>{t('age')}</th>
              <th>{t('location')}</th>
              <th>Risk</th>
            </tr>
          </thead>
          <tbody>
            {patients.map((p) => (
              <tr key={p.id}>
                <td><Link to={`/patients/${p.id}`}>{p.name}</Link></td>
                <td>{p.age ?? '-'}</td>
                <td>{p.location ?? '-'}</td>
                <td><RiskBadge tier={p.risk_tier} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
