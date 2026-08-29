import { useEffect } from 'react';
import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import PatientList from './pages/PatientList.jsx';
import PatientDetail from './pages/PatientDetail.jsx';
import NewScreening from './pages/NewScreening.jsx';
import { registerAutoSync } from './services/offlineQueue.js';

export default function App() {
  const { t, i18n } = useTranslation();

  useEffect(() => {
    registerAutoSync();
  }, []);

  return (
    <BrowserRouter>
      <header className="app-header">
        <Link to="/" className="app-title">{t('appTitle')}</Link>
        <select
          value={i18n.language}
          onChange={(e) => i18n.changeLanguage(e.target.value)}
          aria-label="Language"
        >
          <option value="en">English</option>
          <option value="hi">हिन्दी</option>
        </select>
      </header>

      <main>
        <Routes>
          <Route path="/" element={<PatientList />} />
          <Route path="/patients/:id" element={<PatientDetail />} />
          <Route path="/screening/new" element={<NewScreening />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
