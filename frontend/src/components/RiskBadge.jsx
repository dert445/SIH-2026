import { useTranslation } from 'react-i18next';

export default function RiskBadge({ tier }) {
  const { t } = useTranslation();
  if (!tier) return <span className="badge badge-unknown">—</span>;

  const labels = { low: t('riskLow'), moderate: t('riskModerate'), high: t('riskHigh') };
  return <span className={`badge badge-${tier}`}>{labels[tier] || tier}</span>;
}
