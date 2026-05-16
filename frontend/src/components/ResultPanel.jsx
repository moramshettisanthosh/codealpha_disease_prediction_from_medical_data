export default function ResultPanel({ result }) {
  if (!result) {
    return (
      <div className="card">
        <h2>Prediction Result</h2>
        <p className="loading">Submit patient data to see prediction.</p>
      </div>
    );
  }

  const isPositive = result.prediction === 'Positive';
  const pct = (result.probability * 100).toFixed(1);

  return (
    <div className="card">
      <h2>Prediction Result</h2>
      <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginBottom: '1rem' }}>
        {result.disease_name} · Model: {result.model_used}
      </p>
      <div className={`result-box ${isPositive ? 'positive' : 'negative'}`}>
        <div className="result-label">{result.prediction}</div>
        <div className="result-proba">
          Disease likelihood: <strong>{pct}%</strong>
        </div>
        <p style={{ marginTop: '0.75rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
          {isPositive
            ? 'Model indicates elevated risk. Consult a healthcare professional.'
            : 'Model indicates lower risk based on provided features.'}
        </p>
      </div>
    </div>
  );
}
