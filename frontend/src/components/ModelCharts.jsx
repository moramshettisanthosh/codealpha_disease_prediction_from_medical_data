import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const COLORS = ['#3b82f6', '#8b5cf6', '#06b6d4', '#f59e0b'];

export default function ModelCharts({ modelsData }) {
  const [activeDisease, setActiveDisease] = useState(0);

  if (!modelsData?.models?.length) {
    return (
      <div className="card full-width">
        <h2>Model Performance</h2>
        <p className="loading">Train models to view accuracy and confusion matrix charts.</p>
      </div>
    );
  }

  const disease = modelsData.models[activeDisease];
  const comparison = disease.model_comparison.map((m) => ({
    name: m.model_name.replace(/_/g, ' '),
    accuracy: m.accuracy * 100,
    f1: m.f1_score * 100,
    precision: m.precision * 100,
    recall: m.recall * 100,
  }));

  const bestModel = disease.model_comparison.find((m) => m.model_name === disease.best_model);
  const cm = bestModel?.confusion_matrix || [[0, 0], [0, 0]];
  const confusionData = [
    { name: 'TN', value: cm[0][0], fill: '#22c55e' },
    { name: 'FP', value: cm[0][1], fill: '#f59e0b' },
    { name: 'FN', value: cm[1][0], fill: '#f59e0b' },
    { name: 'TP', value: cm[1][1], fill: '#ef4444' },
  ];

  return (
    <div className="card full-width charts-section">
      <h2>Model Performance</h2>
      <div className="chart-tabs">
        {modelsData.models.map((m, i) => (
          <button
            key={m.disease_key}
            type="button"
            className={`chart-tab ${i === activeDisease ? 'active' : ''}`}
            onClick={() => setActiveDisease(i)}
          >
            {m.disease_name}
          </button>
        ))}
      </div>

      <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '1rem' }}>
        Best model: <strong>{disease.best_model}</strong> (F1: {disease.best_f1_score})
      </p>

      <div className="grid">
        <div>
          <h3 style={{ fontSize: '0.95rem', marginBottom: '0.5rem' }}>Accuracy Comparison (%)</h3>
          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparison} margin={{ top: 8, right: 8, left: 0, bottom: 60 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2d3a4f" />
                <XAxis dataKey="name" tick={{ fill: '#8b9cb3', fontSize: 11 }} angle={-25} textAnchor="end" height={70} />
                <YAxis tick={{ fill: '#8b9cb3' }} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{ background: '#1a2332', border: '1px solid #2d3a4f' }}
                  formatter={(v) => [`${v.toFixed(1)}%`, 'Accuracy']}
                />
                <Bar dataKey="accuracy" name="Accuracy" radius={[4, 4, 0, 0]}>
                  {comparison.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div>
          <h3 style={{ fontSize: '0.95rem', marginBottom: '0.5rem' }}>
            Confusion Matrix ({disease.best_model})
          </h3>
          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confusionData} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2d3a4f" />
                <XAxis dataKey="name" tick={{ fill: '#8b9cb3' }} />
                <YAxis tick={{ fill: '#8b9cb3' }} />
                <Tooltip contentStyle={{ background: '#1a2332', border: '1px solid #2d3a4f' }} />
                <Legend />
                <Bar dataKey="value" name="Count" radius={[4, 4, 0, 0]}>
                  {confusionData.map((entry, i) => (
                    <Cell key={i} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
            TN=True Negative, FP=False Positive, FN=False Negative, TP=True Positive
          </p>
        </div>
      </div>

      <table style={{ width: '100%', marginTop: '1.5rem', fontSize: '0.85rem', borderCollapse: 'collapse' }}>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left' }}>
            <th style={{ padding: '0.5rem' }}>Model</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
          </tr>
        </thead>
        <tbody>
          {disease.model_comparison.map((m) => (
            <tr key={m.model_name} style={{ borderBottom: '1px solid var(--border)' }}>
              <td style={{ padding: '0.5rem' }}>{m.model_name}</td>
              <td>{m.accuracy}</td>
              <td>{m.precision}</td>
              <td>{m.recall}</td>
              <td>{m.f1_score}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
