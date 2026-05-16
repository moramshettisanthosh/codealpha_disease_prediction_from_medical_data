import { useEffect, useState } from 'react';
import './App.css';
import { checkHealth, getModels, getErrorMessage } from './api';
import PredictionForm from './components/PredictionForm';
import ResultPanel from './components/ResultPanel';
import ModelCharts from './components/ModelCharts';

export default function App() {
  const [health, setHealth] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [prediction, setPrediction] = useState(null);

  useEffect(() => {
    async function init() {
      try {
        const h = await checkHealth();
        setHealth(h);
        if (h.models_loaded?.length) {
          const m = await getModels();
          setModelsData(m);
        }
      } catch (err) {
        setHealth({ status: 'offline', message: getErrorMessage(err), models_loaded: [] });
      }
    }
    init();
  }, []);

  const isHealthy = health?.status === 'healthy';

  return (
    <div className="app">
      <header className="header">
        <h1>Disease Prediction from Medical Data</h1>
        <p>ML-powered predictions for heart disease, diabetes, and breast cancer</p>
        {health && (
          <div className="status-badge">
            <span className={`status-dot ${isHealthy ? '' : 'degraded'}`} />
            {health.message}
            {health.models_loaded?.length > 0 && (
              <span> · {health.models_loaded.join(', ')}</span>
            )}
          </div>
        )}
      </header>

      <div className="grid">
        <PredictionForm onResult={setPrediction} />
        <ResultPanel result={prediction} />
      </div>

      <ModelCharts modelsData={modelsData} />
    </div>
  );
}
