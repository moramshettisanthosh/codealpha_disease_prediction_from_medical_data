import { useCallback, useEffect, useState } from 'react';
import { getFeatures, getSample, predict, getErrorMessage } from '../api';

const DISEASE_OPTIONS = [
  { value: 'heart', label: 'Heart Disease' },
  { value: 'diabetes', label: 'Diabetes' },
  { value: 'cancer', label: 'Breast Cancer' },
];

const FALLBACK_SAMPLES = {
  heart: {
    age: 63,
    sex: 1,
    cp: 3,
    trestbps: 145,
    chol: 233,
    fbs: 1,
    restecg: 0,
    thalach: 150,
    exang: 0,
    oldpeak: 2.3,
    slope: 0,
    ca: 0,
    thal: 6,
  },
  diabetes: {
    pregnancies: 6,
    glucose: 148,
    blood_pressure: 72,
    skin_thickness: 35,
    insulin: 0,
    bmi: 33.6,
    diabetes_pedigree: 0.627,
    age: 50,
  },
};

export default function PredictionForm({ onResult }) {
  const [diseaseType, setDiseaseType] = useState('heart');
  const [featureNames, setFeatureNames] = useState([]);
  const [features, setFeatures] = useState({});
  const [loading, setLoading] = useState(false);
  const [loadingFeatures, setLoadingFeatures] = useState(false);
  const [error, setError] = useState(null);

  const loadFeatures = useCallback(async (type) => {
    setLoadingFeatures(true);
    setError(null);
    try {
      const data = await getFeatures(type);
      const names = data.feature_names || [];
      setFeatureNames(names);
      const initial = {};
      names.forEach((n) => {
        initial[n] = '';
      });
      setFeatures(initial);
    } catch {
      const fallback = FALLBACK_SAMPLES[type];
      if (fallback) {
        setFeatureNames(Object.keys(fallback));
        setFeatures({ ...fallback });
      } else {
        setFeatureNames([]);
        setFeatures({});
        setError('Train models first, or load sample for heart/diabetes.');
      }
    } finally {
      setLoadingFeatures(false);
    }
  }, []);

  useEffect(() => {
    loadFeatures(diseaseType);
  }, [diseaseType, loadFeatures]);

  const handleChange = (name, value) => {
    setFeatures((prev) => ({ ...prev, [name]: value }));
  };

  const handleLoadSample = async () => {
    setError(null);
    try {
      const data = await getSample(diseaseType);
      setFeatures(data.sample_features);
      if (data.sample_features) {
        setFeatureNames(Object.keys(data.sample_features));
      }
    } catch {
      const fallback = FALLBACK_SAMPLES[diseaseType];
      if (fallback) {
        setFeatures({ ...fallback });
        setFeatureNames(Object.keys(fallback));
      } else {
        setError('Sample unavailable. Train cancer model first.');
      }
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    onResult(null);

    const numericFeatures = {};
    for (const [key, val] of Object.entries(features)) {
      const num = parseFloat(val);
      if (Number.isNaN(num)) {
        setError(`Invalid number for "${key}"`);
        setLoading(false);
        return;
      }
      numericFeatures[key] = num;
    }

    try {
      const result = await predict(diseaseType, numericFeatures);
      onResult(result);
    } catch (err) {
      setError(getErrorMessage(err));
      onResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card">
      <h2>Patient Data</h2>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="disease">Disease Type</label>
          <select
            id="disease"
            value={diseaseType}
            onChange={(e) => setDiseaseType(e.target.value)}
          >
            {DISEASE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>

        {loadingFeatures ? (
          <p className="loading">Loading features…</p>
        ) : (
          <div className="features-grid">
            {featureNames.map((name) => (
              <div className="form-group" key={name}>
                <label htmlFor={name}>{name.replace(/_/g, ' ')}</label>
                <input
                  id={name}
                  type="number"
                  step="any"
                  value={features[name] ?? ''}
                  onChange={(e) => handleChange(name, e.target.value)}
                  required
                />
              </div>
            ))}
          </div>
        )}

        <div className="actions">
          <button type="submit" className="btn btn-primary" disabled={loading || loadingFeatures}>
            {loading ? 'Predicting…' : 'Predict'}
          </button>
          <button type="button" className="btn btn-secondary" onClick={handleLoadSample}>
            Load Sample Data
          </button>
        </div>

        {error && <div className="error-msg">{error}</div>}
      </form>
    </div>
  );
}
