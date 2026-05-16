/**
 * API client for Disease Prediction backend.
 */
import axios from 'axios';

const baseURL = import.meta.env.VITE_API_URL || '/api';

const client = axios.create({
  baseURL,
  headers: { 'Content-Type': 'application/json' },
  timeout: 30000,
});

export async function checkHealth() {
  const { data } = await client.get('/health');
  return data;
}

export async function getModels() {
  const { data } = await client.get('/models');
  return data;
}

export async function predict(diseaseType, features) {
  const { data } = await client.post('/predict', {
    disease_type: diseaseType,
    features,
  });
  return data;
}

export async function getSample(diseaseType) {
  const { data } = await client.get(`/samples/${diseaseType}`);
  return data;
}

export async function getFeatures(diseaseType) {
  const { data } = await client.get(`/features/${diseaseType}`);
  return data;
}

export function getErrorMessage(err) {
  if (err.response?.data?.detail) {
    const d = err.response.data.detail;
    return typeof d === 'string' ? d : JSON.stringify(d);
  }
  return err.message || 'Request failed';
}
