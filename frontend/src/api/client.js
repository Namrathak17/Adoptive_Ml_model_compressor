import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 180000,
});

export const uploadModelArchive = async (file, onProgress) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post('/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (onProgress && progressEvent.total) {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        onProgress(percent);
      }
    },
  });
  return response.data;
};

export const uploadValidationDataset = async (sessionId, file, onProgress) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post(`/upload-dataset/${sessionId}`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (onProgress && progressEvent.total) {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        onProgress(percent);
      }
    },
  });
  return response.data;
};

export const uploadCompanionConfig = async (sessionId, file) => {
  const formData = new FormData();
  formData.append('file', file);
  const response = await api.post(`/upload-config/${sessionId}`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return response.data;
};

export const selectPytorchArchitecture = async (sessionId, { architecturePreset, numClasses, inputShape }) => {
  const response = await api.post(`/pytorch-architecture/${sessionId}`, {
    architecture_preset: architecturePreset || null,
    num_classes: numClasses ? parseInt(numClasses, 10) : null,
    input_shape: inputShape || null,
  });
  return response.data;
};

export const removeValidationDataset = async (sessionId) => {
  const response = await api.delete(`/upload-dataset/${sessionId}`);
  return response.data;
};

export const fetchSampleModels = async () => {
  const response = await api.get('/samples');
  return response.data;
};

export const loadSampleModel = async (sampleId) => {
  const response = await api.post(`/samples/load/${sampleId}`);
  return response.data;
};

export const analyzeAdaptiveStrategy = async (sessionId, deviceRequirements) => {
  const response = await api.post('/analyze-adaptive', {
    session_id: sessionId,
    device_requirements: deviceRequirements,
  });
  return response.data;
};

export const startCompression = async (sessionId, optionsOrLevel, accuracyTargetArg = 95.0) => {
  let payload;
  if (typeof optionsOrLevel === 'object' && optionsOrLevel !== null) {
    payload = {
      session_id: sessionId,
      mode: optionsOrLevel.mode || 'manual',
      level: optionsOrLevel.level || 'moderate_50',
      accuracy_target: optionsOrLevel.accuracyTarget ?? 95.0,
      device_requirements: optionsOrLevel.deviceRequirements || null,
      export_onnx: Boolean(optionsOrLevel.exportOnnx),
    };
  } else {
    payload = {
      session_id: sessionId,
      mode: 'manual',
      level: optionsOrLevel || 'moderate_50',
      accuracy_target: accuracyTargetArg,
    };
  }
  const response = await api.post('/compress', payload);
  return response.data;
};

export const fetchCompressionProgress = async (sessionId) => {
  const response = await api.get(`/compress/${sessionId}/progress`);
  return response.data;
};

export const fetchCompressionResults = async (sessionId) => {
  const response = await api.get(`/compress/${sessionId}/results`);
  return response.data;
};

export const getDownloadUrl = (sessionId) => {
  return `/api/download/${sessionId}`;
};

export default api;
