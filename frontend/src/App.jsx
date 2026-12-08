import React, { useState, useEffect, useRef } from 'react';
import Header from './components/Header';
import OpeningAnimation from './components/OpeningAnimation';
import UploadSection from './components/UploadSection';
import ModelInspector from './components/ModelInspector';
import CompressionOptions from './components/CompressionOptions';
import ProgressTracker from './components/ProgressTracker';
import ResultsDashboard from './components/ResultsDashboard';
import SampleModelsSelector from './components/SampleModelsSelector';
import {
  startCompression,
  fetchCompressionProgress,
  fetchCompressionResults
} from './api/client';

export default function App() {
  // Multi-page workflow: 'upload' -> 'mode_select' -> 'auto' | 'manual' -> 'results'
  const [currentPage, setCurrentPage] = useState('upload');
  const [lastConfigPage, setLastConfigPage] = useState('auto');
  const [inspection, setInspection] = useState(null);
  const [datasetInspection, setDatasetInspection] = useState(null);
  const [selectedLevel, setSelectedLevel] = useState('moderate_50');
  const [deviceReq, setDeviceReq] = useState({
    available_ram_gb: 4.0,
    available_storage_gb: 2.0,
    processor_type: 'CPU',
    target_device: 'Mid-range',
    max_compressed_size_mb: 3.0,
    min_accuracy: 92.0,
    priority: 'Balanced',
  });

  const [isProcessing, setIsProcessing] = useState(false);
  const [exportOnnx, setExportOnnx] = useState(false);
  const [progress, setProgress] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isSamplesModalOpen, setIsSamplesModalOpen] = useState(false);
  const [showOpeningPopup, setShowOpeningPopup] = useState(true);

  const pollingRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current);
    };
  }, []);

  const handleModelUploaded = (inspectionData) => {
    setInspection(inspectionData);
    setDatasetInspection(null);
    setResult(null);
    setProgress(null);
    setError(null);
    const smartCap = Math.max(0.2, +(inspectionData.original_model_size_mb * 0.55).toFixed(2));
    setDeviceReq((prev) => ({
      ...prev,
      max_compressed_size_mb: smartCap,
    }));
  };

  const handleRemoveModel = () => {
    setInspection(null);
    setDatasetInspection(null);
    setResult(null);
    setProgress(null);
    setError(null);
    setCurrentPage('upload');
    if (pollingRef.current) clearInterval(pollingRef.current);
  };

  const handleDatasetUploaded = (dsData) => {
    setDatasetInspection(dsData);
    setResult(null);
    // Automatically show Compression Selection once model and dataset are uploaded
    setCurrentPage('mode_select');
  };

  const handleRemoveDataset = () => {
    setDatasetInspection(null);
    setResult(null);
  };

  const handleStartCompression = async (modeToRun) => {
    if (!inspection) return;
    setLastConfigPage(modeToRun === 'manual' ? 'manual' : 'auto');

    try {
      setIsProcessing(true);
      setError(null);
      setResult(null);
      setProgress({
        session_id: inspection.session_id,
        stage: 'Preparing compression',
        percentage: 5,
        message:
          modeToRun === 'auto'
            ? `Running Automatic Compression for ${deviceReq.target_device} (${deviceReq.processor_type})...`
            : `Running Manual (${selectedLevel === 'light_30' ? '30%' : selectedLevel === 'aggressive_70' ? '70%' : '50%'}) Compression...`,
        is_complete: false,
        is_error: false
      });

      await startCompression(inspection.session_id, {
        mode: modeToRun,
        level: selectedLevel,
        accuracyTarget: 95.0,
        deviceRequirements: modeToRun === 'auto' ? deviceReq : null,
        exportOnnx,
      });

      if (pollingRef.current) clearInterval(pollingRef.current);

      pollingRef.current = setInterval(async () => {
        try {
          const prog = await fetchCompressionProgress(inspection.session_id);
          setProgress(prog);

          if (prog.is_complete) {
            clearInterval(pollingRef.current);
            pollingRef.current = null;
            setIsProcessing(false);
            const res = await fetchCompressionResults(inspection.session_id);
            setResult(res);
            setCurrentPage('results');
          } else if (prog.is_error) {
            clearInterval(pollingRef.current);
            pollingRef.current = null;
            setIsProcessing(false);
            setError(prog.error || 'Model compression encountered an error.');
          }
        } catch (pollErr) {
          console.error('Polling error:', pollErr);
        }
      }, 700);
    } catch (err) {
      setIsProcessing(false);
      setError(err.response?.data?.detail || err.message || 'Failed to initiate compression.');
    }
  };

  const steps = [
    { key: 'upload', label: '1. Upload' },
    { key: 'mode_select', label: '2. Choose Mode' },
    { key: 'configure', label: currentPage === 'manual' ? '3. Manual Setup' : '3. Auto Setup' },
    { key: 'results', label: '4. Results' },
  ];

  const activeStepIndex =
    currentPage === 'upload'
      ? 0
      : currentPage === 'mode_select'
        ? 1
        : currentPage === 'auto' || currentPage === 'manual'
          ? 2
          : 3;

  return (
    <div className="app-container">
      {showOpeningPopup && (
        <OpeningAnimation onFinish={() => setShowOpeningPopup(false)} />
      )}

      {/* Header */}
      <Header />

      {/* Step Indicator */}
      <div style={{
        display: 'flex',
        justifyContent: 'center',
        gap: '10px',
        flexWrap: 'wrap',
        marginBottom: '26px'
      }}>
        {steps.map((st, idx) => {
          const isCurrent = idx === activeStepIndex;
          const isDone = idx < activeStepIndex;
          return (
            <div
              key={st.key}
              className={isCurrent ? 'badge badge-teal' : isDone ? 'badge badge-mint' : 'badge badge-soft'}
              style={{
                padding: '6px 14px',
                fontSize: '0.8rem',
                borderWidth: isCurrent ? '1.5px' : '1px',
                boxShadow: isCurrent ? '0 4px 12px rgba(15, 118, 110, 0.18)' : 'none'
              }}
            >
              {st.label}
            </div>
          );
        })}
      </div>

      {/* PAGE 1: UPLOAD MODEL & DATASET */}
      {currentPage === 'upload' && (
        <div className="page-transition">
          <UploadSection
            inspection={inspection}
            datasetInspection={datasetInspection}
            onModelUploaded={handleModelUploaded}
            onRemoveModel={handleRemoveModel}
            onDatasetUploaded={handleDatasetUploaded}
            onRemoveDataset={handleRemoveDataset}
            onOpenSamplesModal={() => setIsSamplesModalOpen(true)}
            onContinueToModes={() => setCurrentPage('mode_select')}
            isProcessing={isProcessing}
          />

          {inspection && (
            <ModelInspector
              inspection={inspection}
              onArchitectureBound={(updated) => setInspection(updated)}
              isProcessing={isProcessing}
            />
          )}
        </div>
      )}

      {/* PAGE 2, 3, 4: MODE SELECTION / AUTOMATIC / MANUAL */}
      {(currentPage === 'mode_select' || currentPage === 'auto' || currentPage === 'manual') && inspection && (
        <div>
          <CompressionOptions
            currentPage={currentPage}
            inspection={inspection}
            datasetInspection={datasetInspection}
            selectedLevel={selectedLevel}
            onSelectLevel={setSelectedLevel}
            deviceReq={deviceReq}
            onChangeDeviceReq={setDeviceReq}
            onSelectModePage={(modePage) => {
              setProgress(null);
              setError(null);
              setLastConfigPage(modePage);
              setCurrentPage(modePage);
            }}
            onBack={() => {
              if (isProcessing) return;
              setProgress(null);
              setError(null);
              if (currentPage === 'mode_select') {
                setCurrentPage('upload');
              } else {
                setCurrentPage('mode_select');
              }
            }}
            onHome={() => {
              if (isProcessing) return;
              setProgress(null);
              setError(null);
              setCurrentPage('upload');
            }}
            onStartCompression={handleStartCompression}
            originalSizeMb={inspection.original_model_size_mb}
            framework={inspection.framework}
            requiresArchitecture={Boolean(inspection.requires_architecture)}
            exportOnnx={exportOnnx}
            onChangeExportOnnx={setExportOnnx}
            isProcessing={isProcessing}
          />

          {(isProcessing || progress || error) && (
            <ProgressTracker progress={progress} error={error} />
          )}
        </div>
      )}

      {/* PAGE 5: RESULTS */}
      {currentPage === 'results' && result && (
        <ResultsDashboard
          result={result}
          onBack={() => {
            setProgress(null);
            setError(null);
            setCurrentPage(lastConfigPage || 'mode_select');
          }}
          onHome={() => {
            setProgress(null);
            setError(null);
            setCurrentPage('upload');
          }}
        />
      )}

      {/* Sample Model Selector Modal */}
      <SampleModelsSelector
        isOpen={isSamplesModalOpen}
        onClose={() => setIsSamplesModalOpen(false)}
        onModelLoaded={handleModelUploaded}
        setLoading={setIsProcessing}
        setError={setError}
      />
    </div>
  );
}
