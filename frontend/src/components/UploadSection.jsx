import React, { useRef, useState } from 'react';
import {
  UploadCloud,
  FileArchive,
  CheckCircle2,
  Trash2,
  RefreshCw,
  Sparkles,
  AlertTriangle,
  Database,
  ArrowRight
} from 'lucide-react';
import {
  uploadModelArchive,
  uploadValidationDataset,
  removeValidationDataset,
  uploadCompanionConfig
} from '../api/client';

export default function UploadSection({
  inspection,
  datasetInspection,
  onModelUploaded,
  onRemoveModel,
  onDatasetUploaded,
  onRemoveDataset,
  onOpenSamplesModal,
  onContinueToModes,
  isProcessing
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const fileInputRef = useRef(null);

  const [isDraggingDs, setIsDraggingDs] = useState(false);
  const [dsProgress, setDsProgress] = useState(null);
  const [dsError, setDsError] = useState(null);
  const dsInputRef = useRef(null);
  const cfgInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    if (!isProcessing) setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (isProcessing) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = async (file) => {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith('.zip') && !lower.endsWith('.onnx') && !lower.endsWith('.pth') && !lower.endsWith('.pt')) {
      setUploadError('Invalid file format. Please upload an ONNX (.onnx), PyTorch (.pth / .pt), or ZIP (.zip) model file.');
      return;
    }

    try {
      setUploadError(null);
      setDsError(null);
      setUploadProgress(0);
      const result = await uploadModelArchive(file, (progress) => {
        setUploadProgress(progress);
      });
      onModelUploaded(result);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message || 'Failed to upload model.';
      setUploadError(msg);
    } finally {
      setUploadProgress(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleCompanionConfigSelect = async (e) => {
    if (!e.target.files || e.target.files.length === 0 || !inspection?.session_id) return;
    const file = e.target.files[0];
    try {
      setUploadError(null);
      const updated = await uploadCompanionConfig(inspection.session_id, file);
      onModelUploaded(updated);
    } catch (err) {
      setUploadError(err.response?.data?.detail || err.message || 'Failed to attach configuration file.');
    } finally {
      if (cfgInputRef.current) cfgInputRef.current.value = '';
    }
  };

  const handleDsDrop = (e) => {
    e.preventDefault();
    setIsDraggingDs(false);
    if (isProcessing || !inspection) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processDatasetFile(e.dataTransfer.files[0]);
    }
  };

  const handleDsSelect = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processDatasetFile(e.target.files[0]);
    }
  };

  const processDatasetFile = async (file) => {
    if (!inspection?.session_id) {
      setDsError('Please upload your ML Model file first.');
      return;
    }
    if (!file.name.toLowerCase().endsWith('.zip')) {
      setDsError('Invalid dataset format. Please upload a ZIP archive (.zip).');
      return;
    }

    try {
      setDsError(null);
      setDsProgress(0);
      const res = await uploadValidationDataset(inspection.session_id, file, (progress) => {
        setDsProgress(progress);
      });
      onDatasetUploaded(res);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message || 'Failed to upload dataset archive.';
      setDsError(msg);
    } finally {
      setDsProgress(null);
      if (dsInputRef.current) dsInputRef.current.value = '';
    }
  };

  const handleRemoveDs = async () => {
    if (!inspection?.session_id) return;
    try {
      await removeValidationDataset(inspection.session_id);
      onRemoveDataset();
    } catch (err) {
      onRemoveDataset();
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', marginBottom: '26px' }}>
      {/* STEP 1: MODEL UPLOAD */}
      <div className="glass-panel" style={{ padding: '26px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <h2 style={{ fontSize: '1.22rem', fontWeight: '700', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <UploadCloud size={20} color="#0f766e" /> Upload ML Model
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginTop: '3px' }}>
              Upload a pretrained ONNX (<code>.onnx</code>), PyTorch (<code>.pth</code> / <code>.pt</code>), or packaged ZIP (<code>.zip</code>) model.
            </p>
          </div>

          {!inspection && (
            <button
              type="button"
              className="btn-secondary"
              onClick={onOpenSamplesModal}
              disabled={isProcessing}
            >
              <Sparkles size={15} color="#0f766e" /> Load Sample Model
            </button>
          )}
        </div>

        {uploadError && (
          <div style={{
            backgroundColor: '#fef2f2',
            border: '1px solid rgba(220, 38, 38, 0.28)',
            borderRadius: 'var(--radius-sm)',
            padding: '12px 16px',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            color: '#991b1b',
            fontSize: '0.9rem',
            marginBottom: '16px'
          }}>
            <AlertTriangle size={18} />
            <span>{uploadError}</span>
          </div>
        )}

        {!inspection ? (
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => !isProcessing && fileInputRef.current?.click()}
            style={{
              border: isDragging ? '2px dashed #0f766e' : '2px dashed rgba(13, 148, 136, 0.30)',
              background: isDragging
                ? 'linear-gradient(135deg, #d1fae5 0%, #ccfbf1 100%)'
                : 'linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)',
              borderRadius: 'var(--radius-md)',
              padding: '42px 24px',
              textAlign: 'center',
              cursor: isProcessing ? 'not-allowed' : 'pointer',
              transition: 'all 0.25s ease'
            }}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileSelect}
              accept=".onnx,.pth,.pt,.zip"
              style={{ display: 'none' }}
              disabled={isProcessing}
            />

            <div
              className="icon-hover-wrap"
              style={{
              width: '62px',
              height: '62px',
              borderRadius: '50%',
              background: 'linear-gradient(135deg, #d1fae5 0%, #ccfbf1 100%)',
              border: '1px solid rgba(13, 148, 136, 0.25)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              margin: '0 auto 14px',
              color: '#0f766e',
              boxShadow: '0 6px 16px rgba(15, 118, 110, 0.14)'
            }}>
              <FileArchive size={28} />
            </div>

            <h3 style={{ fontSize: '1.08rem', fontWeight: '700', color: 'var(--text-main)', marginBottom: '6px' }}>
              {isDragging ? 'Drop your model file here' : 'Drag & drop .onnx, .pth, .pt, or .zip model file here'}
            </h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginBottom: '14px' }}>
              or click to browse files
            </p>

            <div style={{ display: 'inline-flex', gap: '8px', flexWrap: 'wrap', justifyContent: 'center' }}>
              <span className="badge badge-soft">Max 250 MB</span>
              <span className="badge badge-teal">ONNX (.onnx)</span>
              <span className="badge badge-mint">PyTorch (.pth / .pt)</span>
              <span className="badge badge-soft">ZIP Archive (.zip)</span>
            </div>

            {uploadProgress !== null && (
              <div style={{ maxWidth: '320px', margin: '20px auto 0' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '4px' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Uploading Model...</span>
                  <span style={{ color: 'var(--accent-teal)', fontWeight: '700' }}>{uploadProgress}%</span>
                </div>
                <div style={{ height: '7px', backgroundColor: 'rgba(13, 148, 136, 0.16)', borderRadius: '999px', overflow: 'hidden' }}>
                  <div style={{ height: '100%', width: `${uploadProgress}%`, background: 'linear-gradient(90deg, #0f766e, #10b981)', transition: 'width 0.2s' }} />
                </div>
              </div>
            )}
          </div>
        ) : (
          <div style={{
            background: 'linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)',
            border: '1px solid rgba(13, 148, 136, 0.28)',
            borderRadius: 'var(--radius-md)',
            padding: '18px 22px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '16px',
            flexWrap: 'wrap'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
              <div
                className="icon-hover-wrap"
                style={{
                width: '44px',
                height: '44px',
                borderRadius: '12px',
                background: 'linear-gradient(135deg, #0f766e 0%, #0d9488 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#ffffff',
                boxShadow: '0 6px 14px rgba(15, 118, 110, 0.22)'
              }}>
                <CheckCircle2 size={22} />
              </div>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '3px', flexWrap: 'wrap' }}>
                  <span style={{ fontWeight: '700', fontSize: '1.05rem', color: 'var(--text-main)' }}>
                    {inspection.filename}
                  </span>
                  <span className={inspection.framework === 'onnx' ? 'badge badge-teal' : 'badge badge-mint'}>
                    {inspection.framework.toUpperCase()}
                  </span>
                </div>
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
                  <span>Model Size: <strong style={{ color: 'var(--text-main)' }}>{inspection.original_model_size_mb} MB</strong></span>
                  {inspection.num_classes > 0 && (
                    <span>Output Classes: <strong style={{ color: 'var(--accent-teal)' }}>{inspection.num_classes}</strong></span>
                  )}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => cfgInputRef.current?.click()}
                disabled={isProcessing}
                style={{ fontSize: '0.82rem' }}
                title="Optional: Attach class_names.json, config.json, or model definition"
              >
                + Attach Config / Labels
              </button>
              <input
                type="file"
                ref={cfgInputRef}
                onChange={handleCompanionConfigSelect}
                accept=".json,.txt,.py,.yaml,.yml,.data"
                style={{ display: 'none' }}
                disabled={isProcessing}
              />
              <button
                type="button"
                className="btn-secondary"
                onClick={() => fileInputRef.current?.click()}
                disabled={isProcessing}
                style={{ fontSize: '0.84rem' }}
              >
                <RefreshCw size={14} /> Replace Model
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={onRemoveModel}
                disabled={isProcessing}
                style={{ fontSize: '0.84rem' }}
              >
                <Trash2 size={14} /> Remove
              </button>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileSelect}
                accept=".onnx,.pth,.pt,.zip"
                style={{ display: 'none' }}
                disabled={isProcessing}
              />
            </div>
          </div>
        )}
      </div>

      {/* STEP 2: DATASET ZIP UPLOAD */}
      {inspection && (
        <div className="glass-panel" style={{ padding: '26px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px', flexWrap: 'wrap', gap: '10px' }}>
            <div>
              <h2 style={{ fontSize: '1.18rem', fontWeight: '700', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Database size={19} color="#0d9488" /> Upload Dataset (ZIP)
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', marginTop: '2px' }}>
                Upload a labelled dataset ZIP to evaluate accuracy and confusion matrix.
              </p>
            </div>
            <span className={datasetInspection ? 'badge badge-teal' : 'badge badge-mint'}>
              {datasetInspection ? 'Dataset Uploaded' : 'Optional'}
            </span>
          </div>

          {dsError && (
            <div style={{
              backgroundColor: '#fef2f2',
              border: '1px solid rgba(220, 38, 38, 0.28)',
              borderRadius: 'var(--radius-sm)',
              padding: '12px 16px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
              color: '#991b1b',
              fontSize: '0.88rem',
              marginBottom: '14px'
            }}>
              <AlertTriangle size={18} />
              <span>{dsError}</span>
            </div>
          )}

          {!datasetInspection ? (
            <div
              onDragOver={(e) => { e.preventDefault(); if (!isProcessing) setIsDraggingDs(true); }}
              onDragLeave={() => setIsDraggingDs(false)}
              onDrop={handleDsDrop}
              onClick={() => !isProcessing && dsInputRef.current?.click()}
              style={{
                border: isDraggingDs ? '2px dashed #0f766e' : '2px dashed rgba(13, 148, 136, 0.28)',
                background: isDraggingDs
                  ? 'linear-gradient(135deg, #d1fae5 0%, #ccfbf1 100%)'
                  : 'rgba(236, 253, 245, 0.65)',
                borderRadius: 'var(--radius-md)',
                padding: '28px 20px',
                textAlign: 'center',
                cursor: isProcessing ? 'not-allowed' : 'pointer',
                transition: 'all 0.2s ease'
              }}
            >
              <input
                type="file"
                ref={dsInputRef}
                onChange={handleDsSelect}
                accept=".zip"
                style={{ display: 'none' }}
                disabled={isProcessing}
              />

              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '10px', marginBottom: '8px' }}>
                <Database size={24} color="#0d9488" />
                <span style={{ fontWeight: '700', fontSize: '1rem', color: 'var(--text-main)' }}>
                  {isDraggingDs ? 'Drop Dataset ZIP here' : 'Click or drag & drop labelled Dataset ZIP'}
                </span>
              </div>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.83rem' }}>
                Supports class folders, train/val/test folders, CSV manifests, or <code>.npz/.npy</code> arrays.
              </p>

              {dsProgress !== null && (
                <div style={{ maxWidth: '300px', margin: '12px auto 0' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '4px' }}>
                    <span style={{ color: 'var(--text-muted)' }}>Uploading Dataset...</span>
                    <span style={{ color: 'var(--accent-teal)', fontWeight: '700' }}>{dsProgress}%</span>
                  </div>
                  <div style={{ height: '6px', backgroundColor: 'rgba(13, 148, 136, 0.16)', borderRadius: '999px', overflow: 'hidden' }}>
                    <div style={{ height: '100%', width: `${dsProgress}%`, background: 'linear-gradient(90deg, #0f766e, #10b981)' }} />
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div style={{
              background: 'linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)',
              border: '1px solid rgba(13, 148, 136, 0.28)',
              borderRadius: 'var(--radius-md)',
              padding: '18px 20px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                  <CheckCircle2 size={20} color="#0f766e" />
                  <span style={{ fontWeight: '700', color: 'var(--text-main)', fontSize: '1rem' }}>
                    {datasetInspection.dataset_filename}
                  </span>
                </div>

                <div style={{ display: 'flex', gap: '8px' }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => dsInputRef.current?.click()}
                    disabled={isProcessing}
                    style={{ fontSize: '0.8rem', padding: '6px 12px' }}
                  >
                    <RefreshCw size={13} /> Replace Dataset
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={handleRemoveDs}
                    disabled={isProcessing}
                    style={{ fontSize: '0.8rem', padding: '6px 12px' }}
                  >
                    <Trash2 size={13} /> Remove
                  </button>
                  <input
                    type="file"
                    ref={dsInputRef}
                    onChange={handleDsSelect}
                    accept=".zip"
                    style={{ display: 'none' }}
                    disabled={isProcessing}
                  />
                </div>
              </div>

              <div style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
                gap: '12px'
              }}>
                <div className="sub-card" style={{ padding: '10px 14px' }}>
                  <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>Total Samples</div>
                  <div style={{ fontSize: '1.05rem', fontWeight: '700', color: 'var(--text-main)' }}>{datasetInspection.total_images}</div>
                </div>
                <div className="sub-card" style={{ padding: '10px 14px' }}>
                  <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>Classes Detected</div>
                  <div style={{ fontSize: '1.05rem', fontWeight: '700', color: 'var(--accent-teal)' }}>
                    {datasetInspection.num_classes_detected}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Continue Button */}
          <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '20px' }}>
            <button
              type="button"
              className="btn-primary"
              onClick={onContinueToModes}
              disabled={isProcessing}
            >
              <span>Continue to Compression Selection</span>
              <ArrowRight size={17} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
