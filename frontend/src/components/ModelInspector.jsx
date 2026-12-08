import React, { useState, useEffect } from 'react';
import { Activity, AlertTriangle } from 'lucide-react';
import { selectPytorchArchitecture } from '../api/client';

export default function ModelInspector({ inspection, onArchitectureBound, isProcessing }) {
  const [archPreset, setArchPreset] = useState('');
  const [numClassesInput, setNumClassesInput] = useState('');
  const [bindingArch, setBindingArch] = useState(false);
  const [archError, setArchError] = useState(null);

  useEffect(() => {
    if (inspection) {
      setArchPreset(inspection.suggested_architecture_preset || inspection.supported_architecture_presets?.[0] || 'resnet18');
      setNumClassesInput(inspection.num_classes > 0 ? String(inspection.num_classes) : '');
      setArchError(null);
    }
  }, [inspection]);

  if (!inspection) return null;

  const handleBindArchitecture = async () => {
    if (!archPreset || !inspection?.session_id) return;
    try {
      setBindingArch(true);
      setArchError(null);
      const updated = await selectPytorchArchitecture(inspection.session_id, {
        architecturePreset: archPreset,
        numClasses: numClassesInput || null,
      });
      if (onArchitectureBound) onArchitectureBound(updated);
    } catch (err) {
      setArchError(err.response?.data?.detail || err.message || 'Failed to bind architecture preset.');
    } finally {
      setBindingArch(false);
    }
  };

  const formatParamCount = (num) => {
    if (num >= 1e6) return (num / 1e6).toFixed(2) + ' M';
    if (num >= 1e3) return (num / 1e3).toFixed(2) + ' K';
    return num.toLocaleString();
  };

  return (
    <div className="glass-panel" style={{ padding: '26px', marginBottom: '26px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', flexWrap: 'wrap', gap: '10px' }}>
        <div>
          <h2 style={{ fontSize: '1.22rem', fontWeight: '700', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Activity size={20} color="#0f766e" /> Model Overview
          </h2>
        </div>
        <span className="badge badge-teal">
          {inspection.framework.toUpperCase()} Model
        </span>
      </div>

      {inspection.requires_architecture && (
        <div style={{
          background: '#fef3c7',
          border: '1px solid rgba(180, 83, 9, 0.3)',
          borderRadius: 'var(--radius-md)',
          padding: '16px 20px',
          marginBottom: '20px'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#92400e', fontWeight: '700', fontSize: '0.94rem', marginBottom: '6px' }}>
            <AlertTriangle size={17} /> Weights-Only PyTorch File — Optional Architecture Selection
          </div>
          <p style={{ color: '#78350f', fontSize: '0.83rem', marginBottom: '12px', lineHeight: 1.45 }}>
            Select an architecture preset below (or attach a definition file above) to enable full model compression.
          </p>

          {archError && (
            <div style={{ color: '#991b1b', fontSize: '0.82rem', marginBottom: '10px', fontWeight: '600' }}>
              Error: {archError}
            </div>
          )}

          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', alignItems: 'flex-end' }}>
            <div style={{ minWidth: '220px' }}>
              <label style={{ display: 'block', fontSize: '0.75rem', color: '#78350f', marginBottom: '4px', fontWeight: '600' }}>
                Architecture Preset {inspection.suggested_architecture_preset ? `(Suggested: ${inspection.suggested_architecture_preset})` : ''}
              </label>
              <select
                className="studio-input"
                disabled={isProcessing || bindingArch}
                value={archPreset}
                onChange={(e) => setArchPreset(e.target.value)}
              >
                {(inspection.supported_architecture_presets || []).map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
            </div>
            <div style={{ width: '130px' }}>
              <label style={{ display: 'block', fontSize: '0.75rem', color: '#78350f', marginBottom: '4px', fontWeight: '600' }}>
                Output Classes
              </label>
              <input
                className="studio-input"
                type="number"
                min="2"
                placeholder="Auto"
                disabled={isProcessing || bindingArch}
                value={numClassesInput}
                onChange={(e) => setNumClassesInput(e.target.value)}
                style={{ fontFamily: 'var(--font-mono)' }}
              />
            </div>
            <button
              type="button"
              className="btn-secondary"
              disabled={isProcessing || bindingArch}
              onClick={handleBindArchitecture}
              style={{ padding: '9px 16px', fontSize: '0.86rem' }}
            >
              {bindingArch ? 'Applying...' : 'Apply Architecture'}
            </button>
          </div>
        </div>
      )}

      {/* Primary Metrics Grid */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
        gap: '14px',
        marginBottom: inspection.class_names?.length > 0 ? '18px' : '0'
      }}>
        <div className="sub-card" style={{ padding: '14px 18px' }}>
          <div style={{ color: 'var(--text-dim)', fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px', fontWeight: '600' }}>
            Architecture
          </div>
          <div style={{ fontWeight: '700', fontSize: '1.05rem', color: 'var(--text-main)' }}>
            {inspection.architecture}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '2px' }}>
            Framework: {inspection.framework.toUpperCase()}
          </div>
        </div>

        <div className="sub-card" style={{ padding: '14px 18px' }}>
          <div style={{ color: 'var(--text-dim)', fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px', fontWeight: '600' }}>
            Total Parameters
          </div>
          <div style={{ fontWeight: '800', fontSize: '1.08rem', color: 'var(--accent-teal)' }}>
            {formatParamCount(inspection.total_parameters)}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '2px' }}>
            {inspection.total_parameters.toLocaleString()} elements
          </div>
        </div>

        <div className="sub-card" style={{ padding: '14px 18px' }}>
          <div style={{ color: 'var(--text-dim)', fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px', fontWeight: '600' }}>
            Original Model Size
          </div>
          <div style={{ fontWeight: '800', fontSize: '1.08rem', color: 'var(--accent-teal-dark)' }}>
            {inspection.original_model_size_mb} MB
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '2px' }}>
            Archive: {inspection.original_zip_size_mb} MB
          </div>
        </div>
      </div>

      {inspection.class_names?.length > 0 && (
        <div className="sub-card" style={{ padding: '14px 18px' }}>
          <div style={{ color: 'var(--accent-teal-dark)', fontWeight: '700', fontSize: '0.85rem', marginBottom: '8px' }}>
            Output Classes ({inspection.class_names.length})
          </div>
          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', maxHeight: '86px', overflowY: 'auto' }}>
            {inspection.class_names.map((cls, idx) => (
              <span key={idx} className="badge badge-soft" style={{ fontSize: '0.72rem' }}>
                {idx}: {cls}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
