import React, { useState, useEffect } from 'react';
import { Sparkles, ArrowRight, X } from 'lucide-react';
import { fetchSampleModels, loadSampleModel } from '../api/client';

export default function SampleModelsSelector({ isOpen, onClose, onModelLoaded, setLoading, setError }) {
  const [samples, setSamples] = useState([]);
  const [loadingSamples, setLoadingSamples] = useState(false);

  useEffect(() => {
    if (isOpen) {
      loadSamples();
    }
  }, [isOpen]);

  const loadSamples = async () => {
    try {
      setLoadingSamples(true);
      const data = await fetchSampleModels();
      setSamples(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingSamples(false);
    }
  };

  const handleSelect = async (sampleId) => {
    try {
      onClose();
      setLoading(true);
      setError(null);
      const inspectionData = await loadSampleModel(sampleId);
      onModelLoaded(inspectionData);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Failed to load sample model.');
    } finally {
      setLoading(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div style={{
      position: 'fixed',
      inset: 0,
      backgroundColor: 'rgba(15, 46, 43, 0.42)',
      backdropFilter: 'blur(8px)',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      zIndex: 1000,
      padding: '20px'
    }}>
      <div className="glass-panel modal-panel-animate" style={{
        maxWidth: '700px',
        width: '100%',
        maxHeight: '86vh',
        overflowY: 'auto',
        padding: '26px',
        position: 'relative',
        background: 'linear-gradient(155deg, #ffffff 0%, #f0fdfa 60%, #ecfdf5 100%)'
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
          <div>
            <h3 style={{ fontSize: '1.3rem', fontWeight: '800', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Sparkles size={20} color="#0f766e" /> Sample Model Catalog
            </h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', marginTop: '3px' }}>
              Select a pre-configured model package to test compression right away.
            </p>
          </div>
          <button
            onClick={onClose}
            aria-label="Close catalog"
            style={{
              background: '#d1fae5',
              border: '1px solid rgba(13, 148, 136, 0.26)',
              borderRadius: '50%',
              width: '34px',
              height: '34px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#115e59',
              cursor: 'pointer'
            }}
          >
            <X size={18} />
          </button>
        </div>

        {loadingSamples ? (
          <div style={{ textAlign: 'center', padding: '40px', color: 'var(--text-muted)' }}>
            Loading sample catalog...
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {samples.map((item) => (
              <div
                key={item.id}
                onClick={() => handleSelect(item.id)}
                style={{
                  background: '#ffffff',
                  border: '1px solid rgba(13, 148, 136, 0.2)',
                  borderRadius: 'var(--radius-md)',
                  padding: '16px 20px',
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '16px'
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.borderColor = '#0f766e';
                  e.currentTarget.style.boxShadow = '0 8px 20px -8px rgba(15, 118, 110, 0.24)';
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.borderColor = 'rgba(13, 148, 136, 0.2)';
                  e.currentTarget.style.boxShadow = 'none';
                }}
              >
                <div style={{ flex: 1 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '5px', flexWrap: 'wrap' }}>
                    <span style={{ fontWeight: '700', fontSize: '1rem', color: 'var(--text-main)' }}>{item.title}</span>
                    <span className={item.framework === 'ONNX' ? 'badge badge-teal' : 'badge badge-mint'}>
                      {item.framework}
                    </span>
                  </div>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', marginBottom: '8px' }}>
                    {item.description}
                  </p>
                  <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                    {item.features?.map((f, i) => (
                      <span key={i} className="badge badge-soft" style={{ fontSize: '0.72rem' }}>
                        {f}
                      </span>
                    ))}
                  </div>
                </div>
                <div style={{ color: '#0f766e', display: 'flex', alignItems: 'center', gap: '6px', fontWeight: '700', fontSize: '0.88rem' }}>
                  Load <ArrowRight size={16} />
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
