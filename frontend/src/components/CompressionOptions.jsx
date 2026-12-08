import React from 'react';
import {
  Zap,
  ArrowRight,
  ArrowLeft,
  Home,
  Check,
  Cpu,
  Sliders,
  Database,
  FileArchive,
  Sparkles
} from 'lucide-react';

function UploadedSummaryStrip({ inspection, datasetInspection }) {
  if (!inspection) return null;
  return (
    <div className="sub-card" style={{
      padding: '14px 18px',
      marginBottom: '22px',
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'center',
      flexWrap: 'wrap',
      gap: '12px'
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
        <span className="badge badge-teal">
          <FileArchive size={13} /> Model: {inspection.filename} ({inspection.original_model_size_mb} MB)
        </span>
        {datasetInspection ? (
          <span className="badge badge-mint">
            <Database size={13} /> Dataset: {datasetInspection.dataset_filename} ({datasetInspection.total_images} samples, {datasetInspection.num_classes_detected} classes)
          </span>
        ) : (
          <span className="badge badge-soft">
            <Database size={13} /> No external dataset attached
          </span>
        )}
      </div>
      <span className="badge badge-soft">{inspection.framework.toUpperCase()}</span>
    </div>
  );
}

function PageNavHeader({ stepLabel, onBack, onHome, disabled }) {
  return (
    <div style={{
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'center',
      flexWrap: 'wrap',
      gap: '10px',
      marginBottom: '18px'
    }}>
      <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
        <button type="button" className="btn-secondary" onClick={onBack} disabled={disabled}>
          <ArrowLeft size={15} /> Back
        </button>
        <button type="button" className="btn-secondary" onClick={onHome} disabled={disabled}>
          <Home size={15} /> Home
        </button>
      </div>
      <span className="badge badge-teal">{stepLabel}</span>
    </div>
  );
}

export default function CompressionOptions({
  currentPage,
  inspection,
  datasetInspection,
  selectedLevel,
  onSelectLevel,
  deviceReq,
  onChangeDeviceReq,
  onSelectModePage,
  onBack,
  onHome,
  onStartCompression,
  originalSizeMb,
  framework,
  requiresArchitecture,
  exportOnnx,
  onChangeExportOnnx,
  isProcessing
}) {
  const manualLevels = [
    {
      id: 'light_30',
      pct: '30%',
      title: '30% Compression',
      badgeCls: 'badge-soft',
      color: '#0d9488',
      bgActive: 'linear-gradient(135deg, #ffffff 0%, #d1fae5 100%)',
      desc: 'Gentle size reduction suited for models where minimal weight modification is preferred.',
      estMb: (originalSizeMb * 0.70).toFixed(2)
    },
    {
      id: 'moderate_50',
      pct: '50%',
      title: '50% Compression',
      badgeCls: 'badge-mint',
      color: '#0f766e',
      bgActive: 'linear-gradient(135deg, #ecfdf5 0%, #ccfbf1 100%)',
      desc: 'Recommended half-size model compression converting weights to compact FP16 format.',
      estMb: (originalSizeMb * 0.50).toFixed(2)
    },
    {
      id: 'aggressive_70',
      pct: '70%',
      title: '70% Compression',
      badgeCls: 'badge-teal',
      color: '#115e59',
      bgActive: 'linear-gradient(135deg, #d1fae5 0%, #f0fdfa 100%)',
      desc: 'Maximum compression targeting tight edge storage using quantized or pruned representations.',
      estMb: (originalSizeMb * 0.30).toFixed(2)
    }
  ];

  const updateReq = (field, value) => {
    onChangeDeviceReq({
      ...deviceReq,
      [field]: value
    });
  };

  /* PAGE 2: COMPRESSION SELECTION */
  if (currentPage === 'mode_select') {
    return (
      <div className="glass-panel page-transition" style={{ padding: '28px', marginBottom: '26px' }}>
        <PageNavHeader
          stepLabel="Compression Selection"
          onBack={onBack}
          onHome={onHome}
          disabled={isProcessing}
        />

        <UploadedSummaryStrip inspection={inspection} datasetInspection={datasetInspection} />

        <div style={{ textAlign: 'center', marginBottom: '26px' }}>
          <h2 style={{ fontSize: '1.45rem', fontWeight: '800', color: 'var(--accent-teal-dark)', marginBottom: '6px' }}>
            Choose Compression Method
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.92rem' }}>
            Pick whether you want Automatic Compression tailored to your target hardware or Manual Compression at a fixed target percentage.
          </p>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
          gap: '20px'
        }}>
          {/* OPTION 1: AUTOMATIC COMPRESSION */}
          <div style={{
            background: 'linear-gradient(145deg, #ffffff 0%, #d1fae5 100%)',
            border: '1.5px solid rgba(13, 148, 136, 0.28)',
            borderRadius: 'var(--radius-lg)',
            padding: '26px',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
            boxShadow: '0 10px 26px -10px rgba(15, 118, 110, 0.16)'
          }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                <span className="badge badge-teal"><Cpu size={13} /> OPTION 1</span>
                <Sparkles size={20} color="#0f766e" />
              </div>
              <h3 style={{ fontSize: '1.25rem', fontWeight: '800', color: 'var(--accent-teal-dark)', marginBottom: '8px' }}>
                Automatic Compression
              </h3>
              <p style={{ fontSize: '0.88rem', color: 'var(--text-body)', lineHeight: 1.55, marginBottom: '22px' }}>
                Enter your target device's available RAM, storage, processor, and maximum model size. The system automatically runs the optimal adaptive compression pipeline.
              </p>
            </div>

            <button
              type="button"
              className="btn-primary"
              onClick={() => onSelectModePage('auto')}
              style={{ width: '100%' }}
            >
              <span>Automatic Compression</span>
              <ArrowRight size={17} />
            </button>
          </div>

          {/* OPTION 2: MANUAL COMPRESSION */}
          <div style={{
            background: 'linear-gradient(145deg, #ffffff 0%, #ecfdf5 100%)',
            border: '1.5px solid rgba(13, 148, 136, 0.28)',
            borderRadius: 'var(--radius-lg)',
            padding: '26px',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
            boxShadow: '0 10px 26px -10px rgba(15, 118, 110, 0.16)'
          }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                <span className="badge badge-mint"><Sliders size={13} /> OPTION 2</span>
              </div>
              <h3 style={{ fontSize: '1.25rem', fontWeight: '800', color: 'var(--accent-teal-dark)', marginBottom: '8px' }}>
                Manual Compression
              </h3>
              <p style={{ fontSize: '0.88rem', color: 'var(--text-body)', lineHeight: 1.55, marginBottom: '22px' }}>
                Directly choose between <strong>30%</strong>, <strong>50%</strong>, or <strong>70%</strong> model compression targets and run compression on your uploaded model right away.
              </p>
            </div>

            <button
              type="button"
              className="btn-primary"
              onClick={() => onSelectModePage('manual')}
              style={{ width: '100%' }}
            >
              <span>Manual Compression</span>
              <ArrowRight size={17} />
            </button>
          </div>
        </div>
      </div>
    );
  }

  /* PAGE 3: AUTOMATIC COMPRESSION */
  if (currentPage === 'auto') {
    return (
      <div className="glass-panel page-transition" style={{ padding: '28px', marginBottom: '26px' }}>
        <PageNavHeader
          stepLabel="Automatic Compression"
          onBack={onBack}
          onHome={onHome}
          disabled={isProcessing}
        />

        <UploadedSummaryStrip inspection={inspection} datasetInspection={datasetInspection} />

        <div style={{ marginBottom: '20px' }}>
          <h2 style={{ fontSize: '1.3rem', fontWeight: '800', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={20} color="#0f766e" /> Target Hardware Constraints
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginTop: '3px' }}>
            Enter your target deployment device details so automatic compression adapts to your hardware budget.
          </p>
        </div>

        <div className="sub-card" style={{ padding: '22px', marginBottom: '22px' }}>
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: '16px'
          }}>
            <div>
              <label style={{ display: 'block', fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: '600' }}>
                Available RAM (GB)
              </label>
              <input
                className="studio-input"
                type="number"
                step="0.25"
                min="0.25"
                max="256"
                disabled={isProcessing}
                value={deviceReq.available_ram_gb}
                onChange={(e) => updateReq('available_ram_gb', parseFloat(e.target.value) || 0.5)}
                style={{ fontFamily: 'var(--font-mono)' }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: '600' }}>
                Available Storage Space (GB)
              </label>
              <input
                className="studio-input"
                type="number"
                step="0.1"
                min="0.01"
                max="2048"
                disabled={isProcessing}
                value={deviceReq.available_storage_gb}
                onChange={(e) => updateReq('available_storage_gb', parseFloat(e.target.value) || 0.1)}
                style={{ fontFamily: 'var(--font-mono)' }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: '600' }}>
                Processor Type
              </label>
              <select
                className="studio-input"
                disabled={isProcessing}
                value={deviceReq.processor_type}
                onChange={(e) => updateReq('processor_type', e.target.value)}
              >
                <option value="CPU">CPU (x86 / ARM)</option>
                <option value="GPU">GPU (CUDA / Metal / OpenCL)</option>
                <option value="NPU">NPU (Edge Neural Accelerator)</option>
              </select>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: '600' }}>
                Target Device Tier
              </label>
              <select
                className="studio-input"
                disabled={isProcessing}
                value={deviceReq.target_device}
                onChange={(e) => updateReq('target_device', e.target.value)}
              >
                <option value="Low-end">Low-end (IoT / Microcontroller / RPi)</option>
                <option value="Mid-range">Mid-range (Mobile / Tablet)</option>
                <option value="High-end">High-end (Desktop / Cloud Edge)</option>
              </select>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: '600' }}>
                Max Target Model Size (MB)
              </label>
              <input
                className="studio-input"
                type="number"
                step="0.1"
                min="0.1"
                max="2000"
                disabled={isProcessing}
                value={deviceReq.max_compressed_size_mb}
                onChange={(e) => updateReq('max_compressed_size_mb', parseFloat(e.target.value) || 0.5)}
                style={{ fontFamily: 'var(--font-mono)' }}
              />
            </div>
          </div>
        </div>

        {framework === 'pytorch' && !requiresArchitecture && (
          <div style={{
            marginBottom: '20px',
            padding: '12px 16px',
            borderRadius: 'var(--radius-sm)',
            background: '#ecfdf5',
            border: '1px solid rgba(13, 148, 136, 0.22)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            flexWrap: 'wrap'
          }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: isProcessing ? 'not-allowed' : 'pointer', fontSize: '0.86rem', color: 'var(--text-main)' }}>
              <input
                type="checkbox"
                checked={Boolean(exportOnnx)}
                disabled={isProcessing}
                onChange={(e) => onChangeExportOnnx && onChangeExportOnnx(e.target.checked)}
                style={{ width: '16px', height: '16px', accentColor: '#0f766e' }}
              />
              <span>
                <strong>Optional Deployment Export:</strong> Include an exported <code>.onnx</code> copy inside the output archive
              </span>
            </label>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'center' }}>
          <button
            type="button"
            className="btn-primary"
            onClick={() => onStartCompression('auto')}
            disabled={isProcessing}
            style={{ fontSize: '1.02rem', padding: '14px 36px', minWidth: '280px' }}
          >
            {isProcessing ? (
              <span>Compressing Model...</span>
            ) : (
              <>
                <Zap size={18} />
                <span>Run Automatic Compression</span>
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </div>
      </div>
    );
  }

  /* PAGE 4: MANUAL COMPRESSION */
  if (currentPage === 'manual') {
    return (
      <div className="glass-panel page-transition" style={{ padding: '28px', marginBottom: '26px' }}>
        <PageNavHeader
          stepLabel="Manual Compression"
          onBack={onBack}
          onHome={onHome}
          disabled={isProcessing}
        />

        <UploadedSummaryStrip inspection={inspection} datasetInspection={datasetInspection} />

        <div style={{ marginBottom: '20px' }}>
          <h2 style={{ fontSize: '1.3rem', fontWeight: '800', color: 'var(--accent-teal-dark)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Sliders size={20} color="#0f766e" /> Select Compression Level
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginTop: '3px' }}>
            Choose one compression level below and click Run Compression.
          </p>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(255px, 1fr))',
          gap: '16px',
          marginBottom: '24px'
        }}>
          {manualLevels.map((lvl) => {
            const active = selectedLevel === lvl.id;
            return (
              <div
                key={lvl.id}
                onClick={() => !isProcessing && onSelectLevel(lvl.id)}
                style={{
                  border: active ? `2px solid ${lvl.color}` : '1px solid var(--border-color)',
                  background: active ? lvl.bgActive : '#ffffff',
                  borderRadius: 'var(--radius-md)',
                  padding: '22px',
                  cursor: isProcessing ? 'not-allowed' : 'pointer',
                  transition: 'all 0.2s ease',
                  position: 'relative',
                  boxShadow: active ? '0 10px 24px -8px rgba(15, 118, 110, 0.22)' : 'none'
                }}
              >
                {active && (
                  <div style={{
                    position: 'absolute',
                    top: '14px',
                    right: '14px',
                    width: '24px',
                    height: '24px',
                    borderRadius: '50%',
                    background: 'linear-gradient(135deg, #0f766e, #10b981)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: '#ffffff'
                  }}>
                    <Check size={14} strokeWidth={3} />
                  </div>
                )}

                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '10px', flexWrap: 'wrap' }}>
                  <span className={`badge ${lvl.badgeCls}`}>{lvl.pct} TARGET</span>
                </div>

                <h3 style={{ fontSize: '1.16rem', fontWeight: '800', color: 'var(--accent-teal-dark)', marginBottom: '6px' }}>
                  {lvl.title}
                </h3>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', lineHeight: 1.48, marginBottom: '14px' }}>
                  {lvl.desc}
                </p>

                <div style={{
                  background: '#f7fffc',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid rgba(13, 148, 136, 0.14)',
                  fontSize: '0.82rem',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center'
                }}>
                  <span style={{ color: 'var(--text-muted)' }}>Estimated Size:</span>
                  <strong style={{ color: 'var(--accent-teal-dark)', fontFamily: 'var(--font-mono)' }}>~{lvl.estMb} MB</strong>
                </div>
              </div>
            );
          })}
        </div>

        {framework === 'pytorch' && !requiresArchitecture && (
          <div style={{
            marginBottom: '20px',
            padding: '12px 16px',
            borderRadius: 'var(--radius-sm)',
            background: '#ecfdf5',
            border: '1px solid rgba(13, 148, 136, 0.22)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            flexWrap: 'wrap'
          }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: isProcessing ? 'not-allowed' : 'pointer', fontSize: '0.86rem', color: 'var(--text-main)' }}>
              <input
                type="checkbox"
                checked={Boolean(exportOnnx)}
                disabled={isProcessing}
                onChange={(e) => onChangeExportOnnx && onChangeExportOnnx(e.target.checked)}
                style={{ width: '16px', height: '16px', accentColor: '#0f766e' }}
              />
              <span>
                <strong>Optional Deployment Export:</strong> Include an exported <code>.onnx</code> copy inside the output archive
              </span>
            </label>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'center' }}>
          <button
            type="button"
            className="btn-primary"
            onClick={() => onStartCompression('manual')}
            disabled={isProcessing}
            style={{ fontSize: '1.02rem', padding: '14px 36px', minWidth: '280px' }}
          >
            {isProcessing ? (
              <span>Compressing Model...</span>
            ) : (
              <>
                <Zap size={18} />
                <span>Run Compression</span>
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </div>
      </div>
    );
  }

  return null;
}
