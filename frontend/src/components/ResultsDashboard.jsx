import React, { useState } from 'react';
import {
  Download,
  ShieldCheck,
  Layers,
  Award,
  Check,
  Activity,
  Grid3x3,
  ArrowLeft,
  Home,
  X,
  AlertTriangle,
  ChevronRight,
  FileArchive
} from 'lucide-react';

export default function ResultsDashboard({ result, onBack, onHome }) {
  const [activePanel, setActivePanel] = useState(null); // null | 'confusion' | 'accuracy'

  if (!result || result.status !== 'completed') return null;

  const validation = result.validation || {};
  const accuracyVerified = Boolean(validation.accuracy_verified);
  const candidateEvals = result.candidate_evaluations || [];
  const perClass = validation.per_class_metrics || [];
  const degradedClasses = validation.degraded_classes || [];
  const confMatrix = validation.confusion_matrix || null;
  const confLabels = validation.confusion_matrix_labels || [];

  const isAuto = result.compression_mode === 'auto';
  const selectedPctLabel =
    result.requested_level === 'light_30'
      ? '30% Compression'
      : result.requested_level === 'aggressive_70' || result.requested_level === 'aggressive'
        ? '70% Compression'
        : '50% Compression';

  const modeLabel = isAuto ? 'Automatic Compression' : `Manual (${selectedPctLabel})`;
  const compressedZipFilename = `compressed_${result.session_id}.zip`;

  return (
    <div className="glass-panel page-transition" style={{ padding: '30px', marginBottom: '40px' }}>
      {/* Top Navigation & Heading */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: '12px',
        paddingBottom: '20px',
        borderBottom: '1px solid var(--border-color)',
        marginBottom: '24px'
      }}>
        <div>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', marginBottom: '8px', flexWrap: 'wrap' }}>
            <span className="badge badge-mint">{modeLabel}</span>
            <span className="badge badge-soft">Precision: {result.compressed_precision}</span>
            {result.exported_onnx_filename && (
              <span className="badge badge-mint">ONNX Export: {result.exported_onnx_filename}</span>
            )}
            {result.best_configuration_selected && (
              <span className="badge badge-teal" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <Award size={13} /> {result.best_configuration_selected}
              </span>
            )}
          </div>
          <h2 style={{ fontSize: '1.52rem', fontWeight: '800', color: 'var(--accent-teal-dark)' }}>
            Compression Complete
          </h2>
        </div>

        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <button type="button" className="btn-secondary" onClick={onBack}>
            <ArrowLeft size={15} /> Back
          </button>
          <button type="button" className="btn-secondary" onClick={onHome}>
            <Home size={15} /> Home
          </button>
        </div>
      </div>

      {/* PROMINENT MAIN DOWNLOAD SECTION (BIGGEST ELEMENT ON THE RESULTS PAGE) */}
      <div style={{
        background: 'linear-gradient(135deg, #d1fae5 0%, #ccfbf1 50%, #ecfdf5 100%)',
        border: '2px solid rgba(15, 118, 110, 0.34)',
        borderRadius: 'var(--radius-lg)',
        padding: '32px 26px',
        marginBottom: '20px',
        textAlign: 'center',
        boxShadow: '0 16px 36px -12px rgba(15, 118, 110, 0.25)'
      }}>
        <div style={{ fontSize: '0.82rem', fontWeight: '800', letterSpacing: '0.06em', textTransform: 'uppercase', color: '#0f766e', marginBottom: '10px' }}>
          Ready for Deployment
        </div>

        <a
          href={result.download_url}
          download
          className="btn-primary"
          style={{
            fontSize: '1.18rem',
            padding: '18px 44px',
            borderRadius: '16px',
            textDecoration: 'none',
            boxShadow: '0 14px 30px -6px rgba(15, 118, 110, 0.45)',
            marginBottom: '14px'
          }}
        >
          <Download size={22} strokeWidth={2.4} />
          <span>Download Compressed Model</span>
        </a>

        <div style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '8px',
          flexWrap: 'wrap',
          color: '#115e59',
          fontSize: '0.9rem',
          fontWeight: '600'
        }}>
          <FileArchive size={16} color="#0f766e" />
          <span style={{ fontFamily: 'var(--font-mono)' }}>{compressedZipFilename}</span>
          <span style={{ color: '#45706a' }}>•</span>
          <span>Compressed Size: <strong>{result.compressed_model_size_mb} MB</strong></span>
        </div>
      </div>

      {/* COMPACT SUMMARY CARDS BELOW MAIN DOWNLOAD SECTION (NO ORIGINAL MODEL DOWNLOAD) */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(165px, 1fr))',
        gap: '12px',
        marginBottom: '26px'
      }}>
        <div className="sub-card" style={{ padding: '12px 14px', background: '#ffffff' }}>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '700' }}>Original Model Size</div>
          <div style={{ fontSize: '1.06rem', fontWeight: '700', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: '3px' }}>
            {result.original_model_size_mb} MB
          </div>
        </div>

        <div className="sub-card" style={{ padding: '12px 14px' }}>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '700' }}>Compressed Model Size</div>
          <div style={{ fontSize: '1.08rem', fontWeight: '800', color: '#0f766e', fontFamily: 'var(--font-mono)', marginTop: '3px' }}>
            {result.compressed_model_size_mb} MB
          </div>
        </div>

        <div className="sub-card" style={{ padding: '12px 14px' }}>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '700' }}>Compression Achieved</div>
          <div style={{ fontSize: '1.08rem', fontWeight: '800', color: '#059669', fontFamily: 'var(--font-mono)', marginTop: '3px' }}>
            {result.actual_model_reduction_percentage}% ({result.compression_ratio}x)
          </div>
        </div>

        <div className="sub-card" style={{ padding: '12px 14px', background: '#ffffff' }}>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '700' }}>Selected Level</div>
          <div style={{ fontSize: '1.02rem', fontWeight: '700', color: '#115e59', marginTop: '3px' }}>
            {isAuto ? 'Automatic' : selectedPctLabel}
          </div>
        </div>
      </div>

      {/* MODEL COMPARISON SECTION */}
      <h3 style={{ fontSize: '1.12rem', fontWeight: '800', color: 'var(--accent-teal-dark)', marginBottom: '14px' }}>
        Original vs. Compressed Model Comparison
      </h3>

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
        gap: '16px',
        marginBottom: '22px'
      }}>
        {/* ORIGINAL MODEL (SECONDARY) */}
        <div className="sub-card" style={{ padding: '18px 20px', background: '#ffffff' }}>
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            borderBottom: '1px solid rgba(13, 148, 136, 0.12)',
            paddingBottom: '10px',
            marginBottom: '12px'
          }}>
            <span style={{ fontWeight: '700', color: 'var(--text-muted)', fontSize: '0.92rem', letterSpacing: '0.03em' }}>
              ORIGINAL MODEL
            </span>
            <span className="badge badge-soft">{result.original_precision}</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.86rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Model Size:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{result.original_model_size_mb} MB</strong>
            </div>
            {accuracyVerified && (
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Accuracy:</span>
                <strong style={{ color: 'var(--text-body)' }}>{validation.original_accuracy}%</strong>
              </div>
            )}
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Inference Time:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{validation.original_latency_ms} ms</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Memory Consumption:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>
                {validation.original_memory_mb != null ? `${validation.original_memory_mb} MB` : 'N/A'}
              </strong>
            </div>
          </div>
        </div>

        {/* COMPRESSED MODEL */}
        <div style={{
          background: 'linear-gradient(135deg, #ffffff 0%, #d1fae5 100%)',
          border: '1.5px solid rgba(15, 118, 110, 0.3)',
          borderRadius: 'var(--radius-md)',
          padding: '18px 20px',
          boxShadow: '0 8px 22px -10px rgba(15, 118, 110, 0.18)'
        }}>
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            borderBottom: '1px solid rgba(13, 148, 136, 0.18)',
            paddingBottom: '10px',
            marginBottom: '12px'
          }}>
            <span style={{ fontWeight: '800', color: 'var(--accent-teal-dark)', fontSize: '0.96rem', letterSpacing: '0.03em' }}>
              COMPRESSED MODEL
            </span>
            <span className="badge badge-teal">{result.compressed_precision}</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.88rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Model Size:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: '#0f766e' }}>
                {result.compressed_model_size_mb} MB
              </strong>
            </div>
            {accuracyVerified && (
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Accuracy:</span>
                <strong style={{ color: '#0f766e' }}>{validation.compressed_accuracy}%</strong>
              </div>
            )}
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Inference Time:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: '#059669' }}>
                {validation.compressed_latency_ms} ms
              </strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Memory Consumption:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: '#115e59' }}>
                {validation.compressed_memory_mb != null
                  ? `${validation.compressed_memory_mb} MB${validation.memory_reduction_percentage > 0 ? ` (-${validation.memory_reduction_percentage}%)` : ''}`
                  : 'N/A'}
              </strong>
            </div>
          </div>
        </div>
      </div>

      {/* SEPARATE MINIMIZED LAUNCHER CARDS: CONFUSION MATRIX & ACCURACY EVALUATOR */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
        gap: '16px',
        marginBottom: '24px'
      }}>
        {/* CONFUSION MATRIX OPTION */}
        <button
          type="button"
          className="feature-launch-card"
          onClick={() => setActivePanel('confusion')}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div
              className="icon-hover-wrap"
              style={{
              width: '42px',
              height: '42px',
              borderRadius: '12px',
              background: '#0f766e',
              color: '#ffffff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0
            }}>
              <Grid3x3 size={20} />
            </div>
            <div>
              <div style={{ fontWeight: '800', fontSize: '1rem', color: 'var(--accent-teal-dark)' }}>
                Confusion Matrix
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {confMatrix && confMatrix.length > 0
                  ? `${confMatrix.length} × ${confMatrix.length} classification matrix — Click to view`
                  : 'Click to view confusion matrix details'}
              </div>
            </div>
          </div>
          <ChevronRight size={18} color="#0f766e" />
        </button>

        {/* ACCURACY EVALUATOR OPTION */}
        <button
          type="button"
          className="feature-launch-card"
          onClick={() => setActivePanel('accuracy')}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div
              className="icon-hover-wrap"
              style={{
              width: '42px',
              height: '42px',
              borderRadius: '12px',
              background: '#059669',
              color: '#ffffff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0
            }}>
              <ShieldCheck size={20} />
            </div>
            <div>
              <div style={{ fontWeight: '800', fontSize: '1rem', color: 'var(--accent-teal-dark)' }}>
                Accuracy Evaluator
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {accuracyVerified
                  ? `Compressed Accuracy: ${validation.compressed_accuracy}% — Click to inspect`
                  : 'Click to view accuracy evaluation details'}
              </div>
            </div>
          </div>
          <ChevronRight size={18} color="#0f766e" />
        </button>
      </div>

      {/* MULTI-CANDIDATE BENCHMARK TABLE */}
      {candidateEvals.length > 0 && (
        <div className="sub-card" style={{ padding: '20px', background: '#ffffff' }}>
          <h4 style={{ fontSize: '0.95rem', fontWeight: '700', color: 'var(--accent-teal-dark)', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Layers size={16} color="#0f766e" /> Evaluated Compression Candidates
          </h4>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.84rem' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid rgba(13, 148, 136, 0.18)', color: 'var(--text-muted)', textAlign: 'left' }}>
                  <th style={{ padding: '9px 10px' }}>Configuration</th>
                  <th style={{ padding: '9px 10px' }}>Precision</th>
                  <th style={{ padding: '9px 10px' }}>Size (MB)</th>
                  <th style={{ padding: '9px 10px' }}>Reduction</th>
                  {accuracyVerified && <th style={{ padding: '9px 10px' }}>Accuracy</th>}
                  <th style={{ padding: '9px 10px' }}>Memory</th>
                  <th style={{ padding: '9px 10px' }}>Latency</th>
                  <th style={{ padding: '9px 10px' }}>Result</th>
                </tr>
              </thead>
              <tbody>
                {candidateEvals.map((cand, idx) => (
                  <tr key={idx} style={{
                    borderBottom: '1px solid rgba(13, 148, 136, 0.1)',
                    background: cand.selected ? 'rgba(209, 250, 229, 0.55)' : 'transparent'
                  }}>
                    <td style={{ padding: '9px 10px', fontWeight: cand.selected ? '700' : '500', color: cand.selected ? '#115e59' : 'var(--text-main)' }}>
                      {cand.name}
                    </td>
                    <td style={{ padding: '9px 10px', color: 'var(--text-body)' }}>{cand.precision}</td>
                    <td style={{ padding: '9px 10px', fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{cand.size_mb} MB</td>
                    <td style={{ padding: '9px 10px', color: '#0f766e', fontWeight: '700' }}>{cand.reduction_percentage}%</td>
                    {accuracyVerified && (
                      <td style={{ padding: '9px 10px', color: '#059669', fontWeight: '700' }}>
                        {cand.compressed_accuracy != null ? `${cand.compressed_accuracy}%` : 'N/A'}
                      </td>
                    )}
                    <td style={{ padding: '9px 10px', fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>
                      {cand.memory_mb != null ? `${cand.memory_mb} MB` : 'N/A'}
                    </td>
                    <td style={{ padding: '9px 10px', fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{cand.latency_ms} ms</td>
                    <td style={{ padding: '9px 10px' }}>
                      {cand.selected ? (
                        <span className="badge badge-teal"><Check size={11} /> Selected</span>
                      ) : (
                        <span className="badge badge-soft">Evaluated</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* POPUP PANEL 1: CONFUSION MATRIX */}
      {activePanel === 'confusion' && (
        <div
          onClick={() => setActivePanel(null)}
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(15, 46, 43, 0.45)',
            backdropFilter: 'blur(6px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 1100,
            padding: '20px'
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="glass-panel modal-panel-animate"
            style={{
              maxWidth: '780px',
              width: '100%',
              maxHeight: '82vh',
              display: 'flex',
              flexDirection: 'column',
              background: 'linear-gradient(155deg, #ffffff 0%, #f0fdfa 100%)',
              border: '1.5px solid rgba(15, 118, 110, 0.3)',
              overflow: 'hidden'
            }}
          >
            {/* Panel Header */}
            <div style={{
              padding: '18px 24px',
              borderBottom: '1px solid var(--border-color)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '12px',
              background: '#ecfdf5'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <Grid3x3 size={20} color="#0f766e" />
                <h3 style={{ fontSize: '1.15rem', fontWeight: '800', color: 'var(--accent-teal-dark)' }}>
                  Confusion Matrix
                </h3>
                {confMatrix && confMatrix.length > 0 && (
                  <span className="badge badge-teal">{confMatrix.length} × {confMatrix.length}</span>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setActivePanel(null)}
                  style={{ padding: '6px 12px', fontSize: '0.82rem' }}
                >
                  <ArrowLeft size={14} /> Back
                </button>
                <button
                  type="button"
                  aria-label="Close Confusion Matrix"
                  onClick={() => setActivePanel(null)}
                  style={{
                    background: '#d1fae5',
                    border: '1px solid rgba(13, 148, 136, 0.25)',
                    borderRadius: '50%',
                    width: '32px',
                    height: '32px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: '#115e59',
                    cursor: 'pointer'
                  }}
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            {/* Panel Body */}
            <div style={{ padding: '20px 24px', overflowY: 'auto', flex: 1 }}>
              {confMatrix && confMatrix.length > 0 ? (
                <>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: '12px' }}>
                    Compressed Model Confusion Matrix — Rows represent True Class, Columns represent Predicted Class.
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ borderCollapse: 'collapse', fontSize: '0.76rem', fontFamily: 'var(--font-mono)' }}>
                      <thead>
                        <tr>
                          <th style={{ padding: '6px 10px', textAlign: 'left', color: 'var(--text-muted)' }}>True \ Pred</th>
                          {confLabels.map((lbl, i) => (
                            <th key={i} title={lbl} style={{ padding: '6px 8px', color: '#0f766e', maxWidth: '90px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {lbl.length > 12 ? lbl.slice(0, 12) + '…' : lbl}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {confMatrix.map((row, rIdx) => {
                          const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                          return (
                            <tr key={rIdx}>
                              <td title={confLabels[rIdx]} style={{ padding: '6px 10px', fontWeight: '600', color: 'var(--text-main)', whiteSpace: 'nowrap', maxWidth: '150px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                                {confLabels[rIdx] || `C${rIdx}`}
                              </td>
                              {row.map((val, cIdx) => {
                                const intensity = val / rowSum;
                                const isDiag = rIdx === cIdx;
                                const bg = val === 0
                                  ? '#f7fffc'
                                  : isDiag
                                    ? `rgba(15, 118, 110, ${0.20 + intensity * 0.70})`
                                    : `rgba(217, 119, 6, ${0.14 + intensity * 0.45})`;
                                const fg = val > 0 && isDiag && intensity > 0.35 ? '#ffffff' : 'var(--text-main)';
                                return (
                                  <td
                                    key={cIdx}
                                    title={`True: ${confLabels[rIdx]} | Pred: ${confLabels[cIdx]} | Count: ${val}`}
                                    style={{
                                      padding: '6px 10px',
                                      textAlign: 'center',
                                      background: bg,
                                      color: val > 0 ? fg : 'var(--text-dim)',
                                      border: '1px solid rgba(13, 148, 136, 0.14)'
                                    }}
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div style={{
                  background: '#ecfdf5',
                  border: '1px solid rgba(13, 148, 136, 0.2)',
                  borderRadius: 'var(--radius-md)',
                  padding: '24px',
                  textAlign: 'center',
                  color: 'var(--text-body)'
                }}>
                  <Grid3x3 size={28} color="#0f766e" style={{ marginBottom: '10px' }} />
                  <div style={{ fontWeight: '700', marginBottom: '6px', color: 'var(--accent-teal-dark)' }}>
                    No Confusion Matrix Available
                  </div>
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-muted)' }}>
                    Upload a labelled validation dataset ZIP on the Home / Upload page and run compression to generate a full class-by-class Confusion Matrix.
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* POPUP PANEL 2: ACCURACY EVALUATOR */}
      {activePanel === 'accuracy' && (
        <div
          onClick={() => setActivePanel(null)}
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(15, 46, 43, 0.45)',
            backdropFilter: 'blur(6px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 1100,
            padding: '20px'
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="glass-panel modal-panel-animate"
            style={{
              maxWidth: '780px',
              width: '100%',
              maxHeight: '82vh',
              display: 'flex',
              flexDirection: 'column',
              background: 'linear-gradient(155deg, #ffffff 0%, #f0fdfa 100%)',
              border: '1.5px solid rgba(15, 118, 110, 0.3)',
              overflow: 'hidden'
            }}
          >
            {/* Panel Header */}
            <div style={{
              padding: '18px 24px',
              borderBottom: '1px solid var(--border-color)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '12px',
              background: '#ecfdf5'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <ShieldCheck size={20} color="#0f766e" />
                <h3 style={{ fontSize: '1.15rem', fontWeight: '800', color: 'var(--accent-teal-dark)' }}>
                  Accuracy Evaluator
                </h3>
                {validation.test_samples_evaluated > 0 && (
                  <span className="badge badge-teal">{validation.test_samples_evaluated} Test Samples</span>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setActivePanel(null)}
                  style={{ padding: '6px 12px', fontSize: '0.82rem' }}
                >
                  <ArrowLeft size={14} /> Back
                </button>
                <button
                  type="button"
                  aria-label="Close Accuracy Evaluator"
                  onClick={() => setActivePanel(null)}
                  style={{
                    background: '#d1fae5',
                    border: '1px solid rgba(13, 148, 136, 0.25)',
                    borderRadius: '50%',
                    width: '32px',
                    height: '32px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: '#115e59',
                    cursor: 'pointer'
                  }}
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            {/* Panel Body */}
            <div style={{ padding: '20px 24px', overflowY: 'auto', flex: 1 }}>
              {accuracyVerified ? (
                <>
                  <div style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))',
                    gap: '12px',
                    marginBottom: '18px'
                  }}>
                    <div className="sub-card" style={{ padding: '12px 14px', background: '#ffffff' }}>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '600' }}>Original Accuracy</div>
                      <div style={{ fontSize: '1.22rem', fontWeight: '800', color: 'var(--text-main)' }}>{validation.original_accuracy}%</div>
                    </div>
                    <div className="sub-card" style={{ padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '600' }}>Compressed Accuracy</div>
                      <div style={{ fontSize: '1.22rem', fontWeight: '800', color: '#0f766e' }}>{validation.compressed_accuracy}%</div>
                    </div>
                    <div className="sub-card" style={{ padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '600' }}>Accuracy Retention</div>
                      <div style={{ fontSize: '1.22rem', fontWeight: '800', color: '#059669' }}>{validation.accuracy_retention}%</div>
                    </div>
                    <div className="sub-card" style={{ padding: '12px 14px', background: '#ffffff' }}>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-dim)', textTransform: 'uppercase', fontWeight: '600' }}>Accuracy Change</div>
                      <div style={{ fontSize: '1.22rem', fontWeight: '800', color: '#115e59' }}>
                        {validation.accuracy_difference > 0 ? `+${validation.accuracy_difference}` : validation.accuracy_difference} pp
                      </div>
                    </div>
                  </div>

                  {(validation.macro_f1 != null || validation.macro_precision != null) && (
                    <div style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                      gap: '12px',
                      marginBottom: '18px'
                    }}>
                      <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(13, 148, 136, 0.16)' }}>
                        <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Macro Precision</div>
                        <div style={{ fontSize: '1.12rem', fontWeight: '800', color: '#0f766e' }}>{validation.macro_precision}%</div>
                      </div>
                      <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(13, 148, 136, 0.16)' }}>
                        <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Macro Recall</div>
                        <div style={{ fontSize: '1.12rem', fontWeight: '800', color: '#059669' }}>{validation.macro_recall}%</div>
                      </div>
                      <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(13, 148, 136, 0.16)' }}>
                        <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Macro F1-Score</div>
                        <div style={{ fontSize: '1.12rem', fontWeight: '800', color: '#115e59' }}>{validation.macro_f1}%</div>
                      </div>
                      {validation.prediction_concordance_pct != null && (
                        <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(13, 148, 136, 0.16)' }}>
                          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Prediction Agreement</div>
                          <div style={{ fontSize: '1.12rem', fontWeight: '800', color: '#0f766e' }}>{validation.prediction_concordance_pct}%</div>
                        </div>
                      )}
                    </div>
                  )}

                  {degradedClasses.length > 0 && (
                    <div style={{
                      background: '#fef3c7',
                      border: '1px solid rgba(180, 83, 9, 0.28)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '12px 16px',
                      marginBottom: '18px'
                    }}>
                      <div style={{ fontWeight: '700', color: '#92400e', fontSize: '0.86rem', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <AlertTriangle size={15} /> Class Sensitivity Detected ({degradedClasses.length} classes)
                      </div>
                      <div style={{ fontSize: '0.8rem', color: '#78350f' }}>
                        {degradedClasses.map((d) => `${d.class_name} (${d.accuracy_drop_pp} pp)`).join(' • ')}
                      </div>
                    </div>
                  )}

                  {perClass.length > 0 && (
                    <div>
                      <div style={{ fontSize: '0.9rem', fontWeight: '700', color: 'var(--accent-teal-dark)', marginBottom: '10px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <Activity size={16} color="#0f766e" /> Per-Class Evaluation ({perClass.length} classes)
                      </div>
                      <div style={{ overflowX: 'auto', maxHeight: '300px', overflowY: 'auto', border: '1px solid rgba(13, 148, 136, 0.16)', borderRadius: 'var(--radius-sm)', background: '#ffffff' }}>
                        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.8rem' }}>
                          <thead>
                            <tr style={{ borderBottom: '1px solid rgba(13, 148, 136, 0.16)', color: 'var(--text-muted)', textAlign: 'left', background: '#ecfdf5' }}>
                              <th style={{ padding: '8px 10px' }}>Class</th>
                              <th style={{ padding: '8px 10px' }}>Samples</th>
                              <th style={{ padding: '8px 10px' }}>Orig Acc</th>
                              <th style={{ padding: '8px 10px' }}>Comp Acc</th>
                              <th style={{ padding: '8px 10px' }}>Precision</th>
                              <th style={{ padding: '8px 10px' }}>Recall</th>
                              <th style={{ padding: '8px 10px' }}>F1</th>
                            </tr>
                          </thead>
                          <tbody>
                            {perClass.map((row, idx) => (
                              <tr key={idx} style={{ borderBottom: '1px solid rgba(13, 148, 136, 0.08)' }}>
                                <td style={{ padding: '7px 10px', fontWeight: '600', color: 'var(--text-main)' }}>{row.class_name}</td>
                                <td style={{ padding: '7px 10px', fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{row.support}</td>
                                <td style={{ padding: '7px 10px', fontFamily: 'var(--font-mono)', color: 'var(--text-body)' }}>{row.original_accuracy}%</td>
                                <td style={{ padding: '7px 10px', fontFamily: 'var(--font-mono)', color: '#0f766e', fontWeight: '700' }}>{row.compressed_accuracy}%</td>
                                <td style={{ padding: '7px 10px', color: 'var(--text-body)' }}>{row.precision}%</td>
                                <td style={{ padding: '7px 10px', color: 'var(--text-body)' }}>{row.recall}%</td>
                                <td style={{ padding: '7px 10px', color: 'var(--text-body)' }}>{row.f1_score}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div style={{
                  background: '#ecfdf5',
                  border: '1px solid rgba(13, 148, 136, 0.2)',
                  borderRadius: 'var(--radius-md)',
                  padding: '22px',
                  color: 'var(--text-body)'
                }}>
                  <div style={{ fontWeight: '700', marginBottom: '8px', color: 'var(--accent-teal-dark)', fontSize: '1rem' }}>
                    Dataset Accuracy Not Measured (No Dataset Uploaded)
                  </div>
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-muted)', lineHeight: 1.55, marginBottom: '14px' }}>
                    {validation.accuracy_note || 'Upload a labelled dataset ZIP on the Upload page and run compression to measure original vs. compressed dataset accuracy, precision, recall, and F1 score.'}
                  </div>
                  <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
                    <span className="badge badge-teal">Output Cosine Similarity: {validation.cosine_similarity}</span>
                    {validation.prediction_concordance_pct != null && (
                      <span className="badge badge-mint">Probe Agreement: {validation.prediction_concordance_pct}%</span>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
