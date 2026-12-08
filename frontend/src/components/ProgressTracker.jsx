import React from 'react';
import { Loader2, CheckCircle, AlertCircle } from 'lucide-react';

export default function ProgressTracker({ progress, error }) {
  if (!progress && !error) return null;

  const percentage = progress?.percentage || 0;
  const stage = progress?.stage || 'Preparing';
  const message = progress?.message || 'Processing model compression pipeline...';
  const isComplete = progress?.is_complete || false;
  const isError = progress?.is_error || !!error;
  const errorMsg = error || progress?.error;

  return (
    <div className="glass-panel" style={{ padding: '26px', marginBottom: '26px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px', gap: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          {isError ? (
            <div style={{
              width: '38px',
              height: '38px',
              borderRadius: '50%',
              backgroundColor: '#fef2f2',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#dc2626',
              flexShrink: 0
            }}>
              <AlertCircle size={20} />
            </div>
          ) : isComplete ? (
            <div style={{
              width: '38px',
              height: '38px',
              borderRadius: '50%',
              background: 'linear-gradient(135deg, #0f766e, #10b981)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#ffffff',
              flexShrink: 0
            }}>
              <CheckCircle size={20} />
            </div>
          ) : (
            <div style={{
              width: '38px',
              height: '38px',
              borderRadius: '50%',
              background: '#d1fae5',
              border: '1px solid rgba(13, 148, 136, 0.28)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#0f766e',
              flexShrink: 0
            }}>
              <Loader2 size={20} className="animate-spin" />
            </div>
          )}

          <div>
            <h3 style={{ fontSize: '1.12rem', fontWeight: '700', color: 'var(--text-main)' }}>
              {isError ? 'Compression Error' : isComplete ? 'Compression Completed' : stage}
            </h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              {isError ? errorMsg : message}
            </p>
          </div>
        </div>

        <div style={{ textAlign: 'right' }}>
          <span style={{
            fontSize: '1.38rem',
            fontWeight: '800',
            fontFamily: 'var(--font-mono)',
            color: isError ? '#dc2626' : '#0f766e'
          }}>
            {percentage}%
          </span>
        </div>
      </div>

      {/* Progress Bar */}
      <div style={{
        height: '8px',
        backgroundColor: 'rgba(13, 148, 136, 0.14)',
        borderRadius: '999px',
        overflow: 'hidden',
        marginBottom: '16px'
      }}>
        <div style={{
          height: '100%',
          width: `${percentage}%`,
          background: isError
            ? '#dc2626'
            : 'linear-gradient(90deg, #0f766e 0%, #10b981 100%)',
          transition: 'width 0.4s ease',
          borderRadius: '999px'
        }} />
      </div>

      {/* Stage Flow Pills */}
      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', fontSize: '0.75rem' }}>
        <span className={percentage >= 15 ? 'badge badge-teal' : 'badge badge-soft'}>
          1. Compatibility
        </span>
        <span className={percentage >= 40 ? 'badge badge-teal' : percentage >= 20 ? 'badge badge-mint' : 'badge badge-soft'}>
          2. Quantization / Pruning
        </span>
        <span className={percentage >= 65 ? 'badge badge-teal' : percentage >= 45 ? 'badge badge-mint' : 'badge badge-soft'}>
          3. Graph Optimization
        </span>
        <span className={percentage >= 80 ? 'badge badge-teal' : percentage >= 70 ? 'badge badge-mint' : 'badge badge-soft'}>
          4. Validation
        </span>
        <span className={percentage >= 100 ? 'badge badge-teal' : 'badge badge-soft'}>
          5. Package Ready
        </span>
      </div>
    </div>
  );
}
