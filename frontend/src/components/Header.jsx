import React from 'react';
import { Cpu, Sparkles, ShieldCheck } from 'lucide-react';

export default function Header() {
  return (
    <header style={{ marginBottom: '32px', textAlign: 'center' }}>
      <div style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', marginBottom: '14px', flexWrap: 'wrap', justifyContent: 'center' }}>
        <span className="badge badge-teal">
          <Sparkles size={13} /> Intelligent Compression Studio
        </span>
        <span className="badge badge-mint">
          <Cpu size={13} /> ONNX & PyTorch Engine
        </span>
        <span className="badge badge-soft">
          <ShieldCheck size={13} /> Verified Output Packages
        </span>
      </div>

      <h1
        style={{
          fontSize: 'clamp(2rem, 4.5vw, 2.75rem)',
          fontWeight: '800',
          letterSpacing: '-0.03em',
          background: 'linear-gradient(135deg, #134e4a 0%, #0f766e 50%, #10b981 100%)',
          WebkitBackgroundClip: 'text',
          WebkitTextFillColor: 'transparent',
          marginBottom: '10px'
        }}
      >
        ML Model Compressor
      </h1>

      <p
        style={{
          color: 'var(--text-muted)',
          fontSize: '1.02rem',
          maxWidth: '640px',
          margin: '0 auto',
          lineHeight: 1.6
        }}
      >
        Shrink your pretrained machine learning models into lightweight, deployment-ready packages with clean evaluation.
      </p>
    </header>
  );
}
