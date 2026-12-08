import React, { useEffect, useState } from 'react';
import { ArrowRight } from 'lucide-react';

function ZipFolder3D({
  width = 'min(72vw, 320px)',
  fileStage = 2, // 0: files above, 1: files drop inside, 2: zipped shut
  showFiles = false,
  zipped = true,
  gradSuffix = 'a',
  tiltDeg = -10,
}) {
  const zipperTranslateY = zipped ? 0 : 56;
  const fileLayers = [
    { x: 52, y: -38, rot: -11, fill: '#ffffff', stroke: '#cbd5e1', delay: '0ms', accent: '#64748b' },
    { x: 44, y: -25, rot: -6, fill: '#ffffff', stroke: '#cbd5e1', delay: '70ms', accent: '#475569' },
    { x: 37, y: -12, rot: -2, fill: '#ffffff', stroke: '#94a3b8', delay: '140ms', accent: '#0f766e' },
    { x: 31, y: 1, rot: 4, fill: '#ffffff', stroke: '#cbd5e1', delay: '210ms', accent: '#0d9488' },
    { x: 26, y: 14, rot: 9, fill: '#ffffff', stroke: '#94a3b8', delay: '280ms', accent: '#0f766e' },
  ];

  return (
    <div
      style={{
        transformStyle: 'preserve-3d',
        transform: `rotateY(${tiltDeg}deg) rotateX(6deg)`,
        filter: 'drop-shadow(0 22px 28px rgba(161, 98, 7, 0.24))',
      }}
    >
      <svg
        style={{ width, height: 'auto', display: 'block' }}
        viewBox="0 0 240 210"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <linearGradient id={`folderBack-${gradSuffix}`} x1="25" y1="50" x2="205" y2="185" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#ca8a04" />
            <stop offset="100%" stopColor="#eab308" />
          </linearGradient>
          <linearGradient id={`folderFront-${gradSuffix}`} x1="28" y1="88" x2="212" y2="192" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#fde047" />
            <stop offset="48%" stopColor="#facc15" />
            <stop offset="100%" stopColor="#eab308" />
          </linearGradient>
          <linearGradient id={`folderBevel-${gradSuffix}`} x1="0" y1="86" x2="0" y2="108" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#fef9c3" stopOpacity="0.92" />
            <stop offset="100%" stopColor="#fde047" stopOpacity="0" />
          </linearGradient>
          <linearGradient id={`zipPull-${gradSuffix}`} x1="110" y1="0" x2="130" y2="40" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#ffffff" />
            <stop offset="100%" stopColor="#e2e8f0" />
          </linearGradient>
        </defs>

        {/* Back Plate & Folder Tab */}
        <path
          d="M28 66C28 58.268 34.268 52 42 52H90C96.5 52 102.2 55.4 105.8 60.8L110.2 67H198C205.732 67 212 73.268 212 81V176C212 183.732 205.732 190 198 190H42C34.268 190 28 183.732 28 176V66Z"
          fill={`url(#folderBack-${gradSuffix})`}
        />

        {/* 3D Side Thickness Rim */}
        <path
          d="M212 81C217 83.5 220 88.5 220 94V179C220 186 214 191 206 190H198C205.732 190 212 183.732 212 176V81Z"
          fill="#a16207"
          opacity="0.72"
        />

        {/* 5 Visible 3D File Layers Dropping Into Folder */}
        {showFiles &&
          fileLayers.map((layer, idx) => {
            const tuckedInside = fileStage >= 1;
            const fullySealed = fileStage >= 2;
            const txY = tuckedInside ? 56 : layer.y;
            const rotDeg = tuckedInside ? 0 : layer.rot;
            const sc = tuckedInside ? 0.92 : 1;
            return (
              <g
                key={idx}
                style={{
                  transform: `translateY(${txY}px) rotate(${rotDeg}deg) scale(${sc})`,
                  transformOrigin: '120px 95px',
                  opacity: fullySealed ? 0 : 1,
                  transition: `transform 0.58s cubic-bezier(0.22, 1, 0.36, 1) ${layer.delay}, opacity 0.32s ease ${layer.delay}`
                }}
              >
                <rect
                  x={layer.x}
                  y="26"
                  width={240 - layer.x * 2}
                  height="72"
                  rx="10"
                  fill={layer.fill}
                  stroke={layer.stroke}
                  strokeWidth="1.6"
                />
                <rect x={layer.x + 14} y="40" width="56" height="5" rx="2.5" fill={layer.accent} opacity="0.58" />
                <rect x={layer.x + 14} y="50" width="88" height="4" rx="2" fill={layer.accent} opacity="0.28" />
                <circle cx={240 - layer.x - 18} cy="45" r="5.5" fill={layer.accent} opacity="0.88" />
              </g>
            );
          })}

        {/* Front Flap */}
        <rect x="24" y="88" width="192" height="102" rx="19" fill={`url(#folderFront-${gradSuffix})`} />
        <rect x="26" y="89" width="188" height="22" rx="16" fill={`url(#folderBevel-${gradSuffix})`} />

        {/* Zipper Seam Track */}
        <line x1="120" y1="88" x2="120" y2="186" stroke="#854d0e" strokeWidth="4" strokeDasharray="4 4" opacity="0.65" />

        {/* Animated Zipper Pull */}
        <g
          style={{
            transform: `translateY(${zipperTranslateY}px)`,
            transition: 'transform 0.62s cubic-bezier(0.34, 1.56, 0.64, 1)'
          }}
        >
          <rect x="111" y="84" width="18" height="15" rx="4" fill="#ffffff" stroke="#a16207" strokeWidth="1.6" />
          <rect x="114" y="98" width="12" height="20" rx="5" fill={`url(#zipPull-${gradSuffix})`} stroke="#a16207" strokeWidth="1.3" />
          <circle cx="120" cy="111" r="2.4" fill="#a16207" />
        </g>

        {/* Crisp Corner ZIP Badge */}
        <rect x="156" y="156" width="46" height="21" rx="7" fill="#ffffff" fillOpacity="0.96" />
        <text x="179" y="170.5" textAnchor="middle" fill="#a16207" fontSize="11" fontWeight="800" fontFamily="Plus Jakarta Sans, sans-serif">
          .ZIP
        </text>
      </svg>
    </div>
  );
}

export default function OpeningAnimation({ onFinish }) {
  // 0: 5 file layers hover above BIG 3D folder in center
  // 1: file layers cascade inside BIG folder
  // 2: BIG folder zips shut
  // 3: BIG folder shifts slightly left & starts fading; MEDIUM-SMALL folder appears next to it
  // 4: Previous folders shift slightly left & fade; SMALLEST compact folder appears next to them
  const [stage, setStage] = useState(0);
  const [fadingOut, setFadingOut] = useState(false);

  useEffect(() => {
    const t1 = setTimeout(() => setStage(1), 650);
    const t2 = setTimeout(() => setStage(2), 1450);
    const t3 = setTimeout(() => setStage(3), 2100);
    const t4 = setTimeout(() => setStage(4), 2850);
    const fadeTimer = setTimeout(() => setFadingOut(true), 3750);
    const doneTimer = setTimeout(() => {
      if (onFinish) onFinish();
    }, 4200);

    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
      clearTimeout(t4);
      clearTimeout(fadeTimer);
      clearTimeout(doneTimer);
    };
  }, [onFinish]);

  // Folder 1: center -> shifts slightly left on Stage 3 (fades to 0.42) -> further left on Stage 4 (fades to 0.16)
  const f1X =
    stage < 3
      ? '0px'
      : stage === 3
        ? 'calc(-1 * min(16vw, 155px))'
        : 'calc(-1 * min(26vw, 260px))';
  const f1Scale = stage < 3 ? 1.05 : 0.96;
  const f1Opacity = stage < 3 ? 1 : stage === 3 ? 0.38 : 0.14;

  // Folder 2: appears next to Folder 1 on Stage 3 (center-right) -> shifts slightly left & fades on Stage 4
  const f2Visible = stage >= 3;
  const f2X =
    stage < 3
      ? 'min(18vw, 175px)'
      : stage === 3
        ? 'min(15vw, 150px)'
        : 'calc(-1 * min(1vw, 10px))';
  const f2Scale = f2Visible ? 1 : 0.7;
  const f2Opacity = stage < 3 ? 0 : stage === 3 ? 1 : 0.36;

  // Folder 3: appears next to Folder 2 on Stage 4 (smallest crisp compact ZIP)
  const f3Visible = stage >= 4;
  const f3X = stage >= 4 ? 'min(23vw, 225px)' : 'min(30vw, 290px)';
  const f3Scale = f3Visible ? 1 : 0.7;
  const f3Opacity = f3Visible ? 1 : 0;

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 9999,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        background: 'radial-gradient(circle at 40% 42%, #ffffff 0%, #ecfdf5 55%, #d1fae5 100%)',
        opacity: fadingOut ? 0 : 1,
        transition: 'opacity 0.45s ease',
        pointerEvents: fadingOut ? 'none' : 'auto',
        padding: '24px',
        overflow: 'hidden'
      }}
    >
      <div
        style={{
          width: '100%',
          maxWidth: '960px',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          textAlign: 'center'
        }}
      >
        {/* Full-Width 3D Progression Stage */}
        <div
          style={{
            perspective: '1400px',
            width: '100%',
            height: 'clamp(280px, 44vh, 380px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            position: 'relative',
            marginBottom: '12px'
          }}
        >
          {/* 1st BIG 3D ZIP Folder (shifts left & fades as next folders spawn) */}
          <div
            style={{
              position: 'absolute',
              transform: `translateX(${f1X}) scale(${f1Scale})`,
              opacity: f1Opacity,
              transition: 'transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.65s ease',
              zIndex: 1
            }}
          >
            <div style={{ animation: 'zipFloatBob 2.4s ease-in-out infinite' }}>
              <ZipFolder3D
                width="min(70vw, 350px)"
                fileStage={stage}
                showFiles={true}
                zipped={stage >= 2}
                gradSuffix="big"
                tiltDeg={-12}
              />
            </div>
          </div>

          {/* Arrow 1: pointing from BIG folder toward 2nd smaller folder */}
          <div
            style={{
              position: 'absolute',
              transform: `translateX(${stage === 3 ? '0px' : 'calc(-1 * min(13vw, 130px))'})`,
              opacity: stage < 3 ? 0 : stage === 3 ? 0.92 : 0.45,
              transition: 'transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.55s ease',
              zIndex: 4,
              pointerEvents: 'none',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              width: '44px',
              height: '44px',
              borderRadius: '50%',
              background: 'rgba(255, 255, 255, 0.88)',
              border: '1.5px solid rgba(15, 118, 110, 0.28)',
              boxShadow: '0 6px 16px rgba(15, 118, 110, 0.16)',
              color: '#0f766e'
            }}
          >
            <ArrowRight size={22} strokeWidth={2.5} />
          </div>

          {/* 2nd SMALLER 3D ZIP Folder (appears to the right of Folder 1, then shifts left & fades) */}
          <div
            style={{
              position: 'absolute',
              transform: `translateX(${f2X}) scale(${f2Scale})`,
              opacity: f2Opacity,
              transition: 'transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.55s ease',
              zIndex: 2,
              pointerEvents: 'none'
            }}
          >
            <div style={{ animation: 'zipFloatBob 2.2s ease-in-out infinite' }}>
              <ZipFolder3D
                width="min(46vw, 225px)"
                showFiles={false}
                zipped={true}
                gradSuffix="med"
                tiltDeg={-7}
              />
            </div>
          </div>

          {/* Arrow 2: pointing from 2nd folder toward 3rd smallest folder */}
          <div
            style={{
              position: 'absolute',
              transform: 'translateX(min(12vw, 115px))',
              opacity: stage >= 4 ? 0.95 : 0,
              transition: 'opacity 0.55s ease, transform 0.65s cubic-bezier(0.22, 1, 0.36, 1)',
              zIndex: 4,
              pointerEvents: 'none',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              width: '38px',
              height: '38px',
              borderRadius: '50%',
              background: 'rgba(255, 255, 255, 0.92)',
              border: '1.5px solid rgba(15, 118, 110, 0.32)',
              boxShadow: '0 6px 16px rgba(15, 118, 110, 0.18)',
              color: '#0f766e'
            }}
          >
            <ArrowRight size={20} strokeWidth={2.6} />
          </div>

          {/* 3rd EVEN SMALLER Compact 3D ZIP Folder (appears next to Folder 2 on the right) */}
          <div
            style={{
              position: 'absolute',
              transform: `translateX(${f3X}) scale(${f3Scale})`,
              opacity: f3Opacity,
              transition: 'transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.55s ease',
              zIndex: 3,
              pointerEvents: 'none'
            }}
          >
            <div style={{ animation: 'zipFloatBob 2.0s ease-in-out infinite' }}>
              <ZipFolder3D
                width="min(32vw, 150px)"
                showFiles={false}
                zipped={true}
                gradSuffix="sml"
                tiltDeg={-4}
              />
            </div>
          </div>
        </div>

        <h1 style={{ fontSize: 'clamp(1.45rem, 3vw, 1.95rem)', fontWeight: '800', color: '#115e59', marginBottom: '6px' }}>
          Compressing Your ML Model...
        </h1>
        <p style={{ fontSize: 'clamp(0.95rem, 2vw, 1.1rem)', fontWeight: '600', color: '#45706a', marginBottom: '22px' }}>
          Making Your Model Smaller and More Efficient!
        </p>

        <div
          style={{
            height: '8px',
            width: '100%',
            maxWidth: '400px',
            background: 'rgba(13, 148, 136, 0.14)',
            borderRadius: '9999px',
            overflow: 'hidden'
          }}
        >
          <div
            style={{
              height: '100%',
              background: 'linear-gradient(90deg, #0f766e 0%, #10b981 100%)',
              borderRadius: '9999px',
              animation: 'progressFillThreeStage 3.65s ease-out forwards'
            }}
          />
        </div>
      </div>
    </div>
  );
}
