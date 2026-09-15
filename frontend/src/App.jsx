import React, { useState } from 'react';
import { Upload, Cpu, RefreshCw } from 'lucide-react';
import InspectionCanvas from './components/InspectionCanvas';

const API_BASE = 'http://localhost:8000/api';

export default function App() {
  const [imageFile, setImageFile] = useState(null);
  const [previewSrc, setPreviewSrc] = useState(null);
  const [detections, setDetections] = useState([]);
  const [explanations, setExplanations] = useState({});
  const [selectedId, setSelectedId] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [statusLog, setStatusLog] = useState('Pronto');

  // 1. Upload de ficheiro
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImageFile(file);
      setPreviewSrc(URL.createObjectURL(file));
      setDetections([]);
      setExplanations({});
      setSelectedId(null);
      setStatusLog('Imagem carregada. Pronta para inspeção.');
    }
  };

  // 2. Execução da Pipeline (YOLO -> Streaming VLM)
  const runInspectionPipeline = async () => {
    if (!imageFile) return;
    setIsProcessing(true);
    setStatusLog('A executar deteção rápida (YOLO)...');
    setExplanations({});

    try {
      // Passo A: Deteção rápida
      const formData = new FormData();
      formData.append('file', imageFile);
      formData.append('confidence_threshold', 0.25);

      const detectRes = await fetch(`${API_BASE}/detect`, {
        method: 'POST',
        body: formData,
      });

      if (!detectRes.ok) throw new Error('Falha na deteção rápida do YOLO');

      const detectData = await detectRes.json();
      setDetections(detectData.detections);

      if (detectData.detections.length === 0) {
        setStatusLog('Nenhuma anomalia detetada na imagem.');
        setIsProcessing(false);
        return;
      }

      setStatusLog(`${detectData.detections.length} anomalias encontradas. A iniciar raciocínio com Qwen-VL...`);

      // Passo B: Streaming de explicações via SSE
      const batchPayload = {
        items: detectData.detections.map(d => ({
          defect_id: d.id,
          class_name: d.class_name,
          roi_base64: d.roi_base64,
          context: 'Componente sob controlo de qualidade visual industrial.'
        }))
      };

      const streamRes = await fetch(`${API_BASE}/explain-stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(batchPayload)
      });

      const reader = streamRes.body.getReader();
      const decoder = new TextDecoder('utf-8');

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const rawJson = line.replace('data: ', '').trim();
            try {
              const parsed = JSON.parse(rawJson);
              if (parsed.defect_id && parsed.severity) {
                setExplanations(prev => ({
                  ...prev,
                  [parsed.defect_id]: parsed
                }));
                setStatusLog(`Parecer técnico recebido para anomalia #${parsed.defect_id}`);
              }
            } catch (err) {
              // Fragmento incompleto ou mensagem de controlo
            }
          }
        }
      }

      setStatusLog('Inspeção visual e auditoria concluídas.');
    } catch (err) {
      console.error(err);
      setStatusLog(`Erro no pipeline: ${err.message}`);
    } finally {
      setIsProcessing(false);
    }
  };

  const getSeverityBadge = (sev) => {
    const map = {
      critical: 'badge badge-critical',
      high:     'badge badge-high',
      medium:   'badge badge-medium',
      low:      'badge badge-low',
    };
    return (
      <span className={map[sev] || 'badge'}>
        {sev || 'Pendente'}
      </span>
    );
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>

      {/* ── Header ─────────────────────────────────────────────────── */}
      <header style={{
        borderBottom: '1px solid var(--border-dim)',
        background: 'var(--bg-raised)',
        padding: '0 24px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        position: 'sticky',
        top: 0,
        zIndex: 50,
        height: '52px',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          {/* terminal dots */}
          <div style={{ display: 'flex', gap: '5px', alignItems: 'center', marginRight: '4px' }}>
            <div className="term-dot red" />
            <div className="term-dot amber" />
            <div className="term-dot green" />
          </div>
          <span style={{ color: 'var(--border-lit)', fontSize: '13px', marginRight: '4px' }}>~/</span>
          <h1 className="glow-text" style={{
            fontSize: '14px',
            fontWeight: 700,
            letterSpacing: '0.12em',
            color: 'var(--phosphor)',
            margin: 0,
          }}>
            VQA-QUALITY-CONTROL
          </h1>
          <span style={{ color: 'var(--border-lit)', fontSize: '11px', letterSpacing: '0.1em' }}>
            v2.0 · YOLOv8 + Qwen3-VL
          </span>
        </div>

        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '8px',
          fontSize: '11px',
          color: 'var(--phosphor-dim)',
          background: 'var(--bg-panel)',
          border: '1px solid var(--border-dim)',
          padding: '4px 12px',
          letterSpacing: '0.06em',
        }}>
          <span style={{ color: 'var(--border-lit)' }}>STATUS:</span>
          <span style={{ color: 'var(--phosphor)' }}>{statusLog}</span>
          <span style={{ color: 'var(--phosphor)', animation: 'blink 1.1s step-end infinite' }}>▋</span>
        </div>
      </header>

      {/* ── Main ───────────────────────────────────────────────────── */}
      <main style={{
        flex: 1,
        padding: '20px 24px',
        display: 'grid',
        gridTemplateColumns: '1fr 1fr 1fr',
        gap: '20px',
        maxWidth: '1400px',
        width: '100%',
        margin: '0 auto',
      }}>

        {/* ── Canvas column (spans 2) ─────────────────────────────── */}
        <div style={{ gridColumn: 'span 2', display: 'flex', flexDirection: 'column', gap: '12px' }}>

          {/* toolbar */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
              <label className="file-pick-label">
                <Upload size={14} />
                <span>load image</span>
                <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
              </label>
              <button
                className="btn-term primary"
                onClick={runInspectionPipeline}
                disabled={!imageFile || isProcessing}
              >
                {isProcessing
                  ? <RefreshCw size={14} className="spin" />
                  : <Cpu size={14} />}
                <span>{isProcessing ? 'scanning...' : 'run analysis'}</span>
              </button>
            </div>
            <span style={{ fontSize: '11px', color: 'var(--border-lit)', letterSpacing: '0.08em' }}>
              detections: <strong style={{ color: 'var(--phosphor)' }}>{detections.length}</strong>
            </span>
          </div>

          {/* canvas panel */}
          <div className="term-panel" style={{ flex: 1 }}>
            <div className="term-titlebar">
              <div className="term-dot" />
              <div className="term-dot amber" />
              <span style={{ marginLeft: '6px' }}>inspection-canvas.out</span>
              <span style={{ marginLeft: 'auto', opacity: 0.5 }}>
                {previewSrc ? (imageFile?.name || 'image') : 'no file loaded'}
              </span>
            </div>
            <InspectionCanvas
              imageSrc={previewSrc}
              detections={detections}
              explanations={explanations}
              selectedId={selectedId}
              onSelectBox={setSelectedId}
            />
          </div>
        </div>

        {/* ── Audit column ────────────────────────────────────────── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div className="term-panel" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
            <div className="term-titlebar">
              <div className="term-dot" />
              <div className="term-dot red" />
              <span style={{ marginLeft: '6px' }}>audit-report.log</span>
            </div>

            <div style={{ padding: '12px', flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '8px' }}>

              {detections.length === 0 ? (
                <div className="empty-state">
                  <div style={{ marginBottom: '8px', opacity: 0.4 }}>{'[ no detections ]'}</div>
                  <div style={{ fontSize: '10px' }}>load an image and run analysis</div>
                </div>
              ) : (
                detections.map(det => {
                  const exp = explanations[det.id];
                  const isSelected = selectedId === det.id;

                  return (
                    <div
                      key={det.id}
                      className={`det-card${isSelected ? ' selected' : ''}`}
                      onClick={() => setSelectedId(det.id)}
                    >
                      {/* header row */}
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span style={{ color: 'var(--border-lit)', fontSize: '11px', fontWeight: 700 }}>
                            #{String(det.id).padStart(2, '0')}
                          </span>
                          <span style={{ color: 'var(--phosphor)', fontSize: '12px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                            {det.class_name}
                          </span>
                        </div>
                        {exp ? getSeverityBadge(exp.severity) : (
                          <span style={{ fontSize: '10px', color: 'var(--border-lit)', display: 'flex', alignItems: 'center', gap: '4px' }}>
                            <RefreshCw size={10} className="spin" /> processing
                          </span>
                        )}
                      </div>

                      {exp ? (
                        <div style={{ fontSize: '11px', display: 'flex', flexDirection: 'column', gap: '6px', borderTop: '1px solid var(--border-dim)', paddingTop: '8px' }}>
                          <div>
                            <div style={{ color: 'var(--border-lit)', fontSize: '10px', letterSpacing: '0.1em', marginBottom: '2px' }}>MORPHOLOGY</div>
                            <p style={{ margin: 0, color: 'var(--phosphor-dim)', lineHeight: 1.5 }}>{exp.visual_characteristics}</p>
                          </div>
                          <div>
                            <div style={{ color: 'var(--border-lit)', fontSize: '10px', letterSpacing: '0.1em', marginBottom: '2px' }}>PROBABLE CAUSE</div>
                            <p style={{ margin: 0, color: 'var(--phosphor-dim)', lineHeight: 1.5 }}>{exp.probable_cause}</p>
                          </div>
                          <div style={{ background: 'var(--bg-void)', border: '1px solid var(--border-dim)', padding: '8px 10px' }}>
                            <div style={{ color: 'var(--phosphor)', fontSize: '10px', letterSpacing: '0.1em', marginBottom: '4px', fontWeight: 700 }}>{'> RECOMMENDED ACTION'}</div>
                            <p style={{ margin: 0, color: 'var(--phosphor-dim)', lineHeight: 1.5 }}>{exp.recommended_action}</p>
                          </div>
                        </div>
                      ) : (
                        <div style={{ fontSize: '11px', color: 'var(--border-lit)', paddingTop: '4px' }}>
                          conf: {(det.confidence * 100).toFixed(1)}% · awaiting VLM inference...
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </main>

      {/* ── Status bar ─────────────────────────────────────────────── */}
      <div className="status-bar">
        <div className={`indicator${isProcessing ? ' busy' : ''}`} />
        <span>
          {isProcessing ? 'PROC' : 'IDLE'} · {statusLog}
        </span>
        <span style={{ marginLeft: 'auto', opacity: 0.5 }}>
          {new Date().toISOString().replace('T', ' ').slice(0, 19)}
        </span>
      </div>
    </div>
  );
}