import React, { useRef, useEffect } from 'react';

const SEVERITY_COLORS = {
    critical: '#ef4444', // Red-500
    high: '#f97316',     // Orange-500
    medium: '#eab308',   // Yellow-500
    low: '#22c55e',      // Green-500
    pending: '#3b82f6'   // Blue-500
};

export default function InspectionCanvas({
    imageSrc,
    detections,
    explanations,
    selectedId,
    onSelectBox
}) {
    const canvasRef = useRef(null);

    useEffect(() => {
        if (!imageSrc) return;

        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        const img = new Image();
        img.src = imageSrc;

        img.onload = () => {
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;

            // 1. Desenha a imagem base
            ctx.drawImage(img, 0, 0);

            // 2. Desenha cada bounding box
            detections.forEach((det) => {
                const [x1, y1, x2, y2] = det.box;
                const w = x2 - x1;
                const h = y2 - y1;

                const explanation = explanations[det.id];
                const severity = explanation ? explanation.severity : 'pending';
                const color = SEVERITY_COLORS[severity] || '#3b82f6';
                const isSelected = selectedId === det.id;

                ctx.strokeStyle = color;
                ctx.lineWidth = isSelected ? 5 : 3;
                ctx.strokeRect(x1, y1, w, h);

                // Fundo semitransparente na caixa selecionada
                if (isSelected) {
                    ctx.fillStyle = `${color}22`;
                    ctx.fillRect(x1, y1, w, h);
                }

                // Tag superior com ID e classe
                const label = `#${String(det.id).padStart(2,'0')} ${det.class_name} ${Math.round(det.confidence * 100)}%`;
                ctx.font = 'bold 14px "Plus Jakarta Sans", sans-serif';
                const textWidth = ctx.measureText(label).width;

                ctx.fillStyle = color;
                ctx.fillRect(x1, Math.max(0, y1 - 26), textWidth + 12, 26);

                ctx.fillStyle = '#ffffff';
                ctx.fillText(label, x1 + 6, Math.max(18, y1 - 7));
            });
        };
    }, [imageSrc, detections, explanations, selectedId]);

    // Gestor de cliques nas coordenadas relativas do canvas
    const handleCanvasClick = (e) => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;

        const clickX = (e.clientX - rect.left) * scaleX;
        const clickY = (e.clientY - rect.top) * scaleY;

        // Encontra se clicou dentro de alguma caixa
        const match = detections.find(d => {
            const [x1, y1, x2, y2] = d.box;
            return clickX >= x1 && clickX <= x2 && clickY >= y1 && clickY <= y2;
        });

        if (match) {
            onSelectBox(match.id);
        }
    };

    return (
        <div className="canvas-container" style={{ minHeight: '400px' }}>
            {imageSrc ? (
                <canvas
                    ref={canvasRef}
                    onClick={handleCanvasClick}
                    style={{ maxHeight: '70vh', width: 'auto', height: 'auto', cursor: 'crosshair', display: 'block' }}
                />
            ) : (
                <div className="no-image">
                    <div className="ascii-art">{`
  +------------------+
  |  [ NO INPUT ]    |
  |                  |
  |   load image     |
  |   to begin       |
  |   inspection     |
  +------------------+`}
                    </div>
                    <div style={{ fontSize: '10px', letterSpacing: '0.15em', opacity: 0.5 }}>
                        awaiting image feed...
                    </div>
                </div>
            )}
        </div>
    );
}