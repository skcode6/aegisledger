export interface GraphNode {
  id: string;
  type: string;
  hop: number;
  is_target: boolean;
  is_confirmed_fraud: boolean;
  is_high_risk_merchant: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
}

interface EntityGraphProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  fraudRingFlag: boolean;
}

function nodeColors(node: GraphNode): { fill: string; stroke: string; text: string; badge: string } {
  if (node.is_target) {
    return {
      fill: "#EEF2FF",
      stroke: "#4F46E5",
      text: "#312E81",
      badge: "TARGET",
    };
  }
  if (node.is_confirmed_fraud) {
    return {
      fill: "#FFF1F2",
      stroke: "#E11D48",
      text: "#881337",
      badge: "CONFIRMED FRAUD",
    };
  }
  if (node.is_high_risk_merchant) {
    return {
      fill: "#FFFBEB",
      stroke: "#D97706",
      text: "#78350F",
      badge: "HIGH-RISK MRC",
    };
  }
  if (node.hop === 1) {
    return {
      fill: "#F8FAFC",
      stroke: "#64748B",
      text: "#0F172A",
      badge: node.type.toUpperCase(),
    };
  }
  return {
    fill: "#F0FDF4",
    stroke: "#16A34A",
    text: "#14532D",
    badge: node.type.toUpperCase(),
  };
}

export function EntityGraph({ nodes, edges, fraudRingFlag }: EntityGraphProps) {
  if (nodes.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
        No shared identity links found for this entity.
      </div>
    );
  }

  // Group into 3 clean horizontal tiers: Target (hop 0) -> Shared Infra (hop 1) -> Linked Peers (hop 2)
  const hop0 = nodes.filter((n) => n.hop === 0);
  const hop1 = nodes.filter((n) => n.hop === 1);
  const hop2 = nodes.filter((n) => n.hop >= 2);

  const columns = [hop0, hop1, hop2];
  const colX = [105, 310, 520];
  const maxRows = Math.max(1, hop0.length, hop1.length, hop2.length);
  const rowGap = 62;
  const svgHeight = Math.max(210, maxRows * rowGap + 56);
  const svgWidth = 640;

  const positions = new Map<string, { x: number; y: number }>();
  columns.forEach((colNodes, colIdx) => {
    const totalHeight = (colNodes.length - 1) * rowGap;
    const startY = svgHeight / 2 - totalHeight / 2;
    colNodes.forEach((n, rowIdx) => {
      positions.set(n.id, { x: colX[colIdx], y: startY + rowIdx * rowGap });
    });
  });

  const nodeW = 152;
  const nodeH = 44;

  return (
    <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
      <div className="flex items-center justify-between border-b border-slate-100 bg-slate-50/80 px-4 py-2.5">
        <div className="text-xs font-semibold text-slate-800">
          2-Hop Identity Graph ({nodes.length} nodes · {edges.length} links)
        </div>
        <span
          className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${
            fraudRingFlag
              ? "bg-rose-50 text-rose-700 ring-rose-600/20"
              : "bg-emerald-50 text-emerald-700 ring-emerald-600/20"
          }`}
        >
          {fraudRingFlag ? "Fraud Ring Link Detected" : "Isolated Identity"}
        </span>
      </div>

      <div className="overflow-x-auto bg-[#FAFBFC] p-2">
        <svg
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="h-auto w-full min-w-[560px]"
          role="img"
          aria-label="2-hop entity identity graph"
        >
          {/* Column headers */}
          <text x={colX[0]} y={18} textAnchor="middle" fontSize="10" fontWeight="600" fill="#64748B">
            TARGET (HOP 0)
          </text>
          <text x={colX[1]} y={18} textAnchor="middle" fontSize="10" fontWeight="600" fill="#64748B">
            SHARED INFRA (HOP 1)
          </text>
          <text x={colX[2]} y={18} textAnchor="middle" fontSize="10" fontWeight="600" fill="#64748B">
            LINKED ENTITIES (HOP 2)
          </text>

          {/* Curved Edges */}
          {edges.map((edge, idx) => {
            const src = positions.get(edge.source);
            const tgt = positions.get(edge.target);
            if (!src || !tgt) return null;

            const left = src.x <= tgt.x ? src : tgt;
            const right = src.x <= tgt.x ? tgt : src;
            const x1 = left.x + nodeW / 2;
            const y1 = left.y;
            const x2 = right.x - nodeW / 2;
            const y2 = right.y;
            const midX = (x1 + x2) / 2;

            const tgtNode = nodes.find((n) => n.id === edge.source || n.id === edge.target);
            const isDanger =
              nodes.some((n) => (n.id === edge.source || n.id === edge.target) && n.is_confirmed_fraud);

            return (
              <path
                key={`${edge.source}-${edge.target}-${idx}`}
                d={`M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`}
                fill="none"
                stroke={isDanger ? "#F43F5E" : tgtNode ? "#CBD5E1" : "#CBD5E1"}
                strokeWidth={isDanger ? 2 : 1.5}
                strokeDasharray={isDanger ? undefined : "4 3"}
              />
            );
          })}

          {/* Nodes */}
          {nodes.map((node) => {
            const pos = positions.get(node.id);
            if (!pos) return null;
            const c = nodeColors(node);
            const shortId = node.id.length > 18 ? `${node.id.slice(0, 16)}…` : node.id;

            return (
              <g key={node.id} transform={`translate(${pos.x - nodeW / 2}, ${pos.y - nodeH / 2})`}>
                <rect
                  width={nodeW}
                  height={nodeH}
                  rx={10}
                  fill={c.fill}
                  stroke={c.stroke}
                  strokeWidth={node.is_target || node.is_confirmed_fraud ? 2 : 1.25}
                />
                <text
                  x={10}
                  y={16}
                  fontSize="9"
                  fontWeight="700"
                  fill={c.stroke}
                  style={{ letterSpacing: "0.04em" }}
                >
                  {c.badge}
                </text>
                <text
                  x={10}
                  y={33}
                  fontSize="11"
                  fontWeight="600"
                  fill={c.text}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {shortId}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}