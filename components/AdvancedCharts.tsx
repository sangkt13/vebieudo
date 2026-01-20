
import React, { useState, useEffect, useMemo, useRef } from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, BarChart, Bar, Cell } from 'recharts';
import { Network, Activity, Filter, Download, GitBranch, BoxSelect, Maximize2, Layers } from 'lucide-react';
import { DataRow, VariableConfig } from '../types';
import { calculateCorrelationMatrix, kMeansClustering, hierarchicalClustering, DendrogramNode, calculatePCA, PCAResult } from '../utils/statsTest';

interface AdvancedChartsProps {
  data: DataRow[];
  variables: string[];
  variableConfigs: Record<string, VariableConfig>;
}

const COLORS = ['#2563eb', '#dc2626', '#16a34a', '#d97706', '#9333ea', '#0891b2', '#be185d'];

// Helper to layout dendrogram (assign x, y coords)
interface RenderNode extends DendrogramNode {
    x: number;
    y: number;
}
const layoutDendrogram = (root: DendrogramNode, width: number, height: number): { root: RenderNode, maxY: number } => {
    // 1. Identify Leaves & Assign X
    const leaves: any[] = [];
    const traverseLeaves = (n: any) => {
        if (!n.children || n.children.length === 0) leaves.push(n);
        else n.children.forEach(traverseLeaves);
    };
    traverseLeaves(root);

    const leafSpacing = width / leaves.length;
    leaves.forEach((l, i) => {
        l.x = i * leafSpacing + leafSpacing / 2;
        l.y = 0; // leaves at bottom
    });

    // 2. Assign X to Parents (average of children) & Y (height)
    const assignCoords = (n: any): any => {
        if (!n.children || n.children.length === 0) return n;
        
        n.children.forEach(assignCoords);
        
        const childXs = n.children.map((c: any) => c.x);
        const minX = Math.min(...childXs);
        const maxX = Math.max(...childXs);
        n.x = (minX + maxX) / 2;
        n.y = n.height;
        return n;
    };
    assignCoords(root);

    // 3. Find Max Y for scaling
    const getMaxY = (n: any): number => {
        if(!n.children || n.children.length === 0) return n.y;
        return Math.max(n.y, ...n.children.map(getMaxY));
    };
    const maxY = getMaxY(root);

    return { root: root as RenderNode, maxY };
};

const AdvancedCharts: React.FC<AdvancedChartsProps> = ({ data, variables, variableConfigs }) => {
  const [activeTab, setActiveTab] = useState<'cluster' | 'network' | 'pca'>('cluster');
  
  // --- Cluster State ---
  const [clusterMode, setClusterMode] = useState<'kmeans' | 'dendrogram'>('kmeans');
  const [xVar, setXVar] = useState<string>('');
  const [yVar, setYVar] = useState<string>('');
  const [kGroups, setKGroups] = useState<number>(3);
  const [clusterData, setClusterData] = useState<any[]>([]);

  // --- Dendrogram State ---
  const [dendroVars, setDendroVars] = useState<string[]>([]);
  const [dendroRoot, setDendroRoot] = useState<RenderNode | null>(null);
  const [dendroMaxY, setDendroMaxY] = useState<number>(1);

  // --- Network State ---
  const [netVars, setNetVars] = useState<string[]>([]);
  const [minCorr, setMinCorr] = useState<number>(0.3);

  // --- PCA State ---
  const [pcaVars, setPcaVars] = useState<string[]>([]);
  const [pcaGroupVar, setPcaGroupVar] = useState<string>('');
  const [pcaResult, setPcaResult] = useState<PCAResult | null>(null);
  const [pca3dAngle, setPca3dAngle] = useState(45);

  // Initialize defaults
  useEffect(() => {
    if (variables.length >= 2) {
       if (!xVar) setXVar(variables[2] || variables[0]);
       if (!yVar) setYVar(variables[3] || variables[1]);
       if (netVars.length === 0) setNetVars(variables.slice(0, 8));
       if (dendroVars.length === 0) setDendroVars(variables.slice(2, 6).length > 0 ? variables.slice(2, 6) : variables.slice(0, 4));
       if (pcaVars.length === 0) setPcaVars(variables.slice(2, 8)); // Default quantitative vars
    }
  }, [variables]);

  // Run K-Means
  useEffect(() => {
    if (activeTab === 'cluster' && clusterMode === 'kmeans' && xVar && yVar && data.length > 0) {
        const result = kMeansClustering(data, [xVar, yVar], kGroups, variableConfigs);
        setClusterData(result);
    }
  }, [data, xVar, yVar, kGroups, variableConfigs, activeTab, clusterMode]);

  // Run Hierarchical
  useEffect(() => {
      if(activeTab === 'cluster' && clusterMode === 'dendrogram' && dendroVars.length > 0 && data.length > 0) {
          const root = hierarchicalClustering(data, dendroVars, variableConfigs);
          if (root) {
              // Layout calculation (Fit to 600 width approx)
              const { root: layoutRoot, maxY } = layoutDendrogram(root, 600, 400);
              setDendroRoot(layoutRoot);
              setDendroMaxY(maxY > 0 ? maxY : 1);
          }
      }
  }, [data, dendroVars, variableConfigs, activeTab, clusterMode]);

  // Run PCA
  useEffect(() => {
      if(activeTab === 'pca' && pcaVars.length >= 2 && data.length > 0) {
          const res = calculatePCA(data, pcaVars, variableConfigs);
          setPcaResult(res);
      }
  }, [data, pcaVars, variableConfigs, activeTab]);

  // Run Correlation Network Calculation
  const networkData = useMemo(() => {
      if (netVars.length < 2) return { nodes: [], links: [] };
      
      const links = calculateCorrelationMatrix(data, netVars, variableConfigs)
          .filter(l => Math.abs(l.value) >= minCorr);
      
      const nodes = netVars.map((v, i) => {
          // Circular Layout Calculation
          const angle = (i / netVars.length) * 2 * Math.PI;
          const r = 180; // Radius
          return {
              id: v,
              x: 250 + r * Math.cos(angle),
              y: 250 + r * Math.sin(angle)
          };
      });

      return { nodes, links };
  }, [data, netVars, minCorr, variableConfigs]);

  const handleDownloadSvg = (id: string, filename: string) => {
      const svg = document.getElementById(id);
      if (svg) {
          const svgData = new XMLSerializer().serializeToString(svg);
          const blob = new Blob([svgData], { type: "image/svg+xml;charset=utf-8" });
          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.href = url;
          link.download = `${filename}.svg`;
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);
      }
  };

  // Recursive Render for Dendrogram
  const renderDendrogramLinks = (node: RenderNode, height: number, padding: number): React.ReactElement[] => {
      if (!node.children || node.children.length === 0) return [];
      
      const elements: React.ReactElement[] = [];
      const getY = (h: number) => (height - padding) - (h / dendroMaxY) * (height - 2 * padding);
      
      const parentX = node.x + padding; 
      const parentY = getY(node.height);

      node.children.forEach((child: any) => {
          const childX = child.x + padding;
          const childY = getY(child.height);
          
          elements.push(
              <path 
                  key={`${node.id}-${child.id}`}
                  d={`M ${childX} ${childY} L ${childX} ${parentY} L ${parentX} ${parentY}`}
                  stroke="#4b5563"
                  strokeWidth="1.5"
                  fill="none"
              />
          );
          elements.push(...renderDendrogramLinks(child, height, padding));
      });
      return elements;
  };

  const renderDendrogramLabels = (node: RenderNode, height: number, padding: number): React.ReactElement[] => {
      const elements: React.ReactElement[] = [];
      
      if (!node.children || node.children.length === 0) {
           elements.push(
               <text 
                  key={`label-${node.id}`}
                  x={node.x + padding}
                  y={height - padding + 15}
                  transform={`rotate(45, ${node.x + padding}, ${height - padding + 15})`}
                  fontSize="10"
                  fontFamily="Times New Roman"
                  fill="#1f2937"
                  textAnchor="start"
               >
                   {node.id}
               </text>
           );
      } else {
           node.children.forEach((c: any) => elements.push(...renderDendrogramLabels(c, height, padding)));
      }
      return elements;
  };

  // --- PCA 3D Projection Helper ---
  const project3D = (x: number, y: number, z: number, angle: number): { x: number, y: number } => {
      const rad = angle * Math.PI / 180;
      // Rotate around Y axis
      const xRot = x * Math.cos(rad) - z * Math.sin(rad);
      const zRot = x * Math.sin(rad) + z * Math.cos(rad);
      
      // Simple perspective
      const scale = 300 / (400 - zRot * 50); 
      return {
          x: 250 + xRot * 50 * scale,
          y: 250 - y * 50 * scale
      };
  };

  return (
    <div className="space-y-6">
      <div className="flex gap-4 border-b border-gray-200 pb-2 overflow-x-auto">
        <button 
            onClick={() => setActiveTab('cluster')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-bold transition-colors whitespace-nowrap ${activeTab === 'cluster' ? 'bg-blue-100 text-blue-700' : 'text-gray-500 hover:bg-gray-50'}`}
        >
            <Activity className="w-4 h-4" /> Phân tích Cụm
        </button>
        <button 
            onClick={() => setActiveTab('pca')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-bold transition-colors whitespace-nowrap ${activeTab === 'pca' ? 'bg-orange-100 text-orange-700' : 'text-gray-500 hover:bg-gray-50'}`}
        >
            <BoxSelect className="w-4 h-4" /> PCA (Thành phần chính)
        </button>
        <button 
            onClick={() => setActiveTab('network')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-bold transition-colors whitespace-nowrap ${activeTab === 'network' ? 'bg-indigo-100 text-indigo-700' : 'text-gray-500 hover:bg-gray-50'}`}
        >
            <Network className="w-4 h-4" /> Mạng lưới Liên kết
        </button>
      </div>

      {activeTab === 'cluster' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
              <div className="lg:col-span-1 space-y-4 bg-white p-4 rounded-xl border border-gray-200 h-fit">
                  <h4 className="font-bold text-gray-800 text-sm flex items-center gap-2"><Filter className="w-4 h-4"/> Phương pháp</h4>
                  <div className="flex bg-gray-100 p-1 rounded-lg mb-4">
                      <button onClick={() => setClusterMode('kmeans')} className={`flex-1 text-xs py-1.5 rounded-md font-medium transition-all ${clusterMode === 'kmeans' ? 'bg-white shadow text-blue-600' : 'text-gray-500'}`}>K-Means</button>
                      <button onClick={() => setClusterMode('dendrogram')} className={`flex-1 text-xs py-1.5 rounded-md font-medium transition-all ${clusterMode === 'dendrogram' ? 'bg-white shadow text-blue-600' : 'text-gray-500'}`}>Dendrogram</button>
                  </div>
                  
                  {clusterMode === 'kmeans' ? (
                      <>
                        <div>
                            <label className="text-xs font-semibold text-gray-500 block mb-1">Trục X</label>
                            <select value={xVar} onChange={(e) => setXVar(e.target.value)} className="w-full p-2 text-sm border rounded">{variables.map(v => <option key={v} value={v}>{v}</option>)}</select>
                        </div>
                        <div>
                            <label className="text-xs font-semibold text-gray-500 block mb-1">Trục Y</label>
                            <select value={yVar} onChange={(e) => setYVar(e.target.value)} className="w-full p-2 text-sm border rounded">{variables.map(v => <option key={v} value={v}>{v}</option>)}</select>
                        </div>
                        <div>
                            <label className="text-xs font-semibold text-gray-500 block mb-1">Số cụm (K): {kGroups}</label>
                            <input type="range" min="2" max="6" value={kGroups} onChange={(e) => setKGroups(parseInt(e.target.value))} className="w-full" />
                        </div>
                      </>
                  ) : (
                      <>
                        <div>
                           <label className="text-xs font-semibold text-gray-500 block mb-2">Chọn biến phân tích:</label>
                           <div className="max-h-60 overflow-y-auto custom-scrollbar border rounded p-2 bg-gray-50 space-y-1">
                               {variables.map(v => (
                                   <label key={v} className="flex items-center gap-2 text-sm hover:bg-gray-100 p-1 rounded cursor-pointer">
                                       <input type="checkbox" checked={dendroVars.includes(v)} onChange={() => setDendroVars(prev => prev.includes(v) ? prev.filter(i => i !== v) : [...prev, v])} className="rounded text-blue-600 focus:ring-blue-500"/>
                                       <span className="truncate">{v}</span>
                                   </label>
                               ))}
                           </div>
                       </div>
                       <button onClick={() => handleDownloadSvg('dendrogram-svg', 'dendrogram')} className="w-full flex items-center justify-center gap-2 bg-indigo-50 text-indigo-700 py-2 rounded-lg text-sm font-bold hover:bg-indigo-100 transition-colors mt-2"><Download className="w-4 h-4"/> Tải SVG</button>
                      </>
                  )}
              </div>

              <div className="lg:col-span-3 bg-white p-6 rounded-xl border border-gray-200 shadow-sm min-h-[500px] flex flex-col items-center justify-center relative">
                  {clusterMode === 'kmeans' ? (
                      <>
                        <h3 className="absolute top-4 left-6 font-bold text-gray-800 font-apa">Biểu đồ Phân tán (Scatter Plot)</h3>
                        <ResponsiveContainer width="100%" height={400}>
                            <ScatterChart margin={{ top: 40, right: 20, bottom: 20, left: 20 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                                <XAxis type="number" dataKey={xVar} name={xVar} label={{ value: xVar, position: 'bottom', offset: 0 }} />
                                <YAxis type="number" dataKey={yVar} name={yVar} label={{ value: yVar, angle: -90, position: 'left' }} />
                                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                                <Legend />
                                {Array.from({length: kGroups}).map((_, idx) => (
                                    <Scatter key={idx} name={`Cluster ${idx + 1}`} data={clusterData.filter(d => d.cluster === idx)} fill={COLORS[idx % COLORS.length]} />
                                ))}
                            </ScatterChart>
                        </ResponsiveContainer>
                      </>
                  ) : (
                      <>
                         <h3 className="absolute top-4 left-6 font-bold text-gray-800 font-apa text-lg flex items-center gap-2"><GitBranch className="w-5 h-5"/> Dendrogram</h3>
                         {dendroRoot ? (
                             <div className="overflow-auto w-full flex justify-center pt-8">
                                 <svg id="dendrogram-svg" width="650" height="450" viewBox="0 0 650 450">
                                     {renderDendrogramLinks(dendroRoot, 400, 25)}
                                     {renderDendrogramLabels(dendroRoot, 400, 25)}
                                     <line x1="25" y1="25" x2="25" y2="400" stroke="#000" strokeWidth="1" />
                                 </svg>
                             </div>
                         ) : (<div className="text-gray-400">Không đủ dữ liệu hoặc chưa chọn biến.</div>)}
                      </>
                  )}
              </div>
          </div>
      )}

      {activeTab === 'pca' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
              <div className="lg:col-span-1 space-y-4 bg-white p-4 rounded-xl border border-gray-200 h-fit">
                   <h4 className="font-bold text-gray-800 text-sm flex items-center gap-2"><BoxSelect className="w-4 h-4"/> Cấu hình PCA</h4>
                   <div>
                       <label className="text-xs font-semibold text-gray-500 block mb-2">Chọn biến (Định lượng):</label>
                       <div className="max-h-60 overflow-y-auto custom-scrollbar border rounded p-2 bg-gray-50 space-y-1">
                           {variables.map(v => (
                               <label key={v} className="flex items-center gap-2 text-sm hover:bg-gray-100 p-1 rounded cursor-pointer">
                                   <input type="checkbox" checked={pcaVars.includes(v)} onChange={() => setPcaVars(prev => prev.includes(v) ? prev.filter(i => i !== v) : [...prev, v])} className="rounded text-orange-600 focus:ring-orange-500"/>
                                   <span className="truncate">{v}</span>
                               </label>
                           ))}
                       </div>
                   </div>
                   <div>
                        <label className="text-xs font-semibold text-gray-500 block mb-1">Phân nhóm theo (Tùy chọn):</label>
                        <select value={pcaGroupVar} onChange={(e) => setPcaGroupVar(e.target.value)} className="w-full p-2 text-sm border rounded">
                            <option value="">-- Không --</option>
                            {variables.map(v => <option key={v} value={v}>{v}</option>)}
                        </select>
                   </div>
                   <div className="text-xs text-gray-500 bg-orange-50 p-2 rounded border border-orange-100 italic">
                       PCA chuẩn hóa dữ liệu (Z-score) trước khi phân tích. Biplot kết hợp biểu đồ cá thể và biến số.
                   </div>
              </div>

              <div className="lg:col-span-3 space-y-6">
                  {pcaResult ? (
                    <>
                      {/* Row 1: Scree Plot & Variables Circle */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                          <div className="bg-white p-4 rounded-xl border border-gray-200 shadow-sm h-[350px] flex flex-col">
                              <h3 className="font-bold text-gray-800 font-apa text-sm mb-2">Scree Plot (% Variance Explained)</h3>
                              <ResponsiveContainer width="100%" height="100%">
                                  <BarChart data={pcaResult.explainedVariance.map((v, i) => ({ name: `PC${i+1}`, val: v * 100 }))}>
                                      <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                      <XAxis dataKey="name" tick={{fontSize: 10}} />
                                      <YAxis tickFormatter={(v) => `${v}%`} tick={{fontSize: 10}} />
                                      <Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} />
                                      <Bar dataKey="val" fill="#3b82f6">
                                          {pcaResult.explainedVariance.map((_, index) => (
                                            <Cell key={`cell-${index}`} fill={index < 2 ? '#2563eb' : '#93c5fd'} />
                                          ))}
                                      </Bar>
                                  </BarChart>
                              </ResponsiveContainer>
                          </div>
                          
                          <div className="bg-white p-4 rounded-xl border border-gray-200 shadow-sm h-[350px] flex flex-col items-center relative">
                              <h3 className="absolute top-4 left-4 font-bold text-gray-800 font-apa text-sm">Variables - PCA (Correlation Circle)</h3>
                              <svg width="300" height="300" viewBox="0 0 300 300" className="mt-6">
                                  {/* Circle */}
                                  <circle cx="150" cy="150" r="100" fill="none" stroke="#e5e7eb" strokeWidth="2" />
                                  <line x1="150" y1="0" x2="150" y2="300" stroke="#e5e7eb" strokeDasharray="4 4" />
                                  <line x1="0" y1="150" x2="300" y2="150" stroke="#e5e7eb" strokeDasharray="4 4" />
                                  
                                  {/* Vectors */}
                                  {pcaResult.variables.map((v, i) => {
                                      // Loadings for PC1 and PC2
                                      const l1 = pcaResult.loadings[i][0];
                                      const l2 = pcaResult.loadings[i][1];
                                      const x = 150 + l1 * 100;
                                      const y = 150 - l2 * 100; // SVG Y is down
                                      
                                      return (
                                          <g key={v}>
                                              <line x1="150" y1="150" x2={x} y2={y} stroke="#dc2626" strokeWidth="2" markerEnd="url(#arrowhead)" />
                                              <text x={x} y={y} dx={l1 > 0 ? 5 : -5} dy={l2 > 0 ? -5 : 10} textAnchor={l1 > 0 ? "start" : "end"} fontSize="10" fontWeight="bold" fill="#dc2626">{v}</text>
                                          </g>
                                      );
                                  })}
                                  <defs>
                                      <marker id="arrowhead" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
                                          <polygon points="0 0, 10 3.5, 0 7" fill="#dc2626" />
                                      </marker>
                                  </defs>
                              </svg>
                              <div className="absolute bottom-2 text-xs text-gray-400">PC1 ({ (pcaResult.explainedVariance[0]*100).toFixed(1) }%) - PC2 ({ (pcaResult.explainedVariance[1]*100).toFixed(1) }%)</div>
                          </div>
                      </div>

                      {/* Row 2: Biplot & 3D */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                           {/* Biplot */}
                          <div className="bg-white p-4 rounded-xl border border-gray-200 shadow-sm h-[400px] flex flex-col relative">
                              <h3 className="font-bold text-gray-800 font-apa text-sm mb-2">PCA Biplot (Individuals + Variables)</h3>
                              <ResponsiveContainer width="100%" height="100%">
                                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                                      <CartesianGrid strokeDasharray="3 3" />
                                      <XAxis type="number" dataKey="pc1" name="PC1" />
                                      <YAxis type="number" dataKey="pc2" name="PC2" />
                                      <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                                      <Legend />
                                      
                                      {/* Individuals */}
                                      {pcaGroupVar ? (
                                          // Grouped
                                          Array.from(new Set(data.map(d => String(d[pcaGroupVar])))).map((g, i) => {
                                              const grpData = pcaResult.scores.map((s, idx) => ({ pc1: s[0], pc2: s[1], group: String(data[idx][pcaGroupVar]) })).filter(d => d.group === g);
                                              return <Scatter key={g} name={g} data={grpData} fill={COLORS[i % COLORS.length]} />
                                          })
                                      ) : (
                                          <Scatter name="Individuals" data={pcaResult.scores.map(s => ({ pc1: s[0], pc2: s[1] }))} fill="#8884d8" />
                                      )}
                                  </ScatterChart>
                              </ResponsiveContainer>
                          </div>

                          {/* 3D Scatter - UPDATED: White Background */}
                          <div className="bg-white p-4 rounded-xl border border-gray-200 shadow-sm h-[400px] flex flex-col items-center justify-center relative overflow-hidden">
                              <h3 className="absolute top-4 left-4 font-bold text-gray-800 font-apa text-sm flex items-center gap-2"><Maximize2 className="w-4 h-4"/> 3D Scatter Plot (PC1-PC2-PC3)</h3>
                              <div className="absolute top-4 right-4 z-10 flex items-center gap-2">
                                  <span className="text-[10px] text-gray-500">Rotate</span>
                                  <input type="range" min="0" max="360" value={pca3dAngle} onChange={(e) => setPca3dAngle(parseInt(e.target.value))} className="w-24" />
                              </div>
                              
                              <svg width="100%" height="100%" viewBox="0 0 500 500">
                                  {/* 3D Axis Lines */}
                                  {(() => {
                                      // Origin
                                      const o = project3D(0, 0, 0, pca3dAngle);
                                      // Axis Endpoints (length 3 units)
                                      const x = project3D(3, 0, 0, pca3dAngle);
                                      const y = project3D(0, 3, 0, pca3dAngle);
                                      const z = project3D(0, 0, 3, pca3dAngle);
                                      const nx = project3D(-3, 0, 0, pca3dAngle);
                                      const ny = project3D(0, -3, 0, pca3dAngle);
                                      const nz = project3D(0, 0, -3, pca3dAngle);
                                      
                                      return (
                                          <g stroke="#e5e7eb" strokeWidth="1">
                                              {/* Axes */}
                                              <line x1={nx.x} y1={nx.y} x2={x.x} y2={x.y} />
                                              <line x1={ny.x} y1={ny.y} x2={y.x} y2={y.y} />
                                              <line x1={nz.x} y1={nz.y} x2={z.x} y2={z.y} />
                                              {/* Labels */}
                                              <text x={x.x} y={x.y} fontSize="10" fill="#9ca3af">PC1</text>
                                              <text x={y.x} y={y.y} fontSize="10" fill="#9ca3af">PC2</text>
                                              <text x={z.x} y={z.y} fontSize="10" fill="#9ca3af">PC3</text>
                                          </g>
                                      );
                                  })()}
                                  
                                  {/* Data Points */}
                                  {pcaResult.scores.map((score, i) => {
                                      // Normalize scores roughly for visualization in -2..2 box
                                      // score is raw projected score. 
                                      // We scale it down a bit to fit in 500x500 box where 1 unit = 50px
                                      const sx = score[0] * 0.4; 
                                      const sy = score[1] * 0.4;
                                      const sz = (score[2] || 0) * 0.4; 
                                      
                                      const proj = project3D(sx, sy, sz, pca3dAngle);
                                      const color = pcaGroupVar 
                                          ? COLORS[Array.from(new Set(data.map(d => String(d[pcaGroupVar])))).indexOf(String(data[i][pcaGroupVar])) % COLORS.length] 
                                          : '#3b82f6'; // blue-500
                                      
                                      return (
                                          <circle key={i} cx={proj.x} cy={proj.y} r="4" fill={color} opacity={0.7} stroke="white" strokeWidth="0.5" />
                                      );
                                  })}
                              </svg>
                              <div className="absolute bottom-4 text-xs text-gray-400 italic">Drag slider to rotate</div>
                          </div>
                      </div>
                    </>
                  ) : (
                      <div className="flex flex-col items-center justify-center h-full text-gray-400">
                          <Layers className="w-16 h-16 mb-4 opacity-20"/>
                          <p>Chọn ít nhất 2 biến định lượng để thực hiện PCA.</p>
                      </div>
                  )}
              </div>
          </div>
      )}

      {activeTab === 'network' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
              <div className="lg:col-span-1 space-y-4 bg-white p-4 rounded-xl border border-gray-200 h-fit">
                   <h4 className="font-bold text-gray-800 text-sm flex items-center gap-2"><Network className="w-4 h-4"/> Thiết kế Mạng lưới</h4>
                   <div>
                       <label className="text-xs font-semibold text-gray-500 block mb-1">Ngưỡng tương quan (r ≥ {minCorr})</label>
                       <input type="range" min="0.1" max="0.9" step="0.05" value={minCorr} onChange={(e) => setMinCorr(parseFloat(e.target.value))} className="w-full accent-indigo-600" />
                   </div>
                   <div>
                       <label className="text-xs font-semibold text-gray-500 block mb-2">Chọn biến tham gia:</label>
                       <div className="max-h-60 overflow-y-auto custom-scrollbar border rounded p-2 bg-gray-50 space-y-1">
                           {variables.map(v => (
                               <label key={v} className="flex items-center gap-2 text-sm hover:bg-gray-100 p-1 rounded cursor-pointer">
                                   <input type="checkbox" checked={netVars.includes(v)} onChange={() => setNetVars(prev => prev.includes(v) ? prev.filter(i => i !== v) : [...prev, v])} className="rounded text-indigo-600 focus:ring-indigo-500"/>
                                   <span className="truncate">{v}</span>
                               </label>
                           ))}
                       </div>
                   </div>
                   <button onClick={() => handleDownloadSvg('network-svg', 'correlation-network')} className="w-full flex items-center justify-center gap-2 bg-indigo-50 text-indigo-700 py-2 rounded-lg text-sm font-bold hover:bg-indigo-100 transition-colors"><Download className="w-4 h-4"/> Tải SVG</button>
              </div>

              <div className="lg:col-span-3 bg-white p-6 rounded-xl border border-gray-200 shadow-sm min-h-[500px] flex flex-col items-center justify-center relative">
                  <h3 className="absolute top-4 left-6 font-bold text-gray-800 font-apa text-lg">Correlation Network Diagram</h3>
                  {networkData.nodes.length > 0 ? (
                      <svg id="network-svg" width="500" height="500" viewBox="0 0 500 500" className="max-w-full h-auto">
                          <defs>
                              <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="1" dy="1" stdDeviation="1" floodOpacity="0.3" /></filter>
                          </defs>
                          {networkData.links.map((link, i) => {
                              const sourceNode = networkData.nodes.find(n => n.id === link.source);
                              const targetNode = networkData.nodes.find(n => n.id === link.target);
                              if (!sourceNode || !targetNode) return null;
                              const isPositive = link.value > 0;
                              const width = Math.abs(link.value) * 5; 
                              const opacity = Math.abs(link.value);
                              return (
                                  <g key={i}>
                                      <line x1={sourceNode.x} y1={sourceNode.y} x2={targetNode.x} y2={targetNode.y} stroke={isPositive ? "#2563eb" : "#dc2626"} strokeWidth={width} strokeOpacity={opacity} strokeLinecap="round"/>
                                  </g>
                              );
                          })}
                          {networkData.nodes.map((node) => (
                              <g key={node.id} style={{ cursor: 'pointer' }}>
                                  <circle cx={node.x} cy={node.y} r="20" fill="white" stroke="#374151" strokeWidth="2" filter="url(#shadow)" />
                                  <text x={node.x} y={node.y} dy="4" textAnchor="middle" fontSize="10" fontWeight="bold" fill="#1f2937" fontFamily="Times New Roman">{node.id.substring(0, 3)}</text>
                                  <text x={node.x} y={node.y} dx={node.x > 250 ? 25 : -25} dy={node.y > 250 ? 10 : -10} textAnchor={node.x > 250 ? "start" : "end"} fontSize="12" fill="#4b5563" fontFamily="Times New Roman" fontWeight="500">{node.id}</text>
                              </g>
                          ))}
                      </svg>
                  ) : (<div className="text-gray-400">Chọn ít nhất 2 biến để hiển thị mạng lưới.</div>)}
              </div>
          </div>
      )}
    </div>
  );
};

export default AdvancedCharts;
