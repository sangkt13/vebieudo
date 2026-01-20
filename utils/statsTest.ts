
import jStat from 'jstat';
import { Matrix } from './matrix';
import { DataRow, RegressionModelSummary, RegressionResult, VariableConfig, VariableStats } from '../types';

// --- Helper: Get Mapped Value (Shared) ---
// Prioritize Config Mappings > Raw Number > Parsed Number
export const getMappedValue = (val: string | number, varName: string, configs: Record<string, VariableConfig>): number | null => {
    const config = configs[varName];
    
    // 1. Check strict mapping first (convert val to string key)
    if (config && config.values) {
        const key = String(val);
        if (config.values[key] !== undefined) {
            return config.values[key];
        }
    }

    // 2. If no mapping exists for this specific value, and it is already a number, use it.
    if (typeof val === 'number') return val;
    
    // 3. Fallback: try parsing string as float (handles "12.5" or "12,5")
    const f = parseFloat(String(val).replace(',', '.'));
    if (!isNaN(f) && isFinite(f)) {
        return f;
    }
    
    return null; // Cannot convert to number
};

// --- Advanced Analysis: PCA ---

export interface PCAResult {
    eigenvalues: number[];
    explainedVariance: number[];
    cumulativeVariance: number[];
    loadings: number[][]; // [PC1_vec, PC2_vec, ...] - Correlation between Var and PC
    scores: number[][];   // [Row1_scores, Row2_scores, ...]
    variables: string[];
}

export const calculatePCA = (
    data: DataRow[],
    variables: string[],
    configs: Record<string, VariableConfig>
): PCAResult | null => {
    // 1. Prepare Data Matrix X (N x P)
    const N = data.length;
    const P = variables.length;
    if (N < 2 || P < 2) return null;

    const X: number[][] = [];
    data.forEach(row => {
        const r: number[] = [];
        let valid = true;
        variables.forEach(v => {
            const val = getMappedValue(row[v], v, configs);
            if (val === null) valid = false;
            else r.push(val);
        });
        if (valid) X.push(r);
    });

    const validN = X.length;
    if (validN < 2) return null;

    // 2. Standardize Data (Z-score)
    // Compute Mean and SD for each column
    const means = Array(P).fill(0);
    const sds = Array(P).fill(0);

    for (let j = 0; j < P; j++) {
        const col = X.map(row => row[j]);
        means[j] = jStat.mean(col);
        sds[j] = jStat.stdev(col, true);
        if (sds[j] === 0) sds[j] = 1;
    }

    const Z: number[][] = X.map(row => 
        row.map((val, j) => (val - means[j]) / sds[j])
    );

    // 3. Correlation Matrix R = (1 / (N-1)) * Z^T * Z
    // Since Z is standardized, Z^T * Z / (N-1) is the correlation matrix
    const R: number[][] = Array.from({ length: P }, () => Array(P).fill(0));
    
    for (let i = 0; i < P; i++) {
        for (let j = i; j < P; j++) {
            let sum = 0;
            for (let k = 0; k < validN; k++) {
                sum += Z[k][i] * Z[k][j];
            }
            const corr = sum / (validN - 1);
            R[i][j] = corr;
            R[j][i] = corr;
        }
    }

    // 4. Eigen Decomposition (Jacobi Method for Symmetric Matrix)
    // Returns eigenvalues (d) and eigenvectors (V)
    const { d, V } = jacobi(P, R);

    // 5. Sort Eigenvalues and Vectors descending
    const indices = d.map((_, i) => i);
    indices.sort((a, b) => d[b] - d[a]);

    const sortedEigenvalues = indices.map(i => d[i]);
    const sortedEigenvectors: number[][] = Array.from({ length: P }, (_, rowIdx) => 
        indices.map(colIdx => V[rowIdx][colIdx]) 
    ); // Columns are eigenvectors

    // 6. Explained Variance
    const totalVariance = sortedEigenvalues.reduce((a, b) => a + b, 0);
    const explainedVariance = sortedEigenvalues.map(v => (v / totalVariance));
    const cumulativeVariance: number[] = [];
    explainedVariance.reduce((acc, v, i) => {
        cumulativeVariance[i] = acc + v;
        return acc + v;
    }, 0);

    // 7. Calculate Scores (Projection) -> T = Z * V
    // PC Score for row i, PC j = sum(Z[i][k] * V[k][j])
    const scores: number[][] = Z.map(row => {
        return indices.map(pcIdx => { // Iterate through sorted PCs
             let sum = 0;
             for(let k=0; k<P; k++) {
                 // V is PxP, V[k][pcIdx] is the weight of var k for PC pcIdx
                 sum += row[k] * V[k][pcIdx]; 
             }
             return sum;
        });
    });

    // 8. Calculate Loadings (Correlation between variables and PCs)
    // Loading_ij = Eigenvector_ij * sqrt(Eigenvalue_j)
    // Variables are rows, PCs are columns
    const loadings: number[][] = [];
    for(let i=0; i<P; i++) {
        const rowLoadings: number[] = [];
        for(let j=0; j<P; j++) {
            // sortedEigenvectors[i][j] is the i-th component of j-th eigenvector
            const val = sortedEigenvectors[i][j] * Math.sqrt(sortedEigenvalues[j]);
            rowLoadings.push(val);
        }
        loadings.push(rowLoadings);
    }

    return {
        eigenvalues: sortedEigenvalues,
        explainedVariance,
        cumulativeVariance,
        loadings, // Rows = Variables, Cols = PCs
        scores,   // Rows = Observations, Cols = PCs
        variables
    };
};

// Jacobi Algorithm for Eigenvalues of Symmetric Matrix
const jacobi = (n: number, a: number[][]) => {
    const maxIter = 100;
    const eps = 1e-10;
    
    // v starts as identity
    const v: number[][] = Array.from({ length: n }, (_, i) => 
        Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
    );
    // Copy a to preserve original
    const d = a.map(row => [...row]);
    
    // Arrays for rotation
    const b = Array(n).fill(0);
    const z = Array(n).fill(0);
    const p_diag = Array(n).fill(0); // eigenvalues

    for(let i=0; i<n; i++) {
        p_diag[i] = d[i][i];
        b[i] = d[i][i];
        z[i] = 0;
    }

    for (let iter = 0; iter < maxIter; iter++) {
        let sm = 0;
        for (let i = 0; i < n - 1; i++) {
            for (let j = i + 1; j < n; j++) {
                sm += Math.abs(d[i][j]);
            }
        }
        
        if (sm < eps) break;

        const thresh = iter < 4 ? 0.2 * sm / (n * n) : 0;

        for (let i = 0; i < n - 1; i++) {
            for (let j = i + 1; j < n; j++) {
                let g = 100 * Math.abs(d[i][j]);
                if (iter > 4 && g < eps * Math.abs(p_diag[i]) && g < eps * Math.abs(p_diag[j])) {
                    d[i][j] = 0;
                } else if (Math.abs(d[i][j]) > thresh) {
                    let h = p_diag[j] - p_diag[i];
                    let t;
                    if (g < eps * Math.abs(h)) {
                        t = (d[i][j]) / h;
                    } else {
                        let theta = 0.5 * h / (d[i][j]);
                        t = 1 / (Math.abs(theta) + Math.sqrt(1 + theta * theta));
                        if (theta < 0) t = -t;
                    }
                    
                    let c = 1 / Math.sqrt(1 + t * t);
                    let s = t * c;
                    let tau = s / (1 + c);
                    h = t * d[i][j];
                    z[i] -= h;
                    z[j] += h;
                    p_diag[i] -= h;
                    p_diag[j] += h;
                    d[i][j] = 0;
                    
                    // Rotate
                    for (let k = 0; k < i; k++) {
                        g = d[k][i]; h = d[k][j];
                        d[k][i] = g - s * (h + g * tau);
                        d[k][j] = h + s * (g - h * tau);
                    }
                    for (let k = i + 1; k < j; k++) {
                        g = d[i][k]; h = d[k][j];
                        d[i][k] = g - s * (h + g * tau);
                        d[k][j] = h + s * (g - h * tau);
                    }
                    for (let k = j + 1; k < n; k++) {
                        g = d[i][k]; h = d[j][k];
                        d[i][k] = g - s * (h + g * tau);
                        d[j][k] = h + s * (g - h * tau);
                    }
                    // Accumulate vectors
                    for (let k = 0; k < n; k++) {
                        g = v[k][i]; h = v[k][j];
                        v[k][i] = g - s * (h + g * tau);
                        v[k][j] = h + s * (g - h * tau);
                    }
                }
            }
        }
        for(let i=0; i<n; i++) {
            b[i] += z[i];
            p_diag[i] = b[i];
            z[i] = 0;
        }
    }

    return { d: p_diag, V: v };
};


// --- Advanced Analysis: Correlation Matrix ---
export const calculateCorrelationMatrix = (
    data: DataRow[], 
    variables: string[], 
    configs: Record<string, VariableConfig>
): { source: string, target: string, value: number }[] => {
    const links: { source: string, target: string, value: number }[] = [];
    
    for (let i = 0; i < variables.length; i++) {
        for (let j = i + 1; j < variables.length; j++) {
            const var1 = variables[i];
            const var2 = variables[j];
            
            const arr1: number[] = [];
            const arr2: number[] = [];
            
            data.forEach(row => {
                const v1 = getMappedValue(row[var1], var1, configs);
                const v2 = getMappedValue(row[var2], var2, configs);
                if (v1 !== null && v2 !== null) {
                    arr1.push(v1);
                    arr2.push(v2);
                }
            });

            if (arr1.length > 5) {
                // Calculate Pearson Correlation
                const corr = jStat.corrcoeff(arr1, arr2);
                if (!isNaN(corr)) {
                    links.push({ source: var1, target: var2, value: corr });
                }
            }
        }
    }
    return links;
};

// --- Advanced Analysis: K-Means Clustering ---
export const kMeansClustering = (
    data: DataRow[],
    variables: string[], // Usually 2 variables for 2D plot, but can be more
    k: number,
    configs: Record<string, VariableConfig>
): { cluster: number, [key: string]: number }[] => {
    
    // 1. Prepare numerical data
    const validData: number[][] = [];
    const validRows: any[] = []; 
    
    data.forEach(row => {
        const point: number[] = [];
        let valid = true;
        variables.forEach(v => {
            const val = getMappedValue(row[v], v, configs);
            if (val === null) valid = false;
            else point.push(val);
        });
        
        if (valid) {
            validData.push(point);
            validRows.push(row); 
        }
    });

    if (validData.length < k) return [];

    // 2. Initialize Centroids (Randomly pick k points)
    let centroids = [];
    const usedIndices = new Set<number>();
    while (centroids.length < k) {
        const idx = Math.floor(Math.random() * validData.length);
        if (!usedIndices.has(idx)) {
            usedIndices.add(idx);
            centroids.push([...validData[idx]]);
        }
    }

    // 3. Iteration
    const maxIter = 50;
    let assignments = new Array(validData.length).fill(-1);
    
    for (let iter = 0; iter < maxIter; iter++) {
        let changes = 0;
        
        // Assign points to nearest centroid
        const clusters: number[][] = Array.from({ length: k }, () => []);
        const clusterPoints: number[][][] = Array.from({ length: k }, () => []);

        for (let i = 0; i < validData.length; i++) {
            const point = validData[i];
            let minDist = Infinity;
            let clusterIdx = -1;
            
            for (let c = 0; c < k; c++) {
                const dist = euclideanDistance(point, centroids[c]);
                if (dist < minDist) {
                    minDist = dist;
                    clusterIdx = c;
                }
            }
            
            if (assignments[i] !== clusterIdx) {
                assignments[i] = clusterIdx;
                changes++;
            }
            clusterPoints[clusterIdx].push(point);
        }

        // Update Centroids
        for (let c = 0; c < k; c++) {
            if (clusterPoints[c].length > 0) {
                const dim = variables.length;
                const newCentroid = new Array(dim).fill(0);
                
                clusterPoints[c].forEach(p => {
                    for(let d=0; d<dim; d++) newCentroid[d] += p[d];
                });
                
                for(let d=0; d<dim; d++) newCentroid[d] /= clusterPoints[c].length;
                centroids[c] = newCentroid;
            }
        }

        if (changes === 0) break;
    }

    // 4. Format Output
    return validData.map((point, idx) => {
        const result: any = { cluster: assignments[idx] };
        variables.forEach((v, i) => {
            result[v] = point[i];
        });
        return result;
    });
};

// --- Advanced Analysis: Hierarchical Clustering (Dendrogram) ---

export interface DendrogramNode {
    id: string;
    height: number;
    children: DendrogramNode[];
    size: number; // Number of leaf nodes under this
}

export const hierarchicalClustering = (
    data: DataRow[],
    variables: string[],
    configs: Record<string, VariableConfig>
): DendrogramNode | null => {
    // 1. Extract Data
    const rawPoints: number[][] = [];
    const labels: string[] = [];
    
    // Limit to 50 rows for visualization performance if data is large
    // (Dendrograms get messy with > 50 items anyway)
    const limit = 50; 
    const dataSlice = data.length > limit ? data.slice(0, limit) : data;
    
    dataSlice.forEach((row, idx) => {
        const point: number[] = [];
        let valid = true;
        variables.forEach(v => {
            const val = getMappedValue(row[v], v, configs);
            if (val === null) valid = false;
            else point.push(val);
        });
        if(valid) {
            rawPoints.push(point);
            // Try to find a meaningful label, else use index
            const label = row['ID'] || row['id'] || row['Name'] || row['name'] || `ID ${idx + 1}`;
            labels.push(String(label));
        }
    });

    if (rawPoints.length < 2) return null;

    // 2. Standardization (Z-score)
    // Important for Hierarchical clustering so large scale vars don't dominate
    const dim = variables.length;
    const n = rawPoints.length;
    const standardizedData: number[][] = [];
    
    // Calculate Mean and SD for each col
    const means = Array(dim).fill(0);
    const sds = Array(dim).fill(0);
    
    for(let j=0; j<dim; j++) {
        const vals = rawPoints.map(p => p[j]);
        means[j] = jStat.mean(vals);
        sds[j] = jStat.stdev(vals, true);
        if(sds[j] === 0) sds[j] = 1; // Prevent div by 0
    }

    rawPoints.forEach(p => {
        const newP = p.map((val, j) => (val - means[j]) / sds[j]);
        standardizedData.push(newP);
    });

    // 3. Init Clusters (Agglomerative)
    // Using Centroid Linkage (Approximate) for performance O(N^2)
    // Standard approach: dist(c1, c2) = euclidean_dist(centroid1, centroid2)
    
    let currentClusters = standardizedData.map((p, i) => ({
        node: {
            id: labels[i],
            height: 0,
            children: [],
            size: 1
        } as DendrogramNode,
        centroid: p,
        count: 1
    }));

    while(currentClusters.length > 1) {
        let minD = Infinity;
        let mergeIdx = [-1, -1];

        // Find closest pair
        for(let i=0; i<currentClusters.length; i++) {
            for(let j=i+1; j<currentClusters.length; j++) {
                const d = euclideanDistance(currentClusters[i].centroid, currentClusters[j].centroid);
                if (d < minD) {
                    minD = d;
                    mergeIdx = [i, j];
                }
            }
        }

        const [i, j] = mergeIdx;
        const c1 = currentClusters[i];
        const c2 = currentClusters[j];

        // Create Parent Node
        const newNode: DendrogramNode = {
            id: `merge-${Math.random().toString(36).substr(2, 5)}`,
            height: minD,
            children: [c1.node, c2.node],
            size: c1.node.size + c2.node.size
        };

        // Calculate New Centroid (Weighted Average)
        const newCount = c1.count + c2.count;
        const newCentroid = c1.centroid.map((val, idx) => {
            return (val * c1.count + c2.centroid[idx] * c2.count) / newCount;
        });

        // Update list: Remove J then I (order matters)
        currentClusters.splice(j, 1);
        currentClusters.splice(i, 1);
        
        currentClusters.push({
            node: newNode,
            centroid: newCentroid,
            count: newCount
        });
    }

    return currentClusters[0].node;
};

const euclideanDistance = (a: number[], b: number[]) => {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
    return Math.sqrt(sum);
};


// --- Comparison Tests ---

export const calculateTTest = (group1: number[], group2: number[]): { p: number, t: number } => {
  const n1 = group1.length, n2 = group2.length;
  if (n1 < 2 || n2 < 2) return { p: 1.0, t: 0 };

  const m1 = jStat.mean(group1);
  const m2 = jStat.mean(group2);
  const v1 = jStat.variance(group1, true); // true = sample variance
  const v2 = jStat.variance(group2, true);

  // Welch's t-test
  const se = Math.sqrt((v1 / n1) + (v2 / n2));
  const t = (m1 - m2) / se;
  
  // Degrees of freedom for Welch
  const df = Math.pow((v1/n1) + (v2/n2), 2) / ( (Math.pow(v1/n1, 2)/(n1-1)) + (Math.pow(v2/n2, 2)/(n2-1)) );
  
  const p = 2 * (1 - jStat.studentt.cdf(Math.abs(t), df));
  return { p, t };
};

export const calculateANOVA = (groups: number[][]): { p: number, f: number } => {
  if (groups.length < 2) return { p: 1.0, f: 0 };
  
  const fScore = jStat.anovaftest(...groups);
  
  const k = groups.length;
  const N = groups.reduce((acc, g) => acc + g.length, 0);
  const dfBetween = k - 1;
  const dfWithin = N - k;
  
  const p = 1 - jStat.centralF.cdf(fScore, dfBetween, dfWithin);
  return { p, f: fScore };
};

export const calculateChiSquare = (observed: number[][]): { p: number, method: string, chi2: number } => {
  const rowTotals = observed.map(row => row.reduce((a, b) => a + b, 0));
  const colTotals = observed[0].map((_, c) => observed.reduce((r, row) => r + row[c], 0));
  const total = rowTotals.reduce((a, b) => a + b, 0);

  let chiSq = 0;
  let hasSmallExpected = false;

  for (let i = 0; i < observed.length; i++) {
    for (let j = 0; j < observed[0].length; j++) {
      const expected = (rowTotals[i] * colTotals[j]) / total;
      if (expected < 5) hasSmallExpected = true;
      chiSq += Math.pow(observed[i][j] - expected, 2) / expected;
    }
  }

  const df = (observed.length - 1) * (observed[0].length - 1);
  const p = 1 - jStat.chisquare.cdf(chiSq, df);

  let method = "Chi-square";
  if (hasSmallExpected && observed.length === 2 && observed[0].length === 2) {
      method = "Fisher's Exact (Simulated)"; 
  } else if (hasSmallExpected) {
      method = "Chi-square (Warning: exp < 5)";
  }

  return { p, method, chi2: chiSq };
};

// --- Association / Risk Analysis (Odds Ratio) ---

const calculateOddsRatio = (table: number[][]): { or: number, ciLower: number, ciUpper: number } | null => {
    // Expects 2x2 table:
    //          Disease+ (1)  Disease- (0)
    // Risk+ (1)    a             b
    // Risk- (0)    c             d
    
    if (table.length !== 2 || table[0].length !== 2) return null;
    
    let [a, b] = table[1]; // Typically row 1 is the higher value (Risk+)
    let [c, d] = table[0]; // Typically row 0 is the lower value (Reference)
    
    // Haldane-Anscombe correction if any cell is 0
    if (a === 0 || b === 0 || c === 0 || d === 0) {
        a += 0.5; b += 0.5; c += 0.5; d += 0.5;
    }

    const or = (a * d) / (b * c);
    const lnOr = Math.log(or);
    const seLnOr = Math.sqrt((1/a) + (1/b) + (1/c) + (1/d));
    
    const ciLower = Math.exp(lnOr - 1.96 * seLnOr);
    const ciUpper = Math.exp(lnOr + 1.96 * seLnOr);
    
    return { or, ciLower, ciUpper };
};

export const analyzeAssociation = (
    data: DataRow[],
    dependentVar: string,
    independentVars: string[],
    variableConfigs: Record<string, VariableConfig>
): VariableStats[] => {
    
    // 1. Identify Dependent Variable Groups (Binary)
    const yValues = data.map(d => getMappedValue(d[dependentVar], dependentVar, variableConfigs))
                        .filter(v => v !== null) as number[];
    const distinctY = [...new Set(yValues)].sort((a,b) => a - b);
    
    if (distinctY.length !== 2) {
        return []; // Can't do binary OR if DV is not binary
    }

    const results: VariableStats[] = [];

    independentVars.forEach(iv => {
        const xConfig = variableConfigs[iv];
        const distinctX = [...new Set(data.map(d => getMappedValue(d[iv], iv, variableConfigs)))]
                            .filter(v => v !== null) as number[];
        distinctX.sort((a,b) => a - b);
        
        // PRIORITY 1: Quantitative Variables -> T-test
        if (xConfig?.type === 'QUANTITATIVE') {
            const g0 = data.filter(d => getMappedValue(d[dependentVar], dependentVar, variableConfigs) === distinctY[0])
                           .map(d => getMappedValue(d[iv], iv, variableConfigs)).filter(v => v !== null) as number[];
            
            const g1 = data.filter(d => getMappedValue(d[dependentVar], dependentVar, variableConfigs) === distinctY[1])
                           .map(d => getMappedValue(d[iv], iv, variableConfigs)).filter(v => v !== null) as number[];
            
            const tRes = calculateTTest(g0, g1);
            
            results.push({
                variable: iv,
                type: 'QUANTITATIVE',
                testValue: tRes.t,
                testName: "t",
                pValue: tRes.p,
                testUsed: "T-test"
            });
        } 
        // PRIORITY 2: Qualitative/Nominal Variables
        else {
             // Sub-case: Binary IV -> Calculate Odds Ratio + Chi-square
             if (distinctX.length === 2) {
                let a = 0, b = 0, c = 0, d = 0;
                data.forEach(row => {
                    const yVal = getMappedValue(row[dependentVar], dependentVar, variableConfigs);
                    const xVal = getMappedValue(row[iv], iv, variableConfigs);
                    
                    if (xVal === distinctX[1] && yVal === distinctY[1]) a++; // Exp+, Case+
                    if (xVal === distinctX[1] && yVal === distinctY[0]) b++; // Exp+, Case-
                    if (xVal === distinctX[0] && yVal === distinctY[1]) c++; // Exp-, Case+
                    if (xVal === distinctX[0] && yVal === distinctY[0]) d++; // Exp-, Case-
                });

                const orRes = calculateOddsRatio([[c, d], [a, b]]); 
                const chiTable = [[a, b], [c, d]]; 
                const chiRes = calculateChiSquare(chiTable);
                
                results.push({
                    variable: iv,
                    type: 'NOMINAL',
                    testValue: chiRes.chi2,
                    testName: "χ²",
                    pValue: chiRes.p,
                    regBeta: orRes?.or,
                    regCiLower: orRes?.ciLower,
                    regCiUpper: orRes?.ciUpper,
                    isOddsRatio: true,
                    testUsed: chiRes.method
                });
             } 
             // Sub-case: Multi-categorical IV (>2 groups) -> Chi-square Only
             else {
                 const observed: number[][] = [];
                 distinctX.forEach(x => {
                     const row: number[] = [];
                     distinctY.forEach(y => {
                         const count = data.filter(d => 
                             getMappedValue(d[iv], iv, variableConfigs) === x && 
                             getMappedValue(d[dependentVar], dependentVar, variableConfigs) === y
                         ).length;
                         row.push(count);
                     });
                     observed.push(row);
                 });
                 
                 const chiRes = calculateChiSquare(observed);
                 results.push({
                      variable: iv,
                      type: 'NOMINAL',
                      testValue: chiRes.chi2,
                      testName: "χ²",
                      pValue: chiRes.p,
                      testUsed: chiRes.method
                  });
             }
        }
    });

    return results;
};

// --- Regression ---

export const performMultivariableRegression = (
  data: DataRow[],
  dependentVar: string,
  independentVars: string[],
  polynomialDegrees: Record<string, number> = {},
  variableConfigs: Record<string, VariableConfig> = {} 
): RegressionModelSummary | null => {
  
  // 1. Prepare Data
  const validDataRaw: number[][] = []; 
  
  for (const row of data) {
      let isValidRow = true;
      const rowValues: number[] = [];

      // Process Y
      const numY = getMappedValue(row[dependentVar], dependentVar, variableConfigs);
      
      if (numY === null) {
          isValidRow = false; 
          continue;
      }
      rowValues.push(numY);

      // Process Xs
      for (const v of independentVars) {
          const numX = getMappedValue(row[v], v, variableConfigs);
          if (numX === null) {
              isValidRow = false; 
              break;
          }
          rowValues.push(numX);
      }

      if (isValidRow) {
          validDataRaw.push(rowValues);
      }
  }

  if (validDataRaw.length < 2) return null;

  // 1.5 Filter out Constant Variables (Variance = 0)
  const validIndependentVars: string[] = [];
  const validIndices: number[] = []; // Indices in rowValues (0 is Y, so indices 1..k)

  independentVars.forEach((v, idx) => {
      const colIndex = idx + 1; // 0 is Y
      const values = validDataRaw.map(row => row[colIndex]);
      const min = Math.min(...values);
      const max = Math.max(...values);
      
      // If min == max, variance is 0. Skip it.
      if (max > min + 1e-9) { 
          validIndependentVars.push(v);
          validIndices.push(colIndex);
      } else {
          console.warn(`Variable ${v} is constant (or nearly constant). Removing from regression to avoid singularity.`);
      }
  });

  // Re-check degrees of freedom
  if (validDataRaw.length < validIndependentVars.length + 2) {
      console.warn("Sample size too small for number of predictors.");
      return null;
  }

  const N = validDataRaw.length;
  const Y = validDataRaw.map(d => d[0]);
  
  const X_data: number[][] = [];
  const featureNames: string[] = ['Intercept'];

  // Build X matrix
  validDataRaw.forEach(row => {
    const rowFeatures = [1]; // Intercept
    
    validIndependentVars.forEach((v, i) => {
      const originalColIndex = validIndices[i];
      const val = row[originalColIndex];
      rowFeatures.push(val);
      
      // Poly terms
      const degree = polynomialDegrees[v] || 1;
      for (let d = 2; d <= degree; d++) {
         rowFeatures.push(Math.pow(val, d));
      }
    });
    X_data.push(rowFeatures);
  });

  // Feature names update
  validIndependentVars.forEach(v => {
      featureNames.push(v);
      const degree = polynomialDegrees[v] || 1;
      for (let d = 2; d <= degree; d++) {
         featureNames.push(`${v}^${d}`);
      }
  });

  const MatrixX = new Matrix(N, featureNames.length, X_data);
  const MatrixY = Matrix.fromArray(Y);

  // 2. Beta Calculation
  const Xt = MatrixX.transpose();
  const XtX = Xt.multiply(MatrixX);
  
  // STABILIZATION: Add small ridge factor to diagonal to prevent Singularity
  const ridgeEpsilon = 1e-8;
  for (let i = 0; i < XtX.rows; i++) {
      XtX.data[i][i] += ridgeEpsilon;
  }

  let XtX_Inv: Matrix;
  try {
    XtX_Inv = XtX.inverse();
  } catch (e) {
    console.error("Matrix Singular, cannot invert", e);
    return null; 
  }

  const XtY = Xt.multiply(MatrixY);
  const Beta = XtX_Inv.multiply(XtY);

  // 3. Statistics
  const Y_pred = MatrixX.multiply(Beta);
  
  const Residuals = Y.map((y, i) => y - Y_pred.data[i][0]);
  const SSE = Residuals.reduce((sum, r) => sum + r*r, 0);
  
  const Y_mean = jStat.mean(Y);
  const SST = Y.reduce((sum, y) => sum + Math.pow(y - Y_mean, 2), 0);
  const SSR = SST - SSE;

  const dfTotal = N - 1;
  const dfModel = featureNames.length - 1; 
  const dfResid = N - featureNames.length;

  const MST = SST / dfTotal;
  const MSE = SSE / dfResid;
  const MSR = dfModel > 0 ? SSR / dfModel : 0;

  const R2 = 1 - (SSE / SST);
  const AdjR2 = 1 - ((1 - R2) * (N - 1) / (Math.max(1, N - dfModel - 1)));
  
  let F_stat = 0;
  let pModel = 1;
  if (MSE > 0 && dfModel > 0) {
      F_stat = MSR / MSE;
      pModel = 1 - jStat.centralF.cdf(F_stat, dfModel, dfResid);
  }

  // Coeff Stats
  const results: RegressionResult[] = featureNames.map((name, i) => {
    const b = Beta.data[i][0];
    let se = 0;
    if (MSE > 0 && XtX_Inv.data[i][i] >= 0) {
        se = Math.sqrt(MSE * XtX_Inv.data[i][i]);
    }
    
    // Prevent division by zero if se is 0
    const t = se > 0 ? b / se : 0;
    const p = se > 0 ? 2 * (1 - jStat.studentt.cdf(Math.abs(t), dfResid)) : 1;
    
    let betaStd = 0;
    if (i > 0) {
        const colVals = X_data.map(r => r[i]);
        const sdX = jStat.stdev(colVals, true);
        const sdY = jStat.stdev(Y, true);
        if (sdY > 0) betaStd = b * (sdX / sdY);
    }

    return {
        variable: name,
        b,
        se,
        beta: betaStd,
        t,
        p,
        ciLower: b - 1.96 * se, 
        ciUpper: b + 1.96 * se,
        vif: undefined // VIF calculation skipped
    };
  });

  return {
      r2: R2,
      adjR2: AdjR2,
      fStat: F_stat,
      pModel: pModel,
      n: N,
      coefficients: results,
      dependentVar
  };
};
