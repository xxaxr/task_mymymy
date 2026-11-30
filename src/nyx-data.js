









const NYX_GRID_SIZE = 128;
const NYX_VOXEL_COUNT = NYX_GRID_SIZE * NYX_GRID_SIZE * NYX_GRID_SIZE;

const NYX_HIST_MIN = 7.5;
const NYX_HIST_MAX = 14.5;
const NYX_HIST_BINS = 140;







function parseNyxDensity(buffer) {
    const dv = new DataView(buffer);
    const out = new Float32Array(NYX_VOXEL_COUNT);
    const N = NYX_GRID_SIZE;
    for (let x = 0; x < N; x++) {
        const xBase = x * N * N;
        for (let y = 0; y < N; y++) {
            const rawBase = y * N + xBase;
            const outBase = xBase + y * N;
            for (let z = 0; z < N; z++) {
                out[outBase + z] = dv.getFloat32((rawBase + z) * 4, true);
            }
        }
    }
    return out;
}


function computeDensityStats(arr) {
    let min = Infinity, max = -Infinity, sum = 0, sumSq = 0;
    const n = arr.length;
    for (let i = 0; i < n; i++) {
        const v = arr[i];
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        sumSq += v * v;
    }
    const mean = sum / n;
    const variance = Math.max(0, sumSq / n - mean * mean);
    return { min, max, mean, std: Math.sqrt(variance), count: n };
}


function quantileFromHist(hist, domainMin, domainMax, q) {
    let total = 0;
    for (let i = 0; i < hist.length; i++) total += hist[i];
    const target = q * total;
    const binW = (domainMax - domainMin) / hist.length;
    let cum = 0;
    for (let i = 0; i < hist.length; i++) {
        if (cum + hist[i] >= target) {
            const frac = hist[i] > 0 ? (target - cum) / hist[i] : 0;
            return domainMin + (i + frac) * binW;
        }
        cum += hist[i];
    }
    return domainMax;
}





function summarizeDensity(data, domainMin = NYX_HIST_MIN, domainMax = NYX_HIST_MAX, numBins = NYX_HIST_BINS) {
    const n = data.length;
    let min = Infinity, max = -Infinity, sum = 0, sumSq = 0;
    const hist = new Uint32Array(numBins);
    const binW = (domainMax - domainMin) / numBins;
    const invBinW = 1 / binW;

    for (let i = 0; i < n; i++) {
        const v = data[i];
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        sumSq += v * v;
        let b = Math.floor((v - domainMin) * invBinW);
        if (b < 0) b = 0;
        if (b >= numBins) b = numBins - 1;
        hist[b]++;
    }
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));

    return {
        min, max, mean, std,
        hist, domainMin, domainMax, numBins,
        p1: quantileFromHist(hist, domainMin, domainMax, 0.01),
        p5: quantileFromHist(hist, domainMin, domainMax, 0.05),
        p50: quantileFromHist(hist, domainMin, domainMax, 0.50),
        p95: quantileFromHist(hist, domainMin, domainMax, 0.95),
        p99: quantileFromHist(hist, domainMin, domainMax, 0.99)
    };
}


function histogramFraction(summary, a, b) {
    const { hist, domainMin, domainMax, numBins } = summary;
    const binW = (domainMax - domainMin) / numBins;
    let total = 0, inside = 0;
    for (let i = 0; i < numBins; i++) {
        const c = hist[i];
        total += c;
        const lo = domainMin + i * binW;
        const hi = lo + binW;
        if (hi > a && lo < b) inside += c;
    }
    return total > 0 ? inside / total : 0;
}




const _f32 = new Float32Array(1);
const _i32 = new Int32Array(_f32.buffer);

function floatToHalf(val) {
    _f32[0] = val;
    const x = _i32[0];
    const sign = (x >> 16) & 0x8000;
    let exp = (x >> 23) & 0xff;
    let mant = x & 0x7fffff;
    if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
    let e = exp - 127 + 15;
    if (e >= 0x1f) return sign | 0x7c00;
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x800000;
        const shift = 14 - e;
        return sign | (mant >> shift);
    }
    return sign | (e << 10) | (mant >> 13);
}


function volumeToHalf(data, texMin, texMax) {
    const n = data.length;
    const out = new Uint16Array(n);
    const inv = 1 / Math.max(1e-6, texMax - texMin);
    for (let i = 0; i < n; i++) {
        let t = (data[i] - texMin) * inv;
        if (t < 0) t = 0; else if (t > 1) t = 1;
        out[i] = floatToHalf(t);
    }
    return out;
}










async function loadNyxDataset(files, onProgress) {
    const fileArr = Array.from(files)
        .filter(f => /\.dat$/i.test(f.name))
        .sort((a, b) => a.name.localeCompare(b.name));
    if (fileArr.length === 0) throw new Error('未找到 .dat 数据文件');

    const summaries = [];
    for (let i = 0; i < fileArr.length; i++) {
        const buf = await fileArr[i].arrayBuffer();
        const data = parseNyxDensity(buf);
        summaries.push({ name: fileArr[i].name, ...summarizeDensity(data) });
        if (onProgress) onProgress((i + 1) / fileArr.length, fileArr[i].name);

        await new Promise(r => setTimeout(r, 0));
    }

    const min = Math.min(...summaries.map(s => s.min));
    const max = Math.max(...summaries.map(s => s.max));


    const cache = new Map();
    const CACHE_LIMIT = 3;

    return {
        files: fileArr,
        names: fileArr.map(f => f.name),
        summaries,
        min,
        max,
        async getData(index) {
            if (cache.has(index)) {
                const v = cache.get(index);
                cache.delete(index);
                cache.set(index, v);
                return v;
            }
            const buf = await fileArr[index].arrayBuffer();
            const data = parseNyxDensity(buf);
            cache.set(index, data);
            if (cache.size > CACHE_LIMIT) {
                cache.delete(cache.keys().next().value);
            }
            return data;
        }
    };
}
