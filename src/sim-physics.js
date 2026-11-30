


























const SOFTENING_LENGTH = 2.0;
const SOFTENING_LENGTH_SQ = SOFTENING_LENGTH * SOFTENING_LENGTH;
const SHELL_CROSSING_RADIUS = 1.5;
const SHELL_CROSSING_RADIUS_SQ = SHELL_CROSSING_RADIUS * SHELL_CROSSING_RADIUS;
const GRAVITY_BASE_STRENGTH = 0.002;
const REFERENCE_TRACER_COUNT = 50000;
const REFERENCE_DT = 0.002;
const MAX_VELOCITY = 1.0;
const ADHESION_ALPHA = 0.8;





function computeGridParams(N, SIM_W, SIM_H, cellSearchCount) {
    const searchCells = cellSearchCount || 9;
    const gridSide = Math.floor(Math.sqrt(N));
    const safeGridSide = Math.min(2000, Math.max(10, gridSide));
    const maxDim = Math.max(SIM_W, SIM_H);
    const cellSize = Math.max(2, maxDim / safeGridSide);
    const gridW = Math.ceil(SIM_W / cellSize);
    const gridH = Math.ceil(SIM_H / cellSize);
    const gridSize = gridW * gridH;
    const meanDensity = (N / (gridW * gridH)) * searchCells;
    const densityThreshold = meanDensity * 2.0;
    return { cellSize, gridW, gridH, gridSize, meanDensity, densityThreshold };
}




function applySculpting(mx, my, range, N, initialTracers, tracerForces, tracerForces2, offsets, dispScale, disp2Scale, SIM_W, SIM_H) {
    const rangeSq = range * range;
    for (let i = 0; i < N; i++) {
        const g = initialTracers[i];
        const bx = g.qx + tracerForces[i * 2] * dispScale + tracerForces2[i * 2] * disp2Scale;
        const by = g.qy + tracerForces[i * 2 + 1] * dispScale + tracerForces2[i * 2 + 1] * disp2Scale;
        let px = bx + offsets[i * 2];
        let py = by + offsets[i * 2 + 1];
        px = ((px % SIM_W) + SIM_W) % SIM_W;
        py = ((py % SIM_H) + SIM_H) % SIM_H;

        let dx = mx - px;
        let dy = my - py;
        if (dx > SIM_W * 0.5) dx -= SIM_W;
        if (dx < -SIM_W * 0.5) dx += SIM_W;
        if (dy > SIM_H * 0.5) dy -= SIM_H;
        if (dy < -SIM_H * 0.5) dy += SIM_H;

        const distSq = dx * dx + dy * dy;
        if (distSq < rangeSq) {
            const dist = Math.sqrt(distSq);
            const strength = 0.5 * (1.0 - dist / range);
            offsets[i * 2] += (dx / dist) * strength * 5.0;
            offsets[i * 2 + 1] += (dy / dist) * strength * 5.0;
        }
    }
}










function updatePositionsAndBuildGrid(
    N, initialTracers, tracerForces, tracerForces2, offsets, crossingAccum,
    dispScale, growthD, rawScale, densityFactor,
    SIM_W, SIM_H, physX, physY, cellSize, gridW, gridH, head, next,
    useAdhesion
) {
    head.fill(-1);
    const scaleFactor = 120 * Math.min(1.0, rawScale) * densityFactor;
    const adhesionOn = useAdhesion !== false;
    for (let i = 0; i < N; i++) {
        const g = initialTracers[i];


        const effectiveD1 = adhesionOn
            ? growthD / (1.0 + ADHESION_ALPHA * crossingAccum[i])
            : growthD;

        const particleDispScale = effectiveD1 * scaleFactor;

        const particleDisp2Scale = (-3 / 7) * effectiveD1 * particleDispScale;

        const bx = g.qx + tracerForces[i * 2] * particleDispScale
                        + tracerForces2[i * 2] * particleDisp2Scale;
        const by = g.qy + tracerForces[i * 2 + 1] * particleDispScale
                        + tracerForces2[i * 2 + 1] * particleDisp2Scale;
        let px = bx + offsets[i * 2];
        let py = by + offsets[i * 2 + 1];
        px = ((px % SIM_W) + SIM_W) % SIM_W;
        py = ((py % SIM_H) + SIM_H) % SIM_H;
        physX[i] = px;
        physY[i] = py;

        const gx = Math.floor(px / cellSize);
        const gy = Math.floor(py / cellSize);
        if (gx >= 0 && gx < gridW && gy >= 0 && gy < gridH) {
            const cellIdx = gy * gridW + gx;
            next[i] = head[cellIdx];
            head[cellIdx] = i;
        }
    }
}




function recordTrails(N, initialTracers, physX, physY, virialScale, trailHistory, trailPercentage, SIM_W, SIM_H) {
    if (trailPercentage <= 0) return;
    if (Date.now() % 50 >= 20) return;
    const simW = SIM_W | 0;
    const simH = SIM_H | 0;
    const limit = Math.floor(N * (trailPercentage / 100));
    for (let i = 0; i < limit; i++) {
        const g = initialTracers[i];
        const thermalX = g.noiseX * virialScale;
        const thermalY = g.noiseY * virialScale;
        const hotX = ((physX[i] + thermalX) % simW + simW) % simW;
        const hotY = ((physY[i] + thermalY) % simH + simH) % simH;
        trailHistory[i].path.push(Math.round(hotX), Math.round(hotY));
    }
}










function processGPUGravityResult(gpuResult, N, densities, crossingAccum, gravForces, densityThreshold, doPhysics, dtRatio = 1.0) {
    if (!gpuResult || !gpuResult.forces) return false;
    const forces = gpuResult.forces;
    const colorDensities = gpuResult.colorDensities;
    for (let i = 0; i < N; i++) {
        const base = i * 4;
        const fullDensityCount = forces[base + 2];
        const crossingCount = forces[base + 3];

        densities[i] = colorDensities ? colorDensities[i] : fullDensityCount;


        if (doPhysics && fullDensityCount > densityThreshold && crossingCount > 0) {
            crossingAccum[i] += crossingCount * 0.02 * dtRatio;
        }
        if (doPhysics) {
            gravForces[i * 2] = forces[base];
            gravForces[i * 2 + 1] = forces[base + 1];
        } else {
            gravForces[i * 2] = 0;
            gravForces[i * 2 + 1] = 0;
        }
    }
    return true;
}








function computeCPUGravity(
    N, physX, physY, head, next, tracerForces,
    gridW, gridH, cellSize, SIM_W, SIM_H,
    densities, crossingAccum, gravForces,
    densityThreshold, effectiveGravity, doPhysics, dtRatio = 1.0
) {
    const maxDistSq = cellSize * cellSize * 9;
    for (let i = 0; i < N; i++) {
        let fx = 0, fy = 0;
        const px = physX[i];
        const py = physY[i];
        const gx = Math.floor(px / cellSize);
        const gy = Math.floor(py / cellSize);
        let localDensityCount = 0;
        let crossingCount = 0;

        for (let dyC = -1; dyC <= 1; dyC++) {
            for (let dxC = -1; dxC <= 1; dxC++) {
                let cx = gx + dxC;
                let shiftX = 0;
                if (cx < 0) { cx += gridW; shiftX = -SIM_W; }
                else if (cx >= gridW) { cx -= gridW; shiftX = SIM_W; }
                let cy = gy + dyC;
                let shiftY = 0;
                if (cy < 0) { cy += gridH; shiftY = -SIM_H; }
                else if (cy >= gridH) { cy -= gridH; shiftY = SIM_H; }

                if (cx >= 0 && cx < gridW && cy >= 0 && cy < gridH) {
                    const cellIdx = cy * gridW + cx;
                    let j = head[cellIdx];
                    while (j !== -1) {
                        localDensityCount++;
                        if (i !== j) {
                            const dx = physX[j] + shiftX - px;
                            const dy = physY[j] + shiftY - py;
                            const distSq = dx * dx + dy * dy;


                            if (doPhysics && distSq < maxDistSq && distSq > 1.0) {
                                const f = effectiveGravity / (distSq + SOFTENING_LENGTH_SQ);
                                fx += dx * f;
                                fy += dy * f;
                            }


                            if (distSq < SHELL_CROSSING_RADIUS_SQ) {
                                const dot = tracerForces[i * 2] * tracerForces[j * 2] +
                                            tracerForces[i * 2 + 1] * tracerForces[j * 2 + 1];
                                if (dot < 0) crossingCount++;
                            }
                        }
                        j = next[j];
                    }
                }
            }
        }
        densities[i] = localDensityCount;


        if (doPhysics && localDensityCount > densityThreshold && crossingCount > 0) {
            crossingAccum[i] += crossingCount * 0.02 * dtRatio;
        }
        if (doPhysics) {
            gravForces[i * 2] = fx;
            gravForces[i * 2 + 1] = fy;
        } else {
            gravForces[i * 2] = 0;
            gravForces[i * 2 + 1] = 0;
        }
    }
}








function applyHalfKick(velocities, gravForces, N) {
    for (let i = 0; i < N; i++) {
        const vx = velocities[i * 2] + gravForces[i * 2] * 0.5;
        const vy = velocities[i * 2 + 1] + gravForces[i * 2 + 1] * 0.5;
        if (isFinite(vx) && isFinite(vy)) {
            velocities[i * 2] = vx;
            velocities[i * 2 + 1] = vy;
        } else {
            velocities[i * 2] = 0;
            velocities[i * 2 + 1] = 0;
        }
    }
}







function smoothForces(gravForces, prevGravForces, N) {
    for (let i = 0; i < N * 2; i++) {
        const blended = 0.5 * gravForces[i] + 0.5 * prevGravForces[i];
        prevGravForces[i] = gravForces[i];
        gravForces[i] = blended;
    }
}





function smoothDensities(densities, smoothedDensities, N, isActive) {
    if (isActive) {
        const lerpFactor = 0.05;
        for (let i = 0; i < N; i++) {
            smoothedDensities[i] += (densities[i] - smoothedDensities[i]) * lerpFactor;
        }
    } else {
        for (let i = 0; i < N; i++) {
            smoothedDensities[i] = densities[i];
        }
    }
}






function computeColorDensitiesFromPositions(N, physX, physY, SIM_W, SIM_H, tracerForces, outDensities, outMeanDensity) {
    const gp = computeGridParams(N, SIM_W, SIM_H, 9);
    const { cellSize, gridW, gridH, gridSize, meanDensity, densityThreshold } = gp;

    const head = new Int32Array(gridSize).fill(-1);
    const next = new Int32Array(N);
    for (let i = 0; i < N; i++) {
        const gx = Math.floor(physX[i] / cellSize);
        const gy = Math.floor(physY[i] / cellSize);
        if (gx >= 0 && gx < gridW && gy >= 0 && gy < gridH) {
            const cellIdx = gy * gridW + gx;
            next[i] = head[cellIdx];
            head[cellIdx] = i;
        } else {
            next[i] = -1;
        }
    }

    const dummyCrossing = new Float32Array(N);
    const dummyForces = new Float32Array(N * 2);
    computeCPUGravity(
        N, physX, physY, head, next, tracerForces,
        gridW, gridH, cellSize, SIM_W, SIM_H,
        outDensities, dummyCrossing, dummyForces,
        densityThreshold, 0, false, 1.0
    );

    return meanDensity;
}








function estimateFrozenLocalVelocities(opts) {
    const {
        N,
        physX,
        physY,
        tracerForces,
        SIM_W,
        SIM_H,
        effectiveGravity,
        hubbleDrag,
        iterations,
        outVelocities,
        outDensities,
        outSmoothedDensities,
        outCrossingAccum
    } = opts;

    const gp = computeGridParams(N, SIM_W, SIM_H, 9);
    const { cellSize, gridW, gridH, gridSize, meanDensity, densityThreshold } = gp;

    const head = new Int32Array(gridSize).fill(-1);
    const next = new Int32Array(N);
    for (let i = 0; i < N; i++) {
        const gx = Math.floor(physX[i] / cellSize);
        const gy = Math.floor(physY[i] / cellSize);
        if (gx >= 0 && gx < gridW && gy >= 0 && gy < gridH) {
            const cellIdx = gy * gridW + gx;
            next[i] = head[cellIdx];
            head[cellIdx] = i;
        } else {
            next[i] = -1;
        }
    }

    outVelocities.fill(0);
    outDensities.fill(0);
    outSmoothedDensities.fill(0);
    outCrossingAccum.fill(0);

    const gravForces = new Float32Array(N * 2);
    const prevGravForces = new Float32Array(N * 2);
    const stepCount = Math.max(1, iterations | 0);

    for (let step = 0; step < stepCount; step++) {
        computeCPUGravity(
            N, physX, physY, head, next, tracerForces,
            gridW, gridH, cellSize, SIM_W, SIM_H,
            outDensities, outCrossingAccum, gravForces,
            densityThreshold, effectiveGravity, true, 1.0
        );

        if (step > 0) {
            smoothForces(gravForces, prevGravForces, N);
        }

        applyHalfKick(outVelocities, gravForces, N);

        for (let i = 0; i < N; i++) {
            let vx = outVelocities[i * 2] * hubbleDrag;
            let vy = outVelocities[i * 2 + 1] * hubbleDrag;
            if (!isFinite(vx)) vx = 0;
            if (!isFinite(vy)) vy = 0;
            vx = Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, vx));
            vy = Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, vy));
            outVelocities[i * 2] = vx;
            outVelocities[i * 2 + 1] = vy;
        }
    }

    outSmoothedDensities.set(outDensities);
    return meanDensity;
}







function integrateVelocities(velocities, offsets, hubbleDrag, N) {
    for (let i = 0; i < N; i++) {
        let vx = velocities[i * 2] * hubbleDrag;
        let vy = velocities[i * 2 + 1] * hubbleDrag;
        if (!isFinite(vx)) vx = 0;
        if (!isFinite(vy)) vy = 0;
        vx = Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, vx));
        vy = Math.max(-MAX_VELOCITY, Math.min(MAX_VELOCITY, vy));
        velocities[i * 2] = vx;
        velocities[i * 2 + 1] = vy;
        offsets[i * 2] += vx;
        offsets[i * 2 + 1] += vy;
    }
}

















const SCATTER_LUT_SIZE = 1024;
const SCATTER_SIN_LUT = new Float32Array(SCATTER_LUT_SIZE);
const SCATTER_COS_LUT = new Float32Array(SCATTER_LUT_SIZE);
const SCATTER_LUT_SCALE = SCATTER_LUT_SIZE / (2 * Math.PI);
for (let i = 0; i < SCATTER_LUT_SIZE; i++) {
    const angle = (i / SCATTER_LUT_SIZE) * 2 * Math.PI;
    SCATTER_SIN_LUT[i] = Math.sin(angle);
    SCATTER_COS_LUT[i] = Math.cos(angle);
}


const SCATTER_DENSITY_ALPHA   = 1.5;
const SCATTER_CROSSING_GAMMA  = 0.3;
const SCATTER_GROWTH_BETA     = 0.5;
const SCATTER_ANISO_STRENGTH  = 0.6;
const SCATTER_PHASE_SPEED     = 0.8;
const SCATTER_MAX_AMPLITUDE   = 8.0;










function initThermalPhases(N, seedVal) {
    const arr = new Float32Array(N + 2 * N);

    let h = (seedVal * 196314165 + 907633515) >>> 0;
    for (let i = 0; i < N; i++) {
        h = Math.imul(h ^ (i * 2654435761), 0x85ebca6b);
        h ^= h >>> 13;
        h = Math.imul(h, 0xc2b2ae35);
        h ^= h >>> 16;
        arr[i] = ((h >>> 0) / 4294967296) * 2 * Math.PI;
    }
    return arr;
}















function computeThermalScatter(
    N, thermalPhases, smoothedDensities, crossingAccum, tracerForces,
    virialScale, growthRate, dt, meanDensity
) {
    const safeMean = meanDensity > 0 ? meanDensity : 1;


    const growthMod = Math.min(2.0, Math.max(0.2, Math.pow(growthRate, SCATTER_GROWTH_BETA)));


    const phaseStep = SCATTER_PHASE_SPEED * dt;

    for (let i = 0; i < N; i++) {

        let phase = thermalPhases[i] + phaseStep;
        if (phase > 6.283185307) phase -= 6.283185307;
        thermalPhases[i] = phase;


        const lutIdx = ((phase * SCATTER_LUT_SCALE) | 0) & 0x3FF;
        const sinP = SCATTER_SIN_LUT[lutIdx];
        const cosP = SCATTER_COS_LUT[lutIdx];


        const rho = smoothedDensities[i] || 0;
        const densityMod = 1.0 / (1.0 + SCATTER_DENSITY_ALPHA * rho / safeMean);


        const crossMod = 1.0 + SCATTER_CROSSING_GAMMA * crossingAccum[i];


        let amp = virialScale * densityMod * crossMod * growthMod;
        if (amp > SCATTER_MAX_AMPLITUDE) amp = SCATTER_MAX_AMPLITUDE;


        let dx = cosP * amp;
        let dy = sinP * amp;


        const fx = tracerForces[i * 2];
        const fy = tracerForces[i * 2 + 1];
        const fMag = Math.sqrt(fx * fx + fy * fy);
        if (fMag > 1e-6) {

            const ux = fx / fMag;
            const uy = fy / fMag;
            const proj = dx * ux + dy * uy;
            const perpX = dx - proj * ux;
            const perpY = dy - proj * uy;
            const stretch = 1.0 + SCATTER_ANISO_STRENGTH;
            const shrink = 1.0 - SCATTER_ANISO_STRENGTH * 0.5;
            dx = proj * stretch * ux + perpX * shrink;
            dy = proj * stretch * uy + perpY * shrink;
        }


        thermalPhases[N + i * 2] = dx;
        thermalPhases[N + i * 2 + 1] = dy;
    }
}
