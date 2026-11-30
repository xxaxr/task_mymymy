


































function eisensteinHuTransfer(k, omegaM, omegaB = omegaM * PLANCK_FB, h = PLANCK_H, Tcmb = PLANCK_TCMB) {
    if (k <= 0) return 1.0;

    const omhh  = omegaM * h * h;
    const obhh  = omegaB * h * h;
    const theta  = Tcmb / 2.7;
    const theta2 = theta * theta;
    const theta4 = theta2 * theta2;


    const fb = obhh / omhh;
    const fc = 1.0 - fb;


    const z_eq = 2.5e4 * omhh / theta4;


    const b1 = 0.313 * Math.pow(omhh, -0.419) * (1.0 + 0.607 * Math.pow(omhh, 0.674));
    const b2 = 0.238 * Math.pow(omhh, 0.223);
    const z_drag = 1291.0 * Math.pow(omhh, 0.251)
                   / (1.0 + 0.659 * Math.pow(omhh, 0.828))
                   * (1.0 + b1 * Math.pow(obhh, b2));




    const R_drag = 31.5 * obhh / theta4 * (1000.0 / z_drag);
    const R_eq   = 31.5 * obhh / theta4 * (1000.0 / z_eq);
    const k_eq   = 0.0746 * omhh / theta2;
    const s = (2.0 / (3.0 * k_eq)) * Math.sqrt(6.0 / R_eq) *
              Math.log((Math.sqrt(1.0 + R_drag) + Math.sqrt(R_drag + R_eq))
                       / (1.0 + Math.sqrt(R_eq)));


    const k_silk = 1.6 * Math.pow(obhh, 0.52) * Math.pow(omhh, 0.73)
                   * (1.0 + Math.pow(10.4 * omhh, -0.95));


    const a1 = Math.pow(46.9 * omhh, 0.670) * (1.0 + Math.pow(32.1 * omhh, -0.532));
    const a2 = Math.pow(12.0 * omhh, 0.424) * (1.0 + Math.pow(45.0 * omhh, -0.582));
    const alpha_c = Math.pow(a1, -fb) * Math.pow(a2, -fb * fb * fb);

    const bb1 = 0.944 / (1.0 + Math.pow(458.0 * omhh, -0.708));
    const bb2 = Math.pow(0.395 * omhh, -0.0266);
    const beta_c = 1.0 / (1.0 + bb1 * (Math.pow(fc, bb2) - 1.0));



    const kPhys = k * h;
    const ks = kPhys * s;


    function T0tilde(kk, alphac, betac) {
        const qq = kk / (13.41 * k_eq);
        const C = 14.2 / alphac + 386.0 / (1.0 + 69.9 * Math.pow(qq, 1.08));
        const T0 = Math.log(Math.E + 1.8 * betac * qq)
                    / (Math.log(Math.E + 1.8 * betac * qq) + C * qq * qq);
        return T0;
    }

    const f_val = 1.0 / (1.0 + Math.pow(ks / 5.4, 4));
    const Tc = f_val * T0tilde(kPhys, 1.0, beta_c)
             + (1.0 - f_val) * T0tilde(kPhys, alpha_c, beta_c);



    const y = z_eq / z_drag;
    const Gy = y * (-6.0 * Math.sqrt(1.0 + y) + (2.0 + 3.0 * y)
               * Math.log((Math.sqrt(1.0 + y) + 1.0) / (Math.sqrt(1.0 + y) - 1.0)));


    const alpha_b = 2.07 * k_eq * s * Gy
                    * Math.pow(1.0 + R_drag, -0.75);

    const beta_node = 8.41 * Math.pow(omhh, 0.435);
    const beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * Math.sqrt((17.2 * omhh) * (17.2 * omhh) + 1.0);


    const stilde = s / Math.pow(1.0 + Math.pow(beta_node / ks, 3), 1.0 / 3.0);

    const Tb_term1 = T0tilde(kPhys, 1.0, 1.0) / (1.0 + Math.pow(ks / 5.2, 2));
    const Tb_term2 = (alpha_b / (1.0 + Math.pow(beta_b / ks, 3)))
                     * Math.exp(-Math.pow(kPhys / k_silk, 1.4));

    const kst = kPhys * stilde;
    const j0_kst = (kst > 0.01)
                   ? Math.sin(kst) / kst
                   : 1.0 - kst * kst / 6.0;
    const Tb = (Tb_term1 + Tb_term2) * j0_kst;


    const T = fb * Tb + fc * Tc;
    return T;
}










function computeSigma8Norm(omegaM, ns = PLANCK_NS) {
    const sigma8 = PLANCK_SIGMA8;
    const R8 = 8.0;


    function windowTH(x) {
        if (x < 0.01) return 1.0 - x * x / 10.0;
        return 3.0 * (Math.sin(x) - x * Math.cos(x)) / (x * x * x);
    }


    const nSteps = 4000;
    const logKmin = Math.log(1e-5);
    const logKmax = Math.log(200.0);
    const dlogK = (logKmax - logKmin) / nSteps;

    let sum = 0;
    for (let i = 0; i <= nSteps; i++) {
        const logK = logKmin + i * dlogK;
        const k = Math.exp(logK);
        const T = eisensteinHuTransfer(k, omegaM);
        const W = windowTH(k * R8);

        const integrand = Math.pow(k, ns + 2) * T * T * W * W * k;
        const weight = (i === 0 || i === nSteps) ? 1 : (i % 2 === 1) ? 4 : 2;
        sum += integrand * weight;
    }
    sum *= dlogK / 3.0;
    sum /= (2.0 * Math.PI * Math.PI);

    return (sigma8 * sigma8) / Math.max(sum, 1e-30);
}










function computeZeldovichRMS(omegaM, ns = PLANCK_NS) {
    const Anorm = computeSigma8Norm(omegaM, ns);

    const nSteps = 4000;
    const logKmin = Math.log(1e-5);
    const logKmax = Math.log(200.0);
    const dlogK = (logKmax - logKmin) / nSteps;

    let sum = 0;
    for (let i = 0; i <= nSteps; i++) {
        const logK = logKmin + i * dlogK;
        const k = Math.exp(logK);
        const T = eisensteinHuTransfer(k, omegaM);

        const integrand = Math.pow(k, ns) * T * T * k;
        const weight = (i === 0 || i === nSteps) ? 1 : (i % 2 === 1) ? 4 : 2;
        sum += integrand * weight;
    }
    sum *= dlogK / 3.0;

    return Math.sqrt(Anorm * sum / (6.0 * Math.PI * Math.PI));
}










function power3D(k, omegaM, ns = PLANCK_NS) {
    if (k <= 0) return 0;
    const T = eisensteinHuTransfer(k, omegaM);
    return Math.pow(k, ns) * T * T;
}














function power2D(k, omegaM, ns = PLANCK_NS) {
    if (k <= 0) return 0;



    const nSteps = 256;
    const kzMax = Math.max(50.0 * k, 2.0);
    const dkz = kzMax / nSteps;
    let sum = 0;
    for (let i = 0; i <= nSteps; i++) {
        const kz = i * dkz;
        const kTotal = Math.sqrt(k * k + kz * kz);
        const val = power3D(kTotal, omegaM, ns);
        if (i === 0 || i === nSteps) {
            sum += val;
        } else if (i % 2 === 1) {
            sum += 4 * val;
        } else {
            sum += 2 * val;
        }
    }
    sum *= dkz / 3.0;


    return (2.0 * sum) / (2.0 * Math.PI);
}






















function generatePkDisplacements(initialTracers, N, simW, simH, omegaM, boxSizeMpc, seed) {





    const gridN = 256;
    const gridN2 = gridN * gridN;
    const cellW = simW / gridN;
    const cellH = simH / gridN;



    const h = PLANCK_H;
    const Lx = boxSizeMpc * h;
    const Ly = Lx * simH / simW;
    const ppm = simW / Lx;



    const sigmaZel = computeZeldovichRMS(omegaM);


    function makeRng(s) {
        let state = (s ^ 0xDEADBEEF) >>> 0;
        return function() {
            state = Math.imul(state ^ (state >>> 16), 0x45d9f3b);
            state = Math.imul(state ^ (state >>> 16), 0x45d9f3b);
            state = (state ^ (state >>> 16)) >>> 0;
            return state / 4294967296;
        };
    }



    const boxHash = Math.round(boxSizeMpc * 1000);
    const rng = makeRng(seed * 31337 + boxHash * 997 + 77);
    function gaussianPair() {
        const u1 = Math.max(1e-30, rng());
        const u2 = rng();
        const mag = Math.sqrt(-2.0 * Math.log(u1));
        return [mag * Math.cos(2.0 * Math.PI * u2), mag * Math.sin(2.0 * Math.PI * u2)];
    }


    const dkx = 2.0 * Math.PI / Lx;
    const dky = 2.0 * Math.PI / Ly;
    const kNyqX = Math.PI * gridN / Lx;
    const kNyqY = Math.PI * gridN / Ly;
    const nLUT = 512;
    const kLUT = new Float64Array(nLUT);
    const pLUT = new Float64Array(nLUT);
    const logKmin = Math.log(Math.min(dkx, dky) * 0.5);
    const logKmax = Math.log(Math.sqrt(kNyqX * kNyqX + kNyqY * kNyqY) * 2.0);
    for (let i = 0; i < nLUT; i++) {
        const logK = logKmin + (logKmax - logKmin) * i / (nLUT - 1);
        kLUT[i] = Math.exp(logK);
        pLUT[i] = power2D(kLUT[i], omegaM);
    }


    function interpP2D(k) {
        if (k <= kLUT[0]) return pLUT[0];
        if (k >= kLUT[nLUT - 1]) return pLUT[nLUT - 1];
        const logK = Math.log(k);
        const t = (logK - logKmin) / (logKmax - logKmin) * (nLUT - 1);
        const i = Math.min(nLUT - 2, Math.floor(t));
        const f = t - i;
        const logP0 = pLUT[i] > 0 ? Math.log(pLUT[i]) : -50;
        const logP1 = pLUT[i + 1] > 0 ? Math.log(pLUT[i + 1]) : -50;
        return Math.exp(logP0 + f * (logP1 - logP0));
    }



    const deltaRe = new Float64Array(gridN2);
    const deltaIm = new Float64Array(gridN2);

    for (let iy = 0; iy < gridN; iy++) {
        for (let ix = 0; ix < gridN; ix++) {
            const idx = iy * gridN + ix;
            const kxIdx = (ix <= gridN / 2) ? ix : ix - gridN;
            const kyIdx = (iy <= gridN / 2) ? iy : iy - gridN;

            const kxPhys = 2.0 * Math.PI * kxIdx / Lx;
            const kyPhys = 2.0 * Math.PI * kyIdx / Ly;
            const kMag = Math.sqrt(kxPhys * kxPhys + kyPhys * kyPhys);

            if (kMag < 1e-30) {
                deltaRe[idx] = 0;
                deltaIm[idx] = 0;
                continue;
            }


            const P = interpP2D(kMag);
            const sigma = Math.sqrt(Math.max(0, P));

            const [g1, g2] = gaussianPair();
            deltaRe[idx] = sigma * g1;
            deltaIm[idx] = sigma * g2;
        }
    }


    for (let iy = 0; iy < gridN; iy++) {
        for (let ix = 0; ix < gridN; ix++) {
            const jx = (gridN - ix) % gridN;
            const jy = (gridN - iy) % gridN;
            const idx1 = iy * gridN + ix;
            const idx2 = jy * gridN + jx;
            if (idx2 > idx1) {
                deltaRe[idx2] = deltaRe[idx1];
                deltaIm[idx2] = -deltaIm[idx1];
            }
        }
    }

    deltaIm[0] = 0;
    deltaIm[gridN / 2] = 0;
    deltaIm[(gridN / 2) * gridN] = 0;
    deltaIm[(gridN / 2) * gridN + gridN / 2] = 0;



    const psixRe = new Float64Array(gridN2);
    const psixIm = new Float64Array(gridN2);
    const psiyRe = new Float64Array(gridN2);
    const psiyIm = new Float64Array(gridN2);

    for (let iy = 0; iy < gridN; iy++) {
        for (let ix = 0; ix < gridN; ix++) {
            const idx = iy * gridN + ix;
            const kxIdx = (ix <= gridN / 2) ? ix : ix - gridN;
            const kyIdx = (iy <= gridN / 2) ? iy : iy - gridN;



            const kxPx = 2.0 * Math.PI * kxIdx / simW;
            const kyPx = 2.0 * Math.PI * kyIdx / simH;
            const k2px = kxPx * kxPx + kyPx * kyPx;

            if (k2px < 1e-30) {
                psixRe[idx] = 0; psixIm[idx] = 0;
                psiyRe[idx] = 0; psiyIm[idx] = 0;
                continue;
            }


            psixRe[idx] =  kxPx * deltaIm[idx] / k2px;
            psixIm[idx] = -kxPx * deltaRe[idx] / k2px;
            psiyRe[idx] =  kyPx * deltaIm[idx] / k2px;
            psiyIm[idx] = -kyPx * deltaRe[idx] / k2px;
        }
    }


    fft2d(psixRe, psixIm, gridN, true);
    fft2d(psiyRe, psiyIm, gridN, true);






    let sumSq = 0;
    for (let i = 0; i < gridN2; i++) {
        sumSq += psixRe[i] * psixRe[i] + psiyRe[i] * psiyRe[i];
    }
    const measuredRMS = Math.sqrt(sumSq / gridN2);


    const targetRMS = sigmaZel * ppm * Math.SQRT2;
    const normFactor = (measuredRMS > 1e-10) ? (targetRMS / measuredRMS) : 1.0;
    for (let i = 0; i < gridN2; i++) {
        psixRe[i] *= normFactor;
        psiyRe[i] *= normFactor;
    }


    const displacements = new Float32Array(N * 2);

    for (let i = 0; i < N; i++) {
        const g = initialTracers[i];


        const gx = g.qx / cellW - 0.5;
        const gy = g.qy / cellH - 0.5;
        const ix0 = Math.floor(gx);
        const iy0 = Math.floor(gy);
        const fx = gx - ix0;
        const fy = gy - iy0;

        let px = 0, py = 0;
        for (let dy = 0; dy <= 1; dy++) {
            for (let dx = 0; dx <= 1; dx++) {
                const wx = dx === 0 ? (1 - fx) : fx;
                const wy = dy === 0 ? (1 - fy) : fy;
                const w = wx * wy;
                let cx = (ix0 + dx) % gridN; if (cx < 0) cx += gridN;
                let cy = (iy0 + dy) % gridN; if (cy < 0) cy += gridN;
                const gidx = cy * gridN + cx;
                px += psixRe[gidx] * w;
                py += psiyRe[gidx] * w;
            }
        }

        displacements[i * 2] = px;
        displacements[i * 2 + 1] = py;
    }

    return displacements;
}
