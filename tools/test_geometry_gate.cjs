const assert = require("node:assert/strict");
const vm = require("node:vm");
const manifest = require("../app/src/main/assets/SpatialML/banana/manifest.json");
const graph = require("../app/src/main/assets/SpatialML/banana/pipeline/inference.json");
const pose3dGraph = require("../app/src/main/assets/SpatialML/banana/pipeline/pose3d.json");
const [decodeAndSample, projectDepth] = graph.operators
    .filter(op => op.type.includes("JAVASCRIPT"))
    .map(op => op.attrs[0]);
const [decodePose3d] = pose3dGraph.operators
    .filter(op => op.type.includes("JAVASCRIPT"))
    .map(op => op.attrs[0]);

const ANCHORS = 2100;
function putAnchor(yolo, index, cxPx, cyPx, wPx, hPx, score, kps) {
    yolo[index] = cxPx;
    yolo[ANCHORS + index] = cyPx;
    yolo[2 * ANCHORS + index] = wPx;
    yolo[3 * ANCHORS + index] = hPx;
    yolo[4 * ANCHORS + index] = score;
    if (kps) {
        for (const [k, [kx, ky, kc]] of Object.entries(kps)) {
            const ch = 5 + Number(k) * 3;
            yolo[ch * ANCHORS + index] = kx;
            yolo[(ch + 1) * ANCHORS + index] = ky;
            yolo[(ch + 2) * ANCHORS + index] = kc;
        }
    }
}

// Test 1: YOLO-pose decode, score threshold, size filter, IoU NMS, edge clamping, and 8-person cap (3 pts/person).
{
    const yolo = new Float32Array(56 * ANCHORS);
    for (let i = 0; i < 10; i++) {
        putAnchor(yolo, i * 10, 25 + i * 28, 160, 24, 140, 0.90 - i * 0.05);
    }
    putAnchor(yolo, 5, 26, 162, 24, 140, 0.88);
    putAnchor(yolo, 200, 160, 160, 4, 40, 0.95);
    putAnchor(yolo, 201, 200, 160, 40, 140, 0.22);
    putAnchor(yolo, 300, 2, 160, 60, 160, 0.96);

    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    const person_roi = new Float32Array(32);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected, person_roi });

    assert.ok(Math.abs(detected[0] - 0.96) < 1e-5);
    assert.ok(Math.abs(person_roi[0] - 3.2) < 1e-4);
    assert.ok(Math.abs(person_roi[2] - 96) < 1e-4);
    assert.ok(Math.abs(detected[16] - 0.90) < 1e-5);
    assert.ok(Math.abs(detected[112] - 0.60) < 1e-5);
    for (let p = 0; p < 3; p++) {
        assert.ok(uv[p * 2] >= 1 && uv[p * 2] <= 510);
        assert.ok(uv[p * 2 + 1] >= 1 && uv[p * 2 + 1] <= 510);
    }
}

// Test 2: 3-point median depth, metric width/height, Y-up negation, partial missing depth, and 138-float pose passthrough.
{
    const detected = new Float32Array(128);
    const uv = new Float32Array(80);
    const point = new Float32Array(120);
    const cam = new Float32Array([400, 0, 256, 0, 400, 256, 0, 0, 1]);

    // Slot 0: centered at (256, 256), bbox 100x200 in 512px space + 11 pose angles
    detected.set([0.88, 256, 256, 100, 200, 0.22, -0.15, 0.40, 1.50, 0.30, 1.85, 0.55, 0.25, -0.10, 0.30, 0.05], 0);
    const pts0 = [
        [256, 232, 0.2, -0.12, -2.0],
        [246, 232, 0.15, -0.12, -2.04],
        [266, 232, 0.25, -0.12, -1.98],
    ];
    pts0.forEach(([u, v, x, y, z], j) => {
        uv[j * 2] = u;
        uv[j * 2 + 1] = v;
        point[j * 3] = x;
        point[j * 3 + 1] = y;
        point[j * 3 + 2] = z;
    });

    // Slot 1: two conflicting depths, so neither can establish a new position.
    detected.set([0.65, 128, 256, 80, 180, 0, 0, 0, 0.45, 0.45, 0.45, 0.45, 0.04, 0.04, 0.04, 0.04], 16);
    uv.set([128, 256, 120, 256, 136, 256], 10);
    point.set([-0.6, 0.0, -2.0], 15);
    point.set([-1.5, 0.0, -5.0], 18);

    // Slot 2: detected candidate with all 3 depth points missing
    detected.set([0.50, 384, 256, 80, 180, 0, 0, 0, 0.45, 0.45, 0.45, 0.45, 0.04, 0.04, 0.04, 0.04], 32);
    uv.set([384, 256, 376, 256, 392, 256], 20);

    const result = new Float32Array(138);
    const roi_affine = new Float32Array(6);
    const roi_meta = new Float32Array(4);
    const person_roi = new Float32Array(32);
    person_roi.set([240, 180, 110, 220], 0);
    vm.runInNewContext(projectDepth, { point, detected, uv, cam, result, roi_affine, roi_meta, person_roi });
    assert.equal(roi_meta[0], 0);
    assert.equal(roi_meta[1], 240);
    assert.equal(roi_meta[2], 180);
    assert.ok(Math.abs(roi_meta[3] - 220 * 1.28) < 1e-4);
    assert.ok(Math.abs(roi_affine[0] - 256 / roi_meta[3]) < 1e-4);

    assert.equal(result[136], 3);
    assert.equal(result[137], 1);

    // Slot 0: sorted z desc -> [-1.98, -2.0, -2.04], median idx 1 -> (256, 232, 0.2, -0.12, -2.0)
    assert.ok(Math.abs(result[0] - 0.88) < 1e-5);
    assert.ok(Math.abs(result[1] - 0.2) < 1e-4);
    assert.ok(Math.abs(result[2] - (0.12 - ((256 - 232) / 400) * 2.0)) < 1e-4);
    assert.ok(Math.abs(result[3] - (-2.0)) < 1e-4);
    assert.ok(Math.abs(result[4] - (100 / 400) * 2.0) < 1e-4);
    assert.ok(Math.abs(result[5] - (200 / 400) * 2.0) < 1e-4);
    assert.ok(Math.abs(result[6] - 0.22) < 1e-5);
    assert.ok(Math.abs(result[7] - (-0.15)) < 1e-5);
    assert.ok(Math.abs(result[8] - 0.40) < 1e-5);
    assert.ok(Math.abs(result[9] - 1.50) < 1e-5);
    assert.ok(Math.abs(result[10] - 0.30) < 1e-5);
    assert.ok(Math.abs(result[11] - 1.85) < 1e-5);
    assert.ok(Math.abs(result[12] - 0.55) < 1e-5);
    assert.ok(Math.abs(result[13] - 0.25) < 1e-5);
    assert.ok(Math.abs(result[14] - (-0.10)) < 1e-5);
    assert.ok(Math.abs(result[15] - 0.30) < 1e-5);
    assert.ok(Math.abs(result[16] - 0.05) < 1e-5);

    assert.equal(result[17], 0);
    assert.equal(result[20], 0);

    // Slot 2 zeroed
    assert.equal(result[34], 0);
}

// Test 3: Keypoint pose extraction (front/back yaw, torso lean, head tilt, left/right arm raise, chest UVs).
{
    const yolo = new Float32Array(56 * ANCHORS);
    // Person 0: facing front, leaning slightly left (+roll), head tilted left, left arm horizontal (+X), right arm down
    putAnchor(yolo, 10, 160, 160, 110, 200, 0.92, {
        0: [160, 92, 0.95],    // nose
        1: [168, 84, 0.90],    // lEye (+X in image, higher -> tilted left)
        2: [152, 92, 0.90],    // rEye
        5: [174, 120, 0.95],   // lSh (+X in image when facing viewer)
        6: [142, 120, 0.95],   // rSh (-X)
        7: [204, 120, 0.90],   // lEl horizontal right (+X)
        9: [232, 120, 0.90],   // lWr horizontal right (+X)
        8: [138, 156, 0.90],   // rEl hanging down
        10: [136, 186, 0.90],  // rWr hanging down
        11: [176, 190, 0.95],  // lHip (right of shMid -> spine tilts viewer's left -> roll > 0)
        12: [152, 190, 0.95],  // rHip
    });
    // Person 1: facing away (back view: lSh < rSh, low face confidence, right arm raised overhead)
    putAnchor(yolo, 20, 60, 160, 60, 200, 0.85, {
        0: [60, 95, 0.05],     // nose not visible
        5: [46, 120, 0.90],    // lSh on image left (back turned)
        6: [74, 120, 0.90],    // rSh on image right (back turned)
        8: [84, 92, 0.90],     // rEl overhead
        10: [86, 70, 0.90],    // rWr overhead
        11: [49, 190, 0.90],   // lHip
        12: [71, 190, 0.90],   // rHip
    });

    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    // Person 0: torsoRoll > 0, headRoll > 0, facingYaw near 0, leftUpper/Forearm near pi/2, rightArm resting low
    assert.ok(detected[5] > 0.05 && detected[5] < 0.30, `expected +torsoRoll, got ${detected[5]}`);
    assert.ok(detected[6] > 0.15, `expected +headRoll, got ${detected[6]}`);
    assert.ok(Math.abs(detected[7]) < 0.45, `expected front yaw near 0, got ${detected[7]}`);
    assert.ok(Math.abs(detected[8] - Math.PI / 2) < 0.15, `expected leftArm ~1.57, got ${detected[8]}`);
    assert.ok(detected[9] >= 0.149 && detected[9] < 0.40, `expected rightArm low, got ${detected[9]}`);
    assert.ok(Math.abs(detected[10] - Math.PI / 2) < 0.15, `expected leftForearm ~1.57, got ${detected[10]}`);

    // Stereo UV points lie inside chest (~x=253..263, y=214..242 in 512px space)
    assert.ok(uv[0] > 240 && uv[0] < 275 && uv[1] > 195 && uv[1] < 255);

    // Person 1 (slot 1 -> detected offset 16): back-facing (~pi) + rightArm & rightForearm raised high (> 2.2 rad)
    assert.ok(Math.abs(detected[23]) > 2.3, `expected back yaw near pi, got ${detected[23]}`);
    assert.ok(detected[25] > 2.2, `expected rightArm overhead, got ${detected[25]}`);
    assert.ok(detected[27] > 2.2, `expected rightForearm overhead, got ${detected[27]}`);
}

// Test 4: Bent-elbow wave in front of chest (inward wrist + low elbow) and low-confidence arm (c = 0.25).
{
    const yolo = new Float32Array(56 * ANCHORS);
    putAnchor(yolo, 15, 160, 160, 100, 200, 0.90, {
        0: [160, 92, 0.90],
        5: [176, 120, 0.85],   // lSh
        6: [144, 120, 0.85],   // rSh
        7: [182, 148, 0.25],   // lEl still below shoulder, low confidence 0.25
        9: [166, 98, 0.25],    // lWr raised in front/inward above shoulder, low confidence 0.25
        11: [172, 190, 0.85],
        12: [148, 190, 0.85],
    });
    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });
    assert.ok(detected[8] < 0.45, `expected relaxed upper arm, got ${detected[8]}`);
    assert.ok(detected[10] > 1.8, `expected inward bent-forearm wave > 1.8 rad even at c=0.25, got ${detected[10]}`);
}

// Test 5: 360-degree orientation (right profile, left profile, and back-view with front-biased shoulders).
{
    const yolo = new Float32Array(56 * ANCHORS);
    // Person 0: Right profile with far (left) shoulder occluded, nose to the right of right ear
    putAnchor(yolo, 10, 160, 160, 70, 200, 0.90, {
        0: [176, 92, 0.70],    // nose (+X relative to rEar)
        4: [158, 92, 0.75],    // rEar visible
        5: [160, 122, 0.08],   // lSh occluded
        6: [160, 122, 0.90],   // rSh visible
        11: [160, 190, 0.10],  // lHip occluded
        12: [160, 190, 0.85],  // rHip visible
    });
    // Person 1: Left profile with far (right) shoulder occluded, nose to the left of left ear
    putAnchor(yolo, 20, 60, 160, 70, 200, 0.88, {
        0: [44, 92, 0.70],     // nose (-X relative to lEar)
        3: [62, 92, 0.75],     // lEar visible
        5: [60, 122, 0.90],    // lSh visible
        6: [60, 122, 0.08],    // rSh occluded
        11: [60, 190, 0.85],   // lHip visible
        12: [60, 190, 0.10],   // rHip occluded
    });
    // Person 2: Back view where YOLO keeps front-biased lSh.x > rSh.x, but nose & eyes < 0.18 and shMidY > 45
    putAnchor(yolo, 30, 260, 160, 90, 200, 0.86, {
        0: [260, 95, 0.05],
        1: [264, 92, 0.06],
        2: [256, 92, 0.06],
        5: [272, 122, 0.90],   // lSh > rSh even though facing away
        6: [248, 122, 0.90],
        11: [270, 190, 0.85],
        12: [250, 190, 0.85],
    });
    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });
    assert.ok(detected[7] > 1.1, `expected right profile yaw > 1.1 rad, got ${detected[7]}`);
    assert.ok(detected[23] < -1.1, `expected left profile yaw < -1.1 rad, got ${detected[23]}`);
    assert.ok(Math.abs(detected[39]) > 2.2, `expected back view yaw > 2.2 rad, got ${detected[39]}`);
}

// Test 6: Joint-aligned rig origin & scale + lower-body thigh/shin angles.
{
    const yolo = new Float32Array(56 * ANCHORS);
    putAnchor(yolo, 10, 160, 100, 180, 140, 0.93, {
        0: [160, 74, 0.95],
        1: [172, 60, 0.92],
        2: [148, 60, 0.92],
        5: [220, 125, 0.96],
        6: [100, 125, 0.96],
    });
    // Person 1: Full-body pose with wide left-thigh / bent shin stance
    putAnchor(yolo, 20, 260, 185, 80, 230, 0.91, {
        0: [260, 42, 0.95],
        1: [266, 36, 0.90],
        2: [254, 36, 0.90],
        5: [285, 80, 0.96],
        6: [235, 80, 0.96],
        11: [280, 195, 0.95],
        12: [240, 195, 0.95],
        13: [298, 245, 0.94],  // lKnee outward (+X)
        14: [232, 245, 0.94],  // rKnee
        15: [296, 290, 0.92],  // lAnk
        16: [230, 290, 0.92],  // rAnk
    });
    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    const p0Cy = detected[2], p0W = detected[3], p0H = detected[4];
    const p0PxPerY = (p0H * 1.12) / 1.80;
    const p0PxPerX = (p0W * 1.18) / 0.88;
    const p0ShY = p0Cy - 0.44 * p0PxPerY;
    assert.ok(p0H > 500, `expected close-up outH512 > 500, got ${p0H}`);
    assert.ok(Math.abs(p0PxPerX - p0PxPerY) < 1e-4, `expected isotropic scale pxPerX==pxPerY, got ${p0PxPerX} vs ${p0PxPerY}`);
    assert.ok(p0Cy > 240, `expected outCy512 below shoulders (200), got ${p0Cy}`);
    assert.ok(Math.abs(p0ShY - 200) < 2.0, `expected shoulder Y near 200, got ${p0ShY}`);
    assert.ok(0.445 * p0PxPerX > 95, `expected body half-width to cover shoulders (> 95px), got ${0.445 * p0PxPerX}`);

    // Person 1 (slot 1 -> offset 16)
    const p1Cy = detected[18], p1W = detected[19], p1H = detected[20];
    const p1PxPerY = (p1H * 1.12) / 1.80;
    const p1PxPerX = (p1W * 1.18) / 0.88;
    const p1ShY = p1Cy - 0.44 * p1PxPerY;
    const p1FeetY = p1Cy + 0.90 * p1PxPerY;
    assert.ok(Math.abs(p1PxPerX - p1PxPerY) < 1e-4, `expected isotropic full-body scale, got ${p1PxPerX} vs ${p1PxPerY}`);
    assert.ok(Math.abs(p1ShY - 128) < 2.0, `expected full-body shoulder Y near 128, got ${p1ShY}`);
    assert.ok(p1FeetY > 464, `expected full-body feet Y (> 464) to cover ankle Y 464, got ${p1FeetY}`);
    assert.ok(detected[28] > 0.25, `expected outward leftThigh angle > 0.25, got ${detected[28]}`);
    assert.ok(Math.abs(detected[30]) < 0.20, `expected vertical leftShin angle near 0, got ${detected[30]}`);
}

// Test 7: Partial-body / single-shoulder cropping, clipped ankle rejection, and square bbox fallback remain strictly isotropic.
{
    const yolo = new Float32Array(56 * ANCHORS);
    // Person 0: Right shoulder occluded at right frame edge, only lSh + nose + lHip inside frame.
    putAnchor(yolo, 10, 290, 170, 56, 190, 0.92, {
        0: [286, 52, 0.85],    // nose x = 457.6 in 512px
        5: [302, 90, 0.90],    // lSh inside frame (y=144)
        6: [318, 90, 0.05],    // rSh clipped/occluded at edge
        11: [300, 185, 0.88],  // lHip inside frame (y=296) -> (296-144)/0.58 = 262.07 px/m
    });
    // Person 1: Ankle clipped at bottom edge (y=318 -> 508.8 > 502) should be rejected by kpInside in favor of hips (y=195).
    putAnchor(yolo, 20, 160, 195, 80, 240, 0.90, {
        0: [160, 42, 0.95],
        5: [185, 80, 0.95],    // shY = 128
        6: [135, 80, 0.95],
        11: [180, 195, 0.95],  // hipY = 312 -> (312-128)/0.58 = 317.24 px/m
        12: [140, 195, 0.95],
        15: [180, 318, 0.90],  // lAnk clipped near bottom edge (y=508.8 >= 502)
        16: [140, 318, 0.90],  // rAnk clipped near bottom edge
    });
    // Person 2: Square chest-up bbox with all keypoints missing/low-conf -> still strictly isotropic.
    putAnchor(yolo, 30, 80, 160, 100, 100, 0.88, {});

    // Person 3: Same as Person 1 without ankles, plus ankle crossing bottom fade zone (495 -> 480 -> 465) for continuity check.
    putAnchor(yolo, 40, 260, 195, 80, 240, 0.85, {
        0: [260, 42, 0.95],
        5: [285, 80, 0.95],
        6: [235, 80, 0.95],
        11: [280, 195, 0.95],
        12: [240, 195, 0.95],
    });

    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    // Person 0: isotropic single-shoulder soft-blended scale
    const p0Cx = detected[1], p0W = detected[3], p0H = detected[4];
    const p0Sx = (p0W * 1.18) / 0.88;
    const p0Sy = (p0H * 1.12) / 1.80;
    assert.ok(Math.abs(p0Sx - p0Sy) < 1e-4, `expected isotropic single-shoulder scale, got ${p0Sx} vs ${p0Sy}`);
    assert.ok(p0H > 430 && p0H < 560, `expected soft-blended height ~500, got ${p0H}`);
    assert.ok(Math.abs(p0Cx - 286 * 1.6) < 40, `expected single-shoulder cx anchored near nose.x (457.6), got ${p0Cx}`);

    // Person 1 (slot 1 -> offset 16) vs Person 3 (slot 3 -> offset 48): clipped ankle (y=508.8) has weight 0 -> exact match!
    const p1W = detected[19], p1H = detected[20], p3H = detected[52];
    const p1Sx = (p1W * 1.18) / 0.88;
    const p1Sy = (p1H * 1.12) / 1.80;
    assert.ok(Math.abs(p1Sx - p1Sy) < 1e-4, `expected isotropic clipped-ankle fallback, got ${p1Sx} vs ${p1Sy}`);
    assert.ok(Math.abs(p1H - p3H) < 1e-3, `expected clipped ankle weight=0 match without-ankle height (${p3H} vs ${p1H})`);

    // Person 2 (slot 2 -> offset 32): pure square bbox still yields isotropic sx == sy
    const p2W = detected[35], p2H = detected[36];
    const p2Sx = (p2W * 1.18) / 0.88;
    const p2Sy = (p2H * 1.12) / 1.80;
    assert.ok(Math.abs(p2Sx - p2Sy) < 1e-4, `expected isotropic pure-bbox fallback, got ${p2Sx} vs ${p2Sy}`);

    // Continuity check across bottom edge fade zone (ankle moving smoothly 500 -> 490 -> 480 -> 465 in 512px space)
    const heights = [312.5, 306.25, 300.0, 290.625].map((ank320) => {
        const y2 = new Float32Array(56 * ANCHORS);
        putAnchor(y2, 10, 160, 195, 80, 240, 0.92, {
            0: [160, 42, 0.95],
            5: [185, 80, 0.95],
            6: [135, 80, 0.95],
            11: [180, 195, 0.95],
            12: [140, 195, 0.95],
            15: [180, ank320, 0.90],
            16: [140, ank320, 0.90],
        });
        const d2 = new Float32Array(128);
        vm.runInNewContext(decodeAndSample, { yolo: y2, uv: new Float32Array(80), detected: d2 });
        return d2[4];
    });
    for (let k = 1; k < heights.length; k++) {
        assert.ok(Math.abs(heights[k] - heights[k - 1]) < 45, `expected smooth fade transition across edge, got ${heights}`);
    }
}

// Test 8: Signed inward forearm angle and torsoRoll compensation on limbs.
{
    const yolo = new Float32Array(56 * ANCHORS);
    // Person leaning viewer's right (shMidX=176 > hipMidX=160 -> torsoRoll < -0.15):
    // left forearm bent inward across belly, right arm and both legs hanging straight down in screen space.
    putAnchor(yolo, 10, 160, 160, 110, 220, 0.93, {
        0: [176, 65, 0.95],     // nose
        1: [184, 58, 0.90],     // lEye
        2: [168, 58, 0.90],     // rEye
        5: [196, 100, 0.95],    // lSh (+X, tilted right)
        6: [156, 100, 0.95],    // rSh
        7: [198, 148, 0.90],    // lEl nearly straight down (slightly +X)
        9: [172, 178, 0.90],    // lWr bent inward (-X) across belly
        8: [156, 148, 0.90],    // rEl straight down (dx=0)
        10: [156, 184, 0.90],   // rWr straight down (dx=0)
        11: [178, 190, 0.95],   // lHip (hipMidX = 160 vs shMidX = 176 -> torsoRoll < 0)
        12: [142, 190, 0.95],   // rHip
        13: [178, 240, 0.92],   // lKnee straight down (dx=0)
        14: [142, 240, 0.92],   // rKnee straight down (dx=0)
        15: [178, 285, 0.90],   // lAnk straight down (dx=0)
        16: [142, 285, 0.90],   // rAnk straight down (dx=0)
    });
    const uv = new Float32Array(80);
    const detected = new Float32Array(128);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    const torsoRoll = detected[5];
    const lForearm = detected[10];
    const rArm = detected[9];
    const lThigh = detected[12];
    const rThigh = detected[13];
    assert.ok(torsoRoll < -0.15, `expected -torsoRoll < -0.15, got ${torsoRoll}`);
    assert.ok(lForearm < -0.35, `expected inward bent leftForearm < -0.35 rad, got ${lForearm}`);
    assert.ok(Math.abs(rArm - torsoRoll) < 0.05, `expected vertical rightArm to compensate torsoRoll (~${torsoRoll.toFixed(3)}), got ${rArm}`);
    assert.ok(Math.abs(lThigh + torsoRoll) < 0.05, `expected vertical leftThigh to compensate -torsoRoll (~${(-torsoRoll).toFixed(3)}), got ${lThigh}`);
    assert.ok(Math.abs(rThigh - torsoRoll) < 0.05, `expected vertical rightThigh to compensate torsoRoll (~${torsoRoll.toFixed(3)}), got ${rThigh}`);
}

// Test 9: Stereo shoulder-depth yaw fusion pulls monocular yaw toward physical stereo shoulder yaw when depth < 2.5m.
{
    const detected = new Float32Array(128);
    const uv = new Float32Array(80);
    const point = new Float32Array(120);
    const cam = new Float32Array([400, 0, 256, 0, 400, 256, 0, 0, 1]);

    // Monocular facingYawOffset = 0.20, right shoulder closer than left shoulder (rSh.z > lSh.z) -> stereo yaw ~ +pi/4 (0.785)
    detected.set([0.92, 256, 256, 120, 260, 0.0, 0.0, 0.20, 0.45, 0.45, 0.45, 0.45, 0.04, 0.04, 0.04, 0.04], 0);
    uv.set([256, 232, 246, 232, 266, 232, 286, 200, 226, 200], 0);
    point.set([0.0, 0.0, -1.80, -0.04, 0.0, -1.80, 0.04, 0.0, -1.80, 0.14, 0.10, -1.94, -0.14, 0.10, -1.66], 0);

    const result = new Float32Array(138);
    const roi_affine = new Float32Array(6);
    const roi_meta = new Float32Array(4);
    const person_roi = new Float32Array(32);
    person_roi.set([256, 256, 100, 200], 0);
    vm.runInNewContext(projectDepth, { point, detected, uv, cam, result, roi_affine, roi_meta, person_roi });
    assert.ok(result[8] > 0.35 && result[8] < 0.78, `expected stereo shoulder yaw pull above 0.35, got ${result[8]}`);
}

// Test 10: BlazePose 3D pose3d.json decode, coordinate flip (Y-up, +Z toward camera), confidence gate, and dual-pipeline manifest consistency.
{
    assert.deepEqual(manifest.pipelines.map(p => p.id), ["inference", "pose3d"]);
    for (const sharedName of ["vst_left", "pose3d_affine", "pose3d_meta"]) {
        assert.equal(graph.tensors[sharedName].is_placeholder, true);
        assert.equal(pose3dGraph.tensors[sharedName].is_placeholder, true);
        assert.deepEqual(graph.tensors[sharedName].dimensions, pose3dGraph.tensors[sharedName].dimensions);
    }

    const lm2d = new Float32Array(195);
    const conf = new Float32Array([0.92]);
    const w3d = new Float32Array(117);
    const meta = new Float32Array([2, 256, 256, 320]);
    const out = new Float32Array(57);
    // Hips (23, 24) at (0.1, 0, 0) & (-0.1, 0, 0); Shoulders (11, 12) at y=-0.52 (Y-down -> +0.52 Y-up) and tilted slightly forward (wz=-0.10 -> +0.10 Z)
    w3d.set([0.1, 0, 0], 23 * 3);
    w3d.set([-0.1, 0, 0], 24 * 3);
    w3d.set([0.2, -0.52, -0.10], 11 * 3);
    w3d.set([-0.2, -0.52, -0.10], 12 * 3);
    w3d.set([0.08, -0.72, -0.22], 0 * 3); // Nose forward + slightly to viewer right (+X)
    for (const mp of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
        lm2d[mp * 5 + 3] = 2.0;
        lm2d[mp * 5 + 4] = 2.0;
    }
    vm.runInNewContext(decodePose3d, { lm2d, conf, w3d, meta, out });
    assert.equal(out[0], 2);
    assert.ok(out[2] > 0.10, `expected forward torsoPitch > 0.10, got ${out[2]}`);
    assert.ok(out[3] > 0.25, `expected positive headYaw when nose shifts +X, got ${out[3]}`);
    // LSh joint (index 1 -> offset 5 + 4 = 9): y=+0.52, z=+0.10
    assert.ok(Math.abs(out[10] - 0.52) < 1e-4);
    assert.ok(Math.abs(out[11] - 0.10) < 1e-4);
    assert.ok(out[12] > 0.85);

    // Low confidence rejects cleanly
    conf[0] = 0.15;
    vm.runInNewContext(decodePose3d, { lm2d, conf, w3d, meta, out });
    assert.equal(out[0], -1);
}

// Guard: SecureMR Operator_JSScripting treats uninitialized `var foo;` as tensor bindings.
for (const [label, g] of [["inference.json", graph], ["pose3d.json", pose3dGraph]]) {
    for (const op of g.operators) {
        if (op.type !== "XR_SECURE_MR_OPERATOR_TYPE_JAVASCRIPT_PICO") continue;
        const declaredTensors = new Set([
            ...(op.inputs || []).map((t) => t.name),
            ...(op.outputs || []).map((t) => t.name),
        ]);
        for (const line of op.attrs[0].split("\n")) {
            const m = line.match(/^\s*var\s+([^=;]+);/);
            if (m) {
                for (const ident of m[1].split(",").map((s) => s.trim())) {
                    assert.ok(declaredTensors.has(ident), `${label}: Uninitialized JS var "${ident}" is not a declared tensor binding`);
                }
            }
        }
    }
}

console.log("5-point YOLO-pose decode, stereo yaw fusion, pose3d decode, NMS, and median depth passed.");
