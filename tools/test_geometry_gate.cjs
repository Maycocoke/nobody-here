const assert = require("node:assert/strict");
const vm = require("node:vm");
const graph = require("../app/src/main/assets/SpatialML/banana/pipeline/inference.json");
const [decodeAndSample, projectDepth] = graph.operators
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
    putAnchor(yolo, 201, 200, 160, 40, 140, 0.34);
    putAnchor(yolo, 300, 2, 160, 60, 160, 0.96);

    const uv = new Float32Array(48);
    const detected = new Float32Array(80);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    assert.ok(Math.abs(detected[0] - 0.96) < 1e-5);
    assert.ok(Math.abs(detected[10] - 0.90) < 1e-5);
    assert.ok(Math.abs(detected[70] - 0.60) < 1e-5);
    for (let p = 0; p < 3; p++) {
        assert.ok(uv[p * 2] >= 1 && uv[p * 2] <= 510);
        assert.ok(uv[p * 2 + 1] >= 1 && uv[p * 2 + 1] <= 510);
    }
}

// Test 2: 3-point median depth, metric width/height, Y-up negation, partial missing depth, and 90-float pose passthrough.
{
    const detected = new Float32Array(80);
    const uv = new Float32Array(48);
    const point = new Float32Array(72);
    const cam = new Float32Array([400, 0, 256, 0, 400, 256, 0, 0, 1]);

    // Slot 0: centered at (256, 256), bbox 100x200 in 512px space + pose angles
    detected.set([0.88, 256, 256, 100, 200, 0.22, -0.15, 0.40, 1.50, 0.30], 0);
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

    // Slot 1: 1 missing point, 1 background point (-5.0), 1 valid torso point (-2.0) -> closer middle (-2.0) wins
    detected.set([0.65, 128, 256, 80, 180, 0, 0, 0, 0.25, 0.25], 10);
    uv.set([128, 256, 120, 256, 136, 256], 6);
    point.set([-0.6, 0.0, -2.0], 9);
    point.set([-1.5, 0.0, -5.0], 12);

    // Slot 2: detected candidate with all 3 depth points missing
    detected.set([0.50, 384, 256, 80, 180, 0, 0, 0, 0.25, 0.25], 20);
    uv.set([384, 256, 376, 256, 392, 256], 12);

    const result = new Float32Array(90);
    vm.runInNewContext(projectDepth, { point, detected, uv, cam, result });

    assert.equal(result[88], 3);
    assert.equal(result[89], 2);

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

    // Slot 1: closer point -2.0 chosen over -5.0
    assert.ok(Math.abs(result[11] - 0.65) < 1e-5);
    assert.ok(Math.abs(result[14] - (-2.0)) < 1e-4);

    // Slot 2 zeroed
    assert.equal(result[22], 0);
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

    const uv = new Float32Array(48);
    const detected = new Float32Array(80);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    // Person 0: torsoRoll > 0, headRoll > 0, facingYaw near 0, leftArm near pi/2, rightArm resting low
    assert.ok(detected[5] > 0.05 && detected[5] < 0.30, `expected +torsoRoll, got ${detected[5]}`);
    assert.ok(detected[6] > 0.15, `expected +headRoll, got ${detected[6]}`);
    assert.ok(Math.abs(detected[7]) < 0.45, `expected front yaw near 0, got ${detected[7]}`);
    assert.ok(Math.abs(detected[8] - Math.PI / 2) < 0.15, `expected leftArm ~1.57, got ${detected[8]}`);
    assert.ok(detected[9] >= 0.219 && detected[9] < 0.40, `expected rightArm low, got ${detected[9]}`);

    // Stereo UV points lie inside chest (~x=253..263, y=214..242 in 512px space)
    assert.ok(uv[0] > 240 && uv[0] < 275 && uv[1] > 195 && uv[1] < 255);

    // Person 1 (slot 1 -> detected offset 10): back-facing (~pi) + rightArm raised high (> 2.2 rad)
    assert.ok(Math.abs(detected[17]) > 2.3, `expected back yaw near pi, got ${detected[17]}`);
    assert.ok(detected[19] > 2.2, `expected rightArm overhead, got ${detected[19]}`);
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
    const uv = new Float32Array(48);
    const detected = new Float32Array(80);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });
    assert.ok(detected[8] > 1.8, `expected inward bent-arm wave > 1.8 rad even at c=0.25, got ${detected[8]}`);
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
    const uv = new Float32Array(48);
    const detected = new Float32Array(80);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });
    assert.ok(detected[7] > 1.1, `expected right profile yaw > 1.1 rad, got ${detected[7]}`);
    assert.ok(detected[17] < -1.1, `expected left profile yaw < -1.1 rad, got ${detected[17]}`);
    assert.ok(Math.abs(detected[27]) > 2.2, `expected back view yaw > 2.2 rad, got ${detected[27]}`);
}

// Test 6: Joint-aligned rig origin & scale (partial upper-body close-up + full-body shoulder/ankle alignment).
{
    const yolo = new Float32Array(56 * ANCHORS);
    // Person 0: Partial upper-body close-up (hips & ankles out of frame; bbox height = 140 in 320px -> 224 in 512px)
    // In 512px: eyeY = 60*1.6 = 96, shY = 125*1.6 = 200 -> headScale = 104 / 0.325 = 320
    // shSpan = 120*1.6 = 192 -> shScale = 192 / 0.72 = 266.7 -> pxPerUnitY ~ 296 -> outH512 ~ 476 > 224!
    putAnchor(yolo, 10, 160, 100, 180, 140, 0.93, {
        0: [160, 74, 0.95],
        1: [172, 60, 0.92],
        2: [148, 60, 0.92],
        5: [220, 125, 0.96],
        6: [100, 125, 0.96],
    });
    // Person 1: Full-body pose (shoulders at y=80*1.6=128, ankles at y=290*1.6=464 -> pxPerUnitY = (464-128)/1.12 = 300)
    putAnchor(yolo, 20, 260, 185, 80, 230, 0.91, {
        0: [260, 42, 0.95],
        1: [266, 36, 0.90],
        2: [254, 36, 0.90],
        5: [285, 80, 0.96],
        6: [235, 80, 0.96],
        11: [280, 195, 0.95],
        12: [240, 195, 0.95],
        15: [275, 290, 0.92],
        16: [245, 290, 0.92],
    });
    const uv = new Float32Array(48);
    const detected = new Float32Array(80);
    vm.runInNewContext(decodeAndSample, { yolo, uv, detected });

    // Person 0: life-size height >> cropped bbox 224px, shoulder Y matches shMidY (200), body width covers full shoulder span
    const p0Cy = detected[2], p0W = detected[3], p0H = detected[4];
    const p0PxPerY = (p0H * 1.12) / 1.80;
    const p0PxPerX = (p0W * 1.18) / 0.88;
    const p0ShY = p0Cy - 0.44 * p0PxPerY;
    assert.ok(p0H > 500, `expected close-up outH512 > 500, got ${p0H}`);
    assert.ok(p0Cy > 240, `expected outCy512 below shoulders (200), got ${p0Cy}`);
    assert.ok(Math.abs(p0ShY - 200) < 2.0, `expected penguin shoulder Y near 200, got ${p0ShY}`);
    assert.ok(0.445 * p0PxPerX > 95, `expected penguin half-width to cover shoulders (> 95px), got ${0.445 * p0PxPerX}`);

    // Person 1: shoulder Y matches 128 and rendered feet (y=+0.90) cover ankle Y (464)
    const p1Cy = detected[12], p1H = detected[14];
    const p1PxPerY = (p1H * 1.12) / 1.80;
    const p1ShY = p1Cy - 0.44 * p1PxPerY;
    const p1FeetY = p1Cy + 0.90 * p1PxPerY;
    assert.ok(Math.abs(p1ShY - 128) < 2.0, `expected full-body shoulder Y near 128, got ${p1ShY}`);
    assert.ok(p1FeetY > 464, `expected full-body feet Y (> 464) to cover ankle Y 464, got ${p1FeetY}`);
}

console.log("3-point YOLO-pose decode, pose angle extraction, NMS, edge clamping, metric projection, and median depth passed.");
