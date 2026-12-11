const assert = require("node:assert/strict");
const vm = require("node:vm");
const graph = require("../app/src/main/assets/SpatialML/banana/pipeline/inference.json");
const [sample, pack] = graph.operators.filter(op => op.type.includes("JAVASCRIPT")).map(op => op.attrs[0]);

const scores = new Float32Array(896);
const coords = new Float32Array(896 * 12);
scores[0] = 2;
// Place the torso near center with a vertical hip-to-upper-body axis.
coords.set([60, 60, 20, 20, 60, 72, 60, 40]);
const uv = new Float32Array(30);
const detected = new Float32Array(3);
vm.runInNewContext(sample, { scores, coords, uv, detected });
assert.deepEqual([...detected], [2, 0, 0]);
assert.equal(new Set(Array.from({ length: 5 }, (_, i) => `${uv[i * 2]},${uv[i * 2 + 1]}`)).size, 5);

function surface(centerOffset, tilt = 0) {
    return [[0, 0], [-.13, 0], [0, .16], [.13, 0], [0, -.16]]
        .flatMap(([x, y], i) => [x, y, -2 + tilt * (x + y) + (i === 0 ? centerOffset : 0)]);
}

function check(rows, expected, confidence = [2, 2, 2]) {
    const result = new Float32Array(14);
    vm.runInNewContext(pack, { point: rows.flat(), detected: confidence, result });
    assert.deepEqual([result[0], result[4], result[8], result[12], result[13]], expected);
}

// Flat and tilted screens reject; a consistent protrusion passes.
check([surface(0), surface(0, .55), surface(.11, .30)], [0, 0, 2, 3, 3]);
const missing = surface(.11);
missing[5] = 0;
const backgroundEdge = surface(.11);
backgroundEdge[5] = -3;
const degenerate = Array.from({ length: 5 }, () => [0, 0, -2]).flat();
check([missing, backgroundEdge, degenerate], [0, 0, 0, 3, 3]);
check([surface(.11), surface(.11), surface(.11)], [2, 0, 0, 1, 1], [2, 0, 0]);
check([Array(15).fill(0), surface(0), surface(.11)], [0, 0, 2, 3, 2]);
console.log("Geometry scripts: sampling, plane rejection, relief, missing depth, and slot isolation passed.");
