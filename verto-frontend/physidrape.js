import * as THREE from 'three';

// Garment parameters: front + back + sides wrap around body
export const GARMENT_PARAMS = {
    shirt: {
        cols: 16, rows: 20, width: 0.48, height: 0.65,
        depth: 0.22, shoulderY: 1.45, hipY: 0.82,
        stretch: 0.95, shear: 0.80, bend: 0.03, damping: 0.02,
        label: 'Shirt'
    },
    dress: {
        cols: 16, rows: 30, width: 0.52, height: 1.10,
        depth: 0.22, shoulderY: 1.45, hipY: 0.35,
        stretch: 0.90, shear: 0.70, bend: 0.01, damping: 0.01,
        label: 'Dress'
    },
    jacket: {
        cols: 16, rows: 20, width: 0.54, height: 0.68,
        depth: 0.24, shoulderY: 1.45, hipY: 0.80,
        stretch: 0.99, shear: 0.98, bend: 0.12, damping: 0.08,
        label: 'Jacket'
    }
};

export class PhysiDrape {
    constructor() {
        this.particles = [];
        this.constraints = [];
        this.dt = 1 / 60;
        this.iterations = 6;
        this.params = null;
        this.colliders = this._defaultColliders();
    }

    _defaultColliders() {
        return [
            { cx: 0,    cy: 1.20, cz: 0,   r: 0.20 }, // torso upper
            { cx: 0,    cy: 0.95, cz: 0,   r: 0.19 }, // torso mid
            { cx: 0,    cy: 0.72, cz: 0,   r: 0.18 }, // torso lower
            { cx: 0,    cy: 1.55, cz: 0,   r: 0.11 }, // neck/chest
            { cx:-0.22, cy: 1.10, cz: 0,   r: 0.09 }, // left shoulder
            { cx: 0.22, cy: 1.10, cz: 0,   r: 0.09 }, // right shoulder
            { cx:-0.22, cy: 0.85, cz: 0,   r: 0.08 }, // left arm upper
            { cx: 0.22, cy: 0.85, cz: 0,   r: 0.08 }, // right arm upper
            { cx:-0.12, cy: 0.45, cz: 0,   r: 0.10 }, // left hip
            { cx: 0.12, cy: 0.45, cz: 0,   r: 0.10 }, // right hip
        ];
    }

    updateCollidersFromBeta(heightCm, shoulderCm) {
        const h = heightCm / 100;
        const sw = (shoulderCm / 100) / 2;
        const tr = 0.13 + (shoulderCm - 40) / 400;
        this.colliders = [
            { cx: 0,   cy: h*0.72, cz: 0, r: tr },
            { cx: 0,   cy: h*0.60, cz: 0, r: tr*0.98 },
            { cx: 0,   cy: h*0.48, cz: 0, r: tr*0.95 },
            { cx: 0,   cy: h*0.85, cz: 0, r: tr*0.70 },
            { cx:-sw,  cy: h*0.72, cz: 0, r: 0.07 },
            { cx: sw,  cy: h*0.72, cz: 0, r: 0.07 },
            { cx:-sw,  cy: h*0.58, cz: 0, r: 0.06 },
            { cx: sw,  cy: h*0.58, cz: 0, r: 0.06 },
            { cx:-0.10,cy: h*0.30, cz: 0, r: 0.09 },
            { cx: 0.10,cy: h*0.30, cz: 0, r: 0.09 },
        ];
    }

    initGarment(type = 'shirt') {
        this.params = GARMENT_PARAMS[type];
        this.particles = [];
        this.constraints = [];
        this._buildTube(this.params);
    }

    initGarmentOnAvatar(type, anchors) {
        // Override the hardcoded shoulderY/hipY with avatar-scaled values
        const base = GARMENT_PARAMS[type];
        const overridden = {
            ...base,
            shoulderY: anchors.shoulderY,
            hipY:      anchors.hipY,
            width:     anchors.width,
            depth:     anchors.depth,
            height:    anchors.shoulderY - anchors.hipY
        };
        this.params = overridden;
        this.particles = [];
        this.constraints = [];
        this._buildTube(overridden);
    }

    _buildTube(params) {
        const { cols, rows, width, height, depth, shoulderY, hipY } = params;

        // Build tube: front panel (z=+depth/2) + back panel (z=-depth/2)
        // Total particles = cols * rows * 2
        // Front panel index: row*cols + col
        // Back panel index:  (rows*cols) + row*cols + col

        const frontOffset = 0;
        const backOffset = rows * cols;

        // Create front particles
        for (let row = 0; row < rows; row++) {
            for (let col = 0; col < cols; col++) {
                const x = (col / (cols-1) - 0.5) * width;
                const y = shoulderY - (row / (rows-1)) * height;
                this.particles.push({
                    x, y, z: depth / 2,
                    px: x, py: y, pz: depth / 2,
                    vx: 0, vy: 0, vz: 0,
                    invMass: 1.0,
                    // Pin top row to shoulders
                    pinned: row === 0
                });
            }
        }

        // Create back particles (mirror of front)
        for (let row = 0; row < rows; row++) {
            for (let col = 0; col < cols; col++) {
                const x = (col / (cols-1) - 0.5) * width;
                const y = shoulderY - (row / (rows-1)) * height;
                this.particles.push({
                    x, y, z: -depth / 2,
                    px: x, py: y, pz: -depth / 2,
                    vx: 0, vy: 0, vz: 0,
                    invMass: 1.0,
                    pinned: row === 0
                });
            }
        }

        this._buildConstraints(rows, cols, frontOffset, backOffset);
    }

    _buildConstraints(rows, cols, frontOffset, backOffset) {
        const p = this.params;
        const add = (i, j, stiffness) => {
            const pi = this.particles[i];
            const pj = this.particles[j];
            const dx = pi.x - pj.x;
            const dy = pi.y - pj.y;
            const dz = pi.z - pj.z;
            const restLen = Math.sqrt(dx*dx + dy*dy + dz*dz);
            if (restLen > 0.001) {
                this.constraints.push({ i, j, restLen, stiffness });
            }
        };

        // Structural constraints for both panels
        for (const offset of [frontOffset, backOffset]) {
            for (let row = 0; row < rows; row++) {
                for (let col = 0; col < cols; col++) {
                    const idx = offset + row * cols + col;
                    if (col < cols-1) add(idx, idx+1, p.stretch);         // horizontal
                    if (row < rows-1) add(idx, idx+cols, p.stretch);      // vertical
                    if (col < cols-1 && row < rows-1) {
                        add(idx, idx+cols+1, p.shear);                    // diagonal
                        add(idx+1, idx+cols, p.shear);                    // diagonal
                    }
                    if (col < cols-2) add(idx, idx+2, p.bend);            // bend horiz
                    if (row < rows-2) add(idx, idx+cols*2, p.bend);       // bend vert
                }
            }
        }

        // Side seam constraints — connect left and right edges of front to back
        for (let row = 0; row < rows; row++) {
            // Left seam: front col 0 ↔ back col 0
            add(
                frontOffset + row * cols,
                backOffset  + row * cols,
                p.stretch
            );
            // Right seam: front col (cols-1) ↔ back col (cols-1)
            add(
                frontOffset + row * cols + (cols-1),
                backOffset  + row * cols + (cols-1),
                p.stretch
            );
        }
    }

    step(targetAvatar) {
        const { dt, iterations, params } = this;
        const damping = params ? params.damping : 0.02;

        // Pre-compute world coordinates of colliders to prevent GC overhead
        const worldColliders = [];
        const hasAvatar = !!targetAvatar;
        const pos = hasAvatar ? targetAvatar.position : { x: 0, y: 0, z: 0 };
        const quat = hasAvatar ? targetAvatar.quaternion : null;

        for (const c of this.colliders) {
            if (hasAvatar) {
                const v = new THREE.Vector3(c.cx, c.cy, c.cz);
                v.applyQuaternion(quat);
                v.add(pos);
                worldColliders.push({ cx: v.x, cy: v.y, cz: v.z, r: c.r });
            } else {
                worldColliders.push({ cx: c.cx, cy: c.cy, cz: c.cz, r: c.r });
            }
        }

        // 1. Predict
        for (const p of this.particles) {
            if (p.pinned) continue;
            p.px = p.x; p.py = p.y; p.pz = p.z;
            p.vy += -9.8 * dt;
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.z += p.vz * dt;
        }

        // 2. Solve constraints + collisions
        for (let iter = 0; iter < iterations; iter++) {
            this._solveConstraints();
            this._solveCollisions(worldColliders);
        }

        // 3. Update velocity
        for (const p of this.particles) {
            if (p.pinned) continue;
            p.vx = (p.x - p.px) / dt * (1 - damping);
            p.vy = (p.y - p.py) / dt * (1 - damping);
            p.vz = (p.z - p.pz) / dt * (1 - damping);
        }
    }

    _solveConstraints() {
        for (const c of this.constraints) {
            const a = this.particles[c.i];
            const b = this.particles[c.j];
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const dz = b.z - a.z;
            const dist = Math.sqrt(dx*dx + dy*dy + dz*dz) || 0.0001;
            const diff = (dist - c.restLen) / dist * c.stiffness * 0.5;
            if (!a.pinned) { a.x += dx*diff; a.y += dy*diff; a.z += dz*diff; }
            if (!b.pinned) { b.x -= dx*diff; b.y -= dy*diff; b.z -= dz*diff; }
        }
    }

    _solveCollisions(worldColliders) {
        for (const p of this.particles) {
            if (p.pinned) continue;
            // Floor
            if (p.y < 0.02) p.y = 0.02;
            // Sphere colliders
            for (const c of worldColliders) {
                const dx = p.x - c.cx;
                const dy = p.y - c.cy;
                const dz = p.z - c.cz;
                const dist = Math.sqrt(dx*dx + dy*dy + dz*dz) || 0.0001;
                if (dist < c.r) {
                    const push = (c.r - dist) / dist;
                    p.x += dx * push;
                    p.y += dy * push;
                    p.z += dz * push;
                }
            }
        }
    }

    toGeometry() {
        if (this.particles.length === 0) return null;

        const p = this.params;
        const { cols, rows } = p;
        const totalParticles = this.particles.length;
        const positions = new Float32Array(totalParticles * 3);
        const uvs = new Float32Array(totalParticles * 2);
        const indices = [];

        // Upload particle positions and UV coordinates
        const frontOffset = 0;
        const backOffset = rows * cols;

        for (let i = 0; i < totalParticles; i++) {
            positions[i*3]   = this.particles[i].x;
            positions[i*3+1] = this.particles[i].y;
            positions[i*3+2] = this.particles[i].z;

            const isBack = i >= backOffset;
            const idx = isBack ? i - backOffset : i;
            const r = Math.floor(idx / cols);
            const c = idx % cols;
            uvs[i * 2] = c / (cols - 1);
            uvs[i * 2 + 1] = 1.0 - (r / (rows - 1));
        }

        // Front panel faces (counter-clockwise)
        for (let row = 0; row < rows-1; row++) {
            for (let col = 0; col < cols-1; col++) {
                const a = frontOffset + row*cols + col;
                const b = frontOffset + row*cols + col + 1;
                const c = frontOffset + (row+1)*cols + col;
                const d = frontOffset + (row+1)*cols + col + 1;
                indices.push(a, b, c);
                indices.push(b, d, c);
            }
        }

        // Back panel faces (reversed winding so normals face out)
        for (let row = 0; row < rows-1; row++) {
            for (let col = 0; col < cols-1; col++) {
                const a = backOffset + row*cols + col;
                const b = backOffset + row*cols + col + 1;
                const c = backOffset + (row+1)*cols + col;
                const d = backOffset + (row+1)*cols + col + 1;
                indices.push(a, c, b);
                indices.push(b, c, d);
            }
        }

        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
        geometry.setIndex(indices);
        geometry.computeVertexNormals();

        return geometry;
    }

    updateGeometry(geometry) {
        if (!geometry) return;
        const pos = geometry.attributes.position.array;
        for (let i = 0; i < this.particles.length; i++) {
            pos[i*3]   = this.particles[i].x;
            pos[i*3+1] = this.particles[i].y;
            pos[i*3+2] = this.particles[i].z;
        }
        geometry.attributes.position.needsUpdate = true;
        geometry.computeVertexNormals();
    }
}
