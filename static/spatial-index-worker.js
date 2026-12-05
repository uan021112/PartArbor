self.onmessage = (e) => {
  try {
    const { buildId, positionsBuffer, matrixWorld, targetCells = 80 } = e.data || {};
    const positions = new Float32Array(positionsBuffer);

    const m = matrixWorld || [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ];

    const count = Math.floor(positions.length / 3);
    const world = new Float32Array(count * 3);

    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < count; i += 1) {
      const x = positions[i * 3 + 0];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];

      const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
      const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
      const wz = m[2] * x + m[6] * y + m[10] * z + m[14];

      world[i * 3 + 0] = wx;
      world[i * 3 + 1] = wy;
      world[i * 3 + 2] = wz;

      if (wx < minX) minX = wx;
      if (wy < minY) minY = wy;
      if (wz < minZ) minZ = wz;
      if (wx > maxX) maxX = wx;
      if (wy > maxY) maxY = wy;
      if (wz > maxZ) maxZ = wz;
    }

    const dx = maxX - minX;
    const dy = maxY - minY;
    const dz = maxZ - minZ;
    const diag = Math.sqrt(dx * dx + dy * dy + dz * dz);
    const cellSize = Math.max(diag / targetCells, 1e-4);

    const buckets = Object.create(null);
    for (let i = 0; i < count; i += 1) {
      const x = world[i * 3 + 0];
      const y = world[i * 3 + 1];
      const z = world[i * 3 + 2];
      const ix = Math.floor(x / cellSize);
      const iy = Math.floor(y / cellSize);
      const iz = Math.floor(z / cellSize);
      const key = `${ix},${iy},${iz}`;
      if (!buckets[key]) buckets[key] = [];
      buckets[key].push(i);
    }

    self.postMessage(
      {
        buildId,
        worldPositionsBuffer: world.buffer,
        cellSize,
        buckets,
      },
      [world.buffer],
    );
  } catch (err) {
    self.postMessage({
      error: err?.message || String(err),
    });
  }
};
