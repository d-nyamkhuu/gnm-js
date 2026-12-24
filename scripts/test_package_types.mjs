/**
 * Typechecks a small consumer project against the built package the way npm would install it,
 * under the module settings that published types most often break with.
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { cp, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';

// Inside node_modules, so that the package's own dependencies resolve as usual.
const cacheDir = path.resolve('node_modules/.cache');
await mkdir(cacheDir, { recursive: true });
const dir = await mkdtemp(path.join(cacheDir, 'gnm-tracker-types-'));

const consumer = `
import { GnmTracker, OpenXRIdx, type TrackingFrame } from 'gnm-tracker/core';
import { OpenXRAvatarDriver } from 'gnm-tracker';
import type { Object3D } from 'three';

export async function run(img: HTMLImageElement, root: Object3D): Promise<number> {
  const tracker = await GnmTracker.create({ mode: 'turbo' });
  const frame: TrackingFrame = await tracker.predict(img, { staticImage: true });
  new OpenXRAvatarDriver(root).applyFrame(frame);
  // @ts-expect-error Types that degraded to \`any\` would accept this.
  tracker.noSuchMethod();
  return frame.openxrWeights[OpenXRIdx.JAW_DROP];
}
`;

const settings = {
  'bundler + isolatedModules': { module: 'ESNext', moduleResolution: 'bundler', isolatedModules: true },
  nodenext: { module: 'NodeNext', moduleResolution: 'NodeNext' },
};

try {
  const pkg = path.join(dir, 'node_modules/gnm-tracker');
  await mkdir(pkg, { recursive: true });
  await cp('package.json', path.join(pkg, 'package.json'));
  await cp('dist-lib', path.join(pkg, 'dist-lib'), { recursive: true });
  await writeFile(path.join(dir, 'package.json'), '{"type":"module"}');
  await writeFile(path.join(dir, 'consumer.ts'), consumer);

  for (const [name, options] of Object.entries(settings)) {
    const compilerOptions = {
      ...options, target: 'ES2022', lib: ['ES2022', 'DOM', 'DOM.Iterable'],
      strict: true, noEmit: true, skipLibCheck: false, types: [],
    };
    await writeFile(
      path.join(dir, 'tsconfig.json'),
      JSON.stringify({ compilerOptions, files: ['consumer.ts'] })
    );
    const tsc = path.resolve('node_modules/typescript/bin/tsc');
    const { stdout } = spawnSync(process.execPath, [tsc, '-p', dir], { encoding: 'utf8' });
    // Errors inside third-party packages are not ours to fix.
    const errors = stdout.split('\n').filter(
      (line) => /error TS/.test(line) && (!line.includes('node_modules/') || line.includes('/gnm-tracker/'))
        || /^error TS/.test(line)
    );
    assert.deepEqual(errors, [], `${name}:\n${errors.join('\n')}`);
    console.log(`${name}: types resolve`);
  }
} finally {
  await rm(dir, { recursive: true, force: true });
}
