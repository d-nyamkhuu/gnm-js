/**
 * Adds the `.js` extension to relative imports in the generated declarations.
 * Without it, consumers using `moduleResolution: node16/nodenext` silently get `any`.
 */
import { existsSync } from 'node:fs';
import { readFile, readdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const root = path.resolve('dist-lib/types');
const files = (await readdir(root, { recursive: true })).filter((f) => f.endsWith('.d.ts'));

for (const file of files) {
  const full = path.join(root, file);
  const source = await readFile(full, 'utf8');
  const fixed = source.replace(
    /(\bfrom\s+|\bimport\s*\(\s*|\bimport\s+)(['"])(\.{1,2}\/[^'"]+)\2/g,
    (match, keyword, quote, specifier) => {
      if (specifier.endsWith('.js')) return match;
      if (!existsSync(path.resolve(path.dirname(full), `${specifier}.d.ts`))) {
        throw new Error(`${file}: cannot resolve ${specifier}`);
      }
      return `${keyword}${quote}${specifier}.js${quote}`;
    }
  );
  if (fixed !== source) await writeFile(full, fixed);
}
console.log(`Checked relative imports in ${files.length} declaration files`);
