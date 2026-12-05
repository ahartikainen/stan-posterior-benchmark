import { mkdir, copyFile } from 'node:fs/promises';
await mkdir('docs/assets/vendor', {recursive:true});
await copyFile('node_modules/d3/dist/d3.min.js','docs/assets/vendor/d3.min.js');
await copyFile('node_modules/d3/LICENSE','docs/assets/vendor/D3-LICENSE');
