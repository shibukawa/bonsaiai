#!/usr/bin/env node
// scrumd serves a Scrum team's backlog. See src/cli.js for its flags.

import { run } from '../src/cli.js';

run(process.argv.slice(2)).catch((err) => {
  console.error(`scrumd: ${err.message}`);
  process.exit(1);
});
