// A small logger that writes a line of key=value pairs per event.

/**
 * @typedef {object} Logger
 * @property {(msg: string, fields?: Record<string, unknown>) => void} info
 * @property {(msg: string, fields?: Record<string, unknown>) => void} error
 */

/** Returns a logger that writes to a stream (process.stderr, say). */
export function streamLogger(stream) {
  const write = (level, msg, fields = {}) => {
    const pairs = [`time=${new Date().toISOString()}`, `level=${level}`, `msg=${quote(msg)}`];
    for (const [k, v] of Object.entries(fields)) {
      pairs.push(`${k}=${quote(String(v))}`);
    }
    stream.write(pairs.join(' ') + '\n');
  };
  return {
    info: (msg, fields) => write('INFO', msg, fields),
    error: (msg, fields) => write('ERROR', msg, fields),
  };
}

/** A logger that discards everything. */
export const discardLogger = Object.freeze({
  info() {},
  error() {},
});

function quote(s) {
  return /[\s"=]/.test(s) || s === '' ? JSON.stringify(s) : s;
}
