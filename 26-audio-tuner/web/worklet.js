/* Audio-thread code: the only part that runs once per sample. Python designs every coefficient; these
   processors just execute difference equations, the way firmware on a microcontroller would. */

/** Forwards whatever it hears in chunks, for the tuner and for recording. */
class Tap extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.n = (options.processorOptions && options.processorOptions.chunk) || 1024;
    this.buf = new Float32Array(this.n);
    this.i = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let k = 0; k < ch.length; k++) {
        this.buf[this.i++] = ch[k];
        if (this.i === this.n) {
          this.port.postMessage(this.buf.slice(0));
          this.i = 0;
        }
      }
    }
    return true;
  }
}

/** Biquad cascade (direct form I) followed by the feedback echo:
 *    y[n] = x[n] + g·w[n − D],  w = one-pole low-pass of y,  out = x + mix·(y − x). */
class Pedals extends AudioWorkletProcessor {
  constructor(options) {
    super();
    // Coefficients can come with the constructor (needed for offline rendering, where a port message could arrive
    // after processing has started) or later through the port.
    const init = (options && options.processorOptions) || {};
    this.sections = init.sections || [];
    this.state = this.sections.map(() => new Float64Array(4));
    this.echo = init.echo || null;
    this.line = new Float32Array(Math.ceil(sampleRate * 1.0) + 1);
    this.w = 0;
    this.lp = 0;
    this.port.onmessage = ({ data }) => {
      if (data.sections) {
        const keep = this.sections.length === data.sections.length;
        this.sections = data.sections;
        if (!keep) this.state = data.sections.map(() => new Float64Array(4));
      }
      if ("echo" in data) this.echo = data.echo;
    };
  }

  process(inputs, outputs) {
    const inp = inputs[0] && inputs[0][0];
    const out = outputs[0];
    const n = out[0].length;
    const S = this.sections;
    const E = this.echo;
    const L = this.line.length;
    const D = E ? Math.min(L - 1, Math.max(1, Math.round(E.delay * sampleRate))) : 0;
    const p = E ? Math.exp((-2 * Math.PI * E.damping) / sampleRate) : 0;
    for (let k = 0; k < n; k++) {
      let x = inp ? inp[k] : 0;
      for (let s = 0; s < S.length; s++) {
        const { b, a } = S[s];
        const st = this.state[s]; // x1, x2, y1, y2
        const y = b[0] * x + b[1] * st[0] + b[2] * st[1] - a[1] * st[2] - a[2] * st[3];
        st[1] = st[0];
        st[0] = x;
        st[3] = st[2];
        st[2] = y;
        x = y;
      }
      let o = x;
      if (E) {
        const delayed = this.line[(this.w - D + L) % L];
        const y = x + E.feedback * delayed;
        this.lp = (1 - p) * y + p * this.lp;
        this.line[this.w] = this.lp;
        this.w = (this.w + 1) % L;
        o = x + E.mix * (y - x);
      }
      for (let c = 0; c < out.length; c++) out[c][k] = o;
    }
    return true;
  }
}

/** Live pitch correction: sends hops of input to the page, plays back hops that come back, with a small
 *  jitter buffer so a late reply doesn't click. */
class Stream extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.hop = options.processorOptions.hop;
    this.inBuf = new Float32Array(this.hop);
    this.i = 0;
    this.queue = [];
    this.cur = null;
    this.j = 0;
    this.primed = false;
    this.port.onmessage = ({ data }) => {
      if (data.audio) this.queue.push(data.audio);
    };
  }

  process(inputs, outputs) {
    const inp = inputs[0] && inputs[0][0];
    const out = outputs[0];
    const n = out[0].length;
    for (let k = 0; k < n; k++) {
      this.inBuf[this.i++] = inp ? inp[k] : 0;
      if (this.i === this.hop) {
        this.port.postMessage(this.inBuf.slice(0));
        this.i = 0;
      }
      if (!this.primed && this.queue.length >= 2) this.primed = true;
      let v = 0;
      if (this.primed) {
        if (!this.cur || this.j >= this.cur.length) {
          this.cur = this.queue.shift() || null;
          this.j = 0;
          if (!this.cur) this.primed = false; // ran dry: wait for two hops again
        }
        if (this.cur) v = this.cur[this.j++];
      }
      for (let c = 0; c < out.length; c++) out[c][k] = v;
    }
    return true;
  }
}

registerProcessor("tap", Tap);
registerProcessor("pedals", Pedals);
registerProcessor("stream", Stream);
