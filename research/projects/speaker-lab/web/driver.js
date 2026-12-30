// 48 kHz AudioWorklets for the ideal-amplifier preview. See physical.py.
const rate = 48000;
const h = 0.5 / rate;
const pressure = 1.184 / (2 * Math.PI);
const xScale = .004;
const uScale = Math.PI * (.055 / 2) ** 2 * 8;
const cool = Math.exp(-1 / (rate * 4));
const heating = (1 - cool) * 4 / 3;

class StereoProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.failed = false;
    this.disposed = false;
    this.port.onmessage = e => {
      if (e.data?.dispose) this.disposed = true;
    };
    if (sampleRate !== rate) this.fail('Speaker Lab requires 48 kHz.');
  }

  fail(error) {
    if (!this.failed) this.port.postMessage({error});
    this.failed = true;
    return false;
  }

  process(inputs, outputs) {
    const input = inputs[0], out = outputs[0];
    if (this.disposed) return false;
    if (!this.failed) {
      // An unconnected input has no channels. Leave its zero-filled output alone.
      if (!input.length) return true;
      if (input.length !== 2 || out.length !== 2) {
        this.fail('Speaker Lab requires stereo processing.');
      } else if (this.render(input, out)) {
        return true;
      }
    }
    // On either channel's fault drop the complete block, including earlier samples.
    for (let c = 0; c < out.length; c++) out[c].fill(0);
    return false;
  }
}

// One preview bus per AudioContext. Its two crossfade branches and the final
// guard share this AudioWorkletGlobalScope. Latch even a fault in the retiring
// branch before the guard can pass the tweeter or stored convolver tails.
let driverFaults = 0;
class Driver extends StereoProcessor {
  fail(error) {
    if (!this.failed) driverFaults++;
    return super.fail(error);
  }

  constructor(options) {
    super();
    const {driver, scales} = options.processorOptions || {};
    const keys = ['re','le','bl','mass','k','damping','sd','cab','mp','rp'];
    if (typeof driver?.vented !== 'boolean' ||
        !keys.every(k => Number.isFinite(driver[k]) && driver[k] > 0) ||
        !Array.isArray(scales) || scales.length !== 5 ||
        !scales.every(s => Number.isFinite(s) && s >= 0 && s <= 2)) {
      this.fail('Invalid driver parameters.');
      return;
    }
    this.driver = driver;
    this.scales = scales;
  }
}

class PhysicalDriver extends Driver {
  constructor(options) {
    super(options);
    this.state = [new Float64Array(6), new Float64Array(6)];
  }

  render(input, out) {
    const d = this.driver, scales = this.scales;
    for (let c = 0; c < 2; c++) {
      const s = this.state[c], volts = input[c], pa = out[c];
      let x = s[0], v = s[1], flux = s[2], p = s[3], u = s[4], temp = s[5];
      for (let n = 0; n < pa.length; n++) {
        const voltage = volts[n];
        if (!Number.isFinite(voltage)) return this.fail('Nonfinite driver input.');
        const r = d.re * (1 + .0039 * temp);
        let vm = v, um = u, pm, le, i;
        // Match the two midpoint passes and continuous quadratic root in _physical.
        for (let pass = 0; pass < 2; pass++) {
          const z = (x + h * vm) / xScale, g = 1 / (1 + z*z);
          const a = z*z*g, b = z*g, w = um / uScale;
          const bl = d.bl * (1 + scales[0] * (-.36*a + .06*b));
          const k = d.k * (1 + scales[1] * (1.2*a + .18*b));
          le = d.le * (1 - .30 * scales[2] * b);
          const leDx = d.le * (-.30 * scales[2] * (1 - z*z) * g*g / xScale);
          const dp = scales[3] * 2 * w*w / (1 + w*w);
          const invPort = d.vented ? 1 / (d.mp + h * d.rp * (1 + dp)) : 0;
          const invBox = 1 / (d.cab + h*h * invPort);
          const p0 = (d.cab * p - h * d.mp * u * invPort) * invBox;
          const invMech = 1 / (d.mass + h*d.damping + h*h*(k + d.sd*d.sd * invBox));
          const v0 = (d.mass * v + h * (d.sd * p0 - k * x)) * invMech;
          const rhs = flux + h * (voltage - bl * v0);
          const alpha = h*h * bl * invMech;
          const beta = le + h*r + alpha*bl;
          const disc = beta*beta + 2 * alpha * leDx * rhs;
          if (disc < 0 || !Number.isFinite(disc)) {
            return this.fail('Drive outside physical solver range.');
          }
          i = 2 * rhs / (beta + Math.sqrt(disc));
          vm = v0 + h * invMech * (bl + .5 * leDx * i) * i;
          pm = p0 - h * d.sd * vm * invBox;
          um = (d.mp * u + h * pm) * invPort;
        }
        pa[n] = pressure * (d.sd * (vm - v) + (um - u)) / h;
        if (!Number.isFinite(pa[n])) return this.fail('Nonfinite driver pressure.');
        temp = cool * temp + heating * scales[4] * r * i*i;
        x += 2 * h * vm;
        v = 2*vm - v;
        flux = 2*le*i - flux;
        p = 2*pm - p;
        u = 2*um - u;
      }
      if (!Number.isFinite(x + v + flux + p + u + temp)) {
        return this.fail('Nonfinite driver state.');
      }
      s[0] = x; s[1] = v; s[2] = flux; s[3] = p; s[4] = u; s[5] = temp;
    }
    return true;
  }
}

// The two cold linear systems implement the same bilinear filters as _reduced.
// Only the nominal trajectory drives the perturbation and temperature proxy.
class BehavioralDriver extends Driver {
  constructor(options) {
    super(options);
    if (this.failed) return;
    const d = this.driver;
    this.nominal = [new Float64Array(5), new Float64Array(5)];
    this.correction = [new Float64Array(5), new Float64Array(5)];
    this.temp = new Float64Array(2);
    this.invPort = d.vented ? 1 / (d.mp + h*d.rp) : 0;
    this.invBox = 1 / (d.cab + h*h * this.invPort);
    this.invMech = 1 / (d.mass + h*d.damping + h*h*(d.k + d.sd*d.sd * this.invBox));
    this.motorGain = h * this.invMech * d.bl;
    this.invElec = 1 / (d.le + h * (d.re + d.bl*this.motorGain));
    this.tempGain = heating * this.scales[4] * d.re;
  }

  // State order: displacement, velocity, current, box pressure, port flow.
  // Acceleration from the midpoint change includes the direct force/port terms.
  step(s, volts, force, portPressure) {
    const d = this.driver;
    const u0 = (d.mp*s[4] + h*portPressure) * this.invPort;
    const p0 = (d.cab*s[3] - h*u0) * this.invBox;
    const v0 = (d.mass*s[1] + h*(d.sd*p0 - d.k*s[0] + force)) * this.invMech;
    const i = (d.le*s[2] + h*(volts - d.bl*v0)) * this.invElec;
    const v = v0 + this.motorGain*i;
    const p = p0 - h * d.sd * v * this.invBox;
    const u = u0 + h * p * this.invPort;
    const pa = pressure * (d.sd * (v - s[1]) + (u - s[4])) / h;
    s[0] += 2*h*v;
    s[1] = 2*v - s[1];
    s[2] = 2*i - s[2];
    s[3] = 2*p - s[3];
    s[4] = 2*u - s[4];
    return pa;
  }

  render(input, out) {
    const d = this.driver, scales = this.scales;
    for (let c = 0; c < 2; c++) {
      const s = this.nominal[c], delta = this.correction[c];
      const volts = input[c], pa = out[c];
      let temp = this.temp[c];
      for (let n = 0; n < pa.length; n++) {
        if (!Number.isFinite(volts[n])) return this.fail('Nonfinite driver input.');
        const x0 = s[0], v0 = s[1], i0 = s[2], u0 = s[4];
        const base = this.step(s, volts[n], 0, 0);
        const x = .5*(x0+s[0]), v = .5*(v0+s[1]), i = .5*(i0+s[2]), u = .5*(u0+s[4]);
        const z = x / xScale, g = 1 / (1 + z*z);
        const a = z*z*g, b = z*g, w = u / uScale;
        const db = scales[0] * (-.36*a + .06*b);
        const dk = scales[1] * (1.2*a + .18*b);
        const dl = -.30 * scales[2] * b;
        const slope = -.30 * scales[2] * (1 - z*z) * g*g / xScale;
        const dp = scales[3] * 2 * w*w / (1 + w*w);
        const dv = d.re * (dl - .0039*temp) * i - d.bl * db * v;
        const df = d.bl * (db - dl) * i + .5 * d.le * slope * i*i - d.k * dk * x;
        pa[n] = base + this.step(delta, dv, df, -d.rp * dp * u);
        if (!Number.isFinite(pa[n])) return this.fail('Nonfinite driver pressure.');
        temp = cool * temp + this.tempGain * i*i;
      }
      if (!Number.isFinite(temp)) return this.fail('Nonfinite driver temperature.');
      for (let j = 0; j < s.length; j++) {
        if (!Number.isFinite(s[j]) || !Number.isFinite(delta[j])) {
          return this.fail('Nonfinite driver state.');
        }
      }
      this.temp[c] = temp;
    }
    return true;
  }
}

// Largest float32 below 0.98. Link the channels to preserve the stereo ratio.
// A last-resort sample ceiling, with no lookahead or true-peak guarantee.
const ceiling = 0.9799999594688416;
class OutputGuard extends StereoProcessor {
  constructor() {
    super();
    this.faultsAtStart = driverFaults;
    this.notice = {limited: true};
    this.reported = false;
    this.port.onmessage = ({data}) => {
      if (data?.dispose) this.disposed = true;
      if (data?.rearm) this.reported = false;
    };
  }

  render(input, out) {
    if (this.faultsAtStart !== driverFaults) return this.fail('Driver fault. Preview muted.');
    let limited = false;
    for (let n = 0; n < out[0].length; n++) {
      const l = input[0][n], r = input[1][n];
      const peak = Math.max(Math.abs(l), Math.abs(r));
      if (!Number.isFinite(peak)) return this.fail('Nonfinite playback sample.');
      const gain = peak > ceiling ? ceiling / peak : 1;
      if (gain < 1) limited = true;
      out[0][n] = l * gain;
      out[1][n] = r * gain;
    }
    if (limited && !this.reported) {
      this.port.postMessage(this.notice);
      this.reported = true;
    }
    return true;
  }
}

registerProcessor('physical-driver', PhysicalDriver);
registerProcessor('behavioral-driver', BehavioralDriver);
registerProcessor('output-guard', OutputGuard);
